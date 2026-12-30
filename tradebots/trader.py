"""Paper bots. Each has its own cash and follows the same signals, stops and costs as the backtest,
but fills at live prices. No order ever leaves this program."""
import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta

import numpy as np

from . import config
from .engine import BORROW_RATE, LONG_BOOK, MARGIN_RATE, Terms, leverage, liquidation_price
from .market import as_int, hours, is_session
from .stops import SCHEMA as STOPS
from .strategies import BY_ID, Bars

log = logging.getLogger("trader")
STALE = 300           # seconds without a trade before a price is not used for fills
LATE = timedelta(minutes=10)

SCHEMA = """
create table if not exists bots(id integer primary key, ticker text, book text, strategy text, state text, terms text, info text, created text, retired text, core integer default 1);
create table if not exists trades(id integer primary key, bot integer, ticker text, side integer, qty real, entry real, exit real, opened text, closed text, pnl real, reason text);
create table if not exists equity(ts integer, bot integer, value real, primary key(bot, ts));
create table if not exists events(id integer primary key, ts text, kind text, text text);
create table if not exists kv(key text primary key, value text);
"""


class Store:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.write() as db:
            db.execute("pragma journal_mode=wal")
            db.executescript(SCHEMA + STOPS)
            if "core" not in [c["name"] for c in db.execute("pragma table_info(bots)")]:
                db.execute("alter table bots add column core integer default 1")
            db.execute("create index if not exists trades_bot on trades(bot)")

    @contextmanager
    def write(self):
        with self.lock, self.db:
            yield self.db

    def rows(self, sql, *args):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args)]

    def get(self, key, default=None):
        r = self.rows("select value from kv where key=?", key)
        return json.loads(r[0]["value"]) if r else default

    def set(self, key, value):
        with self.write() as db:
            db.execute("insert or replace into kv values(?,?)", (key, json.dumps(value)))

    def event(self, kind, text):
        log.info("%s: %s", kind, text)
        with self.write() as db:
            db.execute("insert into events(ts,kind,text) values(?,?,?)", (datetime.now().astimezone().isoformat(timespec="seconds"), kind, text))


class Bot:
    """cash is equity before open profit. The fields in `s` are what must survive a restart."""

    FRESH = {"cash": 0.0, "side": 0, "qty": 0.0, "entry": 0.0, "stop": 0.0, "target": 0.0, "base": 0.0, "opened": "", "held": 0,
             "blocked": 0, "planned": 0, "orders": {}, "last": 0.0, "last_time": 0.0, "seen": 0.0, "sessions": 0, "ref": []}

    def __init__(self, row):
        self.id, self.ticker, self.book = row["id"], row["ticker"], row["book"]
        self.core, self.saved = bool(row["core"]), row["state"]
        self.rule, self.terms, self.info = BY_ID[row["strategy"]], Terms(**json.loads(row["terms"])), json.loads(row["info"])
        self.s = self.FRESH | json.loads(row["state"])
        self.lev = dict(zip((1, -1), leverage(self.rule, self.book, self.terms)))
        self.done, self.stopped = [], ""

    def equity(self, price=None):
        s = self.s
        return max(s["cash"] + (s["side"] * s["qty"] * ((price or s["last"] or s["entry"]) - s["entry"]) if s["side"] else 0.0), 0.0)

    def liquidation(self):
        s = self.s
        return liquidation_price(s["entry"], s["side"], s["qty"], s["cash"], self.terms.maint_long, self.terms.maint_short)

    def enter(self, side, price, atr, now):
        s, lev, cost = self.s, self.lev[side], self.terms.cost
        if self.stopped or lev <= 0 or s["cash"] <= 0.02 * config.BOT_CASH or not atr > 0:
            return
        s.update(side=side, entry=price, base=s["cash"], qty=lev * s["cash"] / (price * (1 + lev * cost)), opened=now.isoformat(timespec="seconds"), held=1, orders={})
        s["cash"] -= s["qty"] * price * cost
        s["stop"] = price - side * self.rule.stop_atr * atr
        s["target"] = price + side * self.rule.target_atr * atr if self.rule.target_atr else 0.0

    def leave(self, price, now, reason):
        s = self.s
        s["cash"] = max(s["cash"] + s["side"] * s["qty"] * (price - s["entry"]) - s["qty"] * price * self.terms.cost, 0.0)
        self.done.append((self.id, self.ticker, s["side"], s["qty"], s["entry"], price, s["opened"], now.isoformat(timespec="seconds"), s["cash"] - s["base"], reason))
        if reason in ("stop", "target", "liquidation"):
            s["blocked"] = s["side"]
        s.update(side=0, qty=0.0, stop=0.0, target=0.0)

    def protect(self, price, now) -> bool:
        s = self.s
        if not s["side"]:
            return False
        for level, reason in ((self.liquidation(), "liquidation"), (s["stop"], "stop")):
            if s["side"] * (price - level) <= 0:
                self.leave(price, now, reason)
                return True
        if s["target"] and s["side"] * (price - s["target"]) >= 0:
            self.leave(price, now, "target")
            return True
        return False

    def start_session(self, hist, quote, now, shared=None):
        """The decision the backtest makes at the open of session t, on the same data. Signals use the
        session's opening price, fills use the price seen now."""
        s, today, late, price = self.s, as_int(now.date()), now > hours(now.date())[0] + LATE, quote["price"]
        opened = quote.get("open") or price
        if not self._readjust(hist):
            return
        missed = int((hist["date"] > s["planned"]).sum()) if s["planned"] else 0  # sessions the service slept through
        s.update(planned=today, seen=now.timestamp(), orders={}, sessions=s["sessions"] + 1)
        shared = {} if shared is None else shared
        if self.ticker not in shared:  # bots on one ticker share its indicators
            shared[self.ticker] = Bars(*(np.append(hist[k], opened if k != "v" else 0.0) for k in "ohlcv"))
        bars = shared[self.ticker]
        atr = float(bars.atr()[-2])
        with np.errstate(all="ignore"):
            sig = bars.get(("signals", self.rule.id), lambda: self.rule.rule(bars))
        if self.rule.style == "day":
            for side, want, trig in ((1, sig[0][-1], sig[2][-1]), (-1, sig[1][-1], sig[3][-1])):
                if want and self.lev[side] > 0 and np.isfinite(trig):
                    s["orders"][str(side)] = [float(trig), atr]
            hi, lo = quote.get("high") or price, quote.get("low") or price
            if late and any(v[0] == 0 or (hi >= v[0] if k == "1" else lo <= v[0]) for k, v in s["orders"].items()):
                s["orders"] = {}  # today's entry already came and went
            return
        go = {1: bool(sig[0][-2]), -1: bool(sig[2][-2])}
        out = {1: bool(sig[1][-2]), -1: bool(sig[3][-2])}
        if s["blocked"] and not go[s["blocked"]]:
            s["blocked"] = 0
        if s["side"]:
            for close in hist["c"][-1 - missed:]:
                notional, equity = s["qty"] * float(close), self.equity(float(close))
                s["cash"] -= (max(notional - equity, 0.0) * MARGIN_RATE if s["side"] > 0 else notional * BORROW_RATE) / 252
            s["held"] += missed
            if not self.protect(price, now):
                if out[s["side"]]:
                    self.leave(price, now, "signal")
                elif self.rule.max_hold and s["held"] >= self.rule.max_hold:
                    self.leave(price, now, "time limit")
                else:
                    s["held"] += 1
        if not s["side"] and not late:
            for side in (1, -1):
                if go[side] and self.lev[side] > 0 and s["blocked"] != side:
                    self.enter(side, price, atr, now)
                    break

    def _readjust(self, hist):
        """History is re-adjusted for splits and dividends, so a held position follows the same factor,
        read off one remembered bar. Returns False when that bar is gone and the factor is unknown."""
        s = self.s
        if s["side"] and s["ref"]:
            at = np.flatnonzero(hist["date"] == s["ref"][0])
            if not len(at):
                return False
            k = float(hist["c"][at[0]]) / s["ref"][1]
            if abs(k - 1) > 1e-6:
                s.update(qty=s["qty"] / k, entry=s["entry"] * k, stop=s["stop"] * k, target=s["target"] * k, last=s["last"] * k)
        s["ref"] = [float(hist["date"][-1]), float(hist["c"][-1])]
        return True

    def tick(self, quote, now):
        """One live price during the session."""
        s, price = self.s, quote["price"]
        if s["side"]:
            self.protect(price, now)
        elif s["orders"]:
            hi, lo = max(quote.get("high") or price, price), min(quote.get("low") or price, price)
            for k, (level, atr) in s["orders"].items():
                side = int(k)
                if level == 0:
                    self.enter(side, price, atr, now)
                elif hi >= level if side > 0 else lo <= level:
                    if now.timestamp() - s["seen"] <= 120:  # crossed since the last look: a resting order would have filled
                        self.enter(side, max(price, level) if side > 0 else min(price, level), atr, now)
                    else:
                        s["orders"] = {}  # crossed while nobody was watching
                else:
                    continue
                break
        s.update(last=price, seen=now.timestamp())

    def end_session(self, price, now, reason="close"):
        if self.rule.style == "day":
            self.s["orders"] = {}
            if self.s["side"]:
                self.leave(price, now, reason)


class Desk:
    """All bots, saved after every change."""

    def __init__(self, store: Store):
        self.store = store
        self.reload()

    def reload(self):
        self.bots = [Bot(r) for r in self.store.rows("select * from bots where retired is null order by id")]

    def clear(self):
        """Remove bots that have never traded."""
        with self.store.write() as db:
            db.execute("delete from bots where id not in (select bot from trades)")
            db.execute("delete from equity")
            db.execute("delete from stops where kind='daily'")  # numbers get reused
        self.reload()

    def hire(self, picks, terms: dict):
        with self.store.write() as db:
            for r in picks.itertuples():
                info = {k: round(float(getattr(r, k, 0)), 4) for k in ("spy_full", "spy_recent", "spy_full_mdd", "beats_spy", "full_ret", "recent_ret", "full_sharpe", "full_mdd", "risk", "prospects", "score", "hold_full", "full_trades", "full_win")}
                if r.strategy.startswith("D") and np.isfinite(r.five_ret):
                    info["five_ret"] = round(float(r.five_ret), 4)
                db.execute("insert into bots(ticker,book,strategy,state,terms,info,created,core) values(?,?,?,?,?,?,?,?)",
                           (r.ticker, r.book, r.strategy, json.dumps(Bot.FRESH | {"cash": config.BOT_CASH}), json.dumps(terms[r.ticker].__dict__), json.dumps(info), datetime.now().astimezone().isoformat(timespec="seconds"), int(getattr(r, "core", True))))
        self.reload()

    def step(self, quotes, history, now):
        """Advance every bot with the newest prices. Safe to call as often as wanted."""
        start, end = hours(now.date())
        today, trading = as_int(now.date()), is_session(now.date()) and start + timedelta(seconds=30) <= now < end
        closing = now >= end - timedelta(minutes=2)
        shared = {}
        for b in self.bots:
            s, q, hist = b.s, quotes.get(b.ticker), history.get(b.ticker)
            if q and not q["price"] > 0:
                q = None
            if b.rule.style == "day" and s["side"] and (s["planned"] < today or now >= end):
                b.end_session(s["last"], now, "late close")  # the service missed the close: use the last price it saw
            if not trading or not q:
                continue
            age = now.timestamp() - q["time"]
            if not (0 <= age <= STALE and q["time"] >= max(start.timestamp(), s["last_time"])):
                if closing and b.rule.style == "day":
                    b.end_session(s["last"], now, "close, older price")
                continue
            if s["planned"] != today:
                if hist is None or (b.rule.style == "day" and (closing or not q.get("open"))):
                    if s["side"] and b.protect(q["price"], now):
                        s["last_time"] = q["time"]
                    continue
                b.start_session(hist, q, now, shared)
            s["last_time"] = q["time"]
            if b.stopped and s["side"] and s["planned"] == today:
                b.leave(q["price"], now, "bot stopped")
            b.tick(q, now)
            if closing:
                b.end_session(q["price"], now)
        self.save(now)

    def save(self, now):
        states = {}
        with self.store.write() as db:
            for b in self.bots:
                state = json.dumps(b.s)
                if state != b.saved:
                    db.execute("update bots set state=? where id=?", (state, b.id))
                    states[b.id] = state
                db.executemany("insert into trades(bot,ticker,side,qty,entry,exit,opened,closed,pnl,reason) values(?,?,?,?,?,?,?,?,?,?)", b.done)
            ts = int(now.timestamp()) // 300 * 300
            db.executemany("insert or replace into equity values(?,?,?)", [(ts, 0, sum(b.equity() for b in self.bots if b.core)), (ts, -1, sum(b.equity() for b in self.bots if not b.core))])
        for b in self.bots:  # only once the write has gone through
            b.saved, b.done = states.get(b.id, b.saved), []

    def verdicts(self) -> dict:
        """After five sessions the lower half is marked to cut. A mark changes nothing by itself."""
        old = [b for b in self.bots if b.s["sessions"] >= 5]
        ranked = sorted(old, key=lambda b: b.equity(), reverse=True)
        out = {b.id: "trial" for b in self.bots}
        for i, b in enumerate(ranked):
            out[b.id] = "keep" if i < len(ranked) / 2 and b.equity() > config.BOT_CASH else "cut"
        return out


__all__ = ["Bot", "Desk", "Store", "LONG_BOOK"]
