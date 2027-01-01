"""Paper copies of the stock portfolios from the research rounds, trading live prices.

One of them, CANDIDATE, is on trial. Its rule, start day and pass mark were fixed on 2026-12-30, before it had traded:
after twelve months it must beat holding the S&P 500 after costs, beat at least 95% of the random portfolios beside it, and
still beat the S&P 500 without its three best stocks. Changing the rule restarts the clock. The rest are only being watched."""
import asyncio
import json
import logging
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import config, data, market
from .config import NY
from .index_bots import IndexDesk
from .lab import round1, round2, run, stocks
from .lab.portfolio import prepare

log = logging.getLogger("stocks")
CANDIDATE, RANDOM, FIRST_DAY = "V-M126-10-bills", 200, 20261231  # first decided at this day's close, bought at the next open
RESULTS = json.loads((Path(__file__).parent / "lab" / "results.json").read_text())
FULL = json.loads((Path(__file__).parent / "lab" / "full.json").read_text())  # 2020 to 2026 and 2017 to 2026, with companies the price list leaves out
VARIANTS = {v.id: v for v in (*round1.VARIANTS, *round2.VARIANTS) if v.kind == "rank" and v.score != "R" and RESULTS[v.id]["choose"]["edge"] > 0}
MARK = "hold-SPY"


def crashes(v) -> bool:
    return getattr(v, "crash", False)


def month_end(day) -> bool:
    return market.next_open(market.hours(day)[1] + timedelta(minutes=1)).date().month != day.month


def week_end(day) -> bool:
    return market.next_open(market.hours(day)[1] + timedelta(minutes=1)).date().isocalendar()[:2] != day.isocalendar()[:2]


def symbol(x) -> str:
    return str(x).split("#")[0]


def cut(raw, day) -> dict:
    """The history as it stood at one close."""
    n = int(np.searchsorted(raw["dates"], day, "right"))
    if not n or raw["dates"][n - 1] != day:
        raise RuntimeError(f"no prices for {day}")
    some = np.isfinite(raw["c"][:n]).any(0)
    some[:5] = True
    return {k: x[:n] if k == "dates" else x[some] if x.ndim == 1 else x[:n, some] for k, x in raw.items()}


def weights(d, v, picks=None) -> tuple:
    """{symbol: weight} decided at the last close in d, the columns picked, and the pool they came from. Same code as the
    backtest. picks: use these stocks instead of the rule's own."""
    first, own = len(d["dates"]), isinstance(v, round2.Variant)
    x = [y for y in (round2 if own else round1).ranked(v, d, first) if y[0] == first - 1]
    t, pool, chosen, spare = x[-1]
    if picks is not None:
        chosen = picks
    _, idx, w = round2.to_arrays(v, d, [(t, pool, chosen, spare)]) if own else round1.to_arrays([(t, pool, chosen, spare)], v.top)
    out = {}
    for j, p in zip(idx[0], w[0]):
        if j >= 0 and p > 1e-9:
            out[symbol(d["ids"][j])] = out.get(symbol(d["ids"][j]), 0) + float(p)
    return out, chosen, pool


class StockDesk(IndexDesk):
    KEY, KIND = "stocks", "stock"

    def __init__(self, store, folder):
        super().__init__(store)
        self.retry = None
        self.folder, self.study, self.alive = folder, None, set(store.get("stocks_alive", []))

    def names(self):
        return sorted({f for b in self.s.values() for f in (*b["shares"], *(b.get("want") or {}))} | {"SPY", "BIL"})

    def cost(self, f):
        return 0.0002 if f in stocks.EXTRA else 0.0005

    def reachable(self, w, b, fresh, now):
        """Half an hour after the open, a stock that has not traded is left as it is, and money meant for one goes to the S&P
        500 fund. One that no longer trades at all is closed at its last price."""
        late = (now - market.hours(now.date())[0]).total_seconds() >= 1800
        gone = {f for f in b["shares"] if f not in fresh and self.alive and f not in self.alive}
        stuck = (set(w) | set(b["shares"])) - fresh - gone
        if not stuck and not (gone & set(w)):
            return w
        if not late or "SPY" not in fresh:
            return None
        value, out = self.value(b), dict(w)
        for f in stuck | gone:
            have = b["shares"].get(f, 0) * self.prices.get(f, 0) / value if f in stuck else 0.0
            out["SPY"] = out.get("SPY", 0) + out.pop(f, 0) - have
            if have:
                out[f] = have
        if out["SPY"] < 0:  # what cannot be sold takes room from the rest
            short, rest = -out.pop("SPY"), [f for f in out if f not in stuck]
            total = sum(out[f] for f in rest)
            out |= {f: out[f] * (1 - short / total) for f in rest} if total > 0 else {}
        return {f: x for f, x in out.items() if x > 0}

    def due(self, last) -> tuple:
        """The newest month end and week end closed by `last` that the bots have not acted on yet."""
        seen, day, month, week = self.store.get("stocks_seen", 0), last, None, None
        while market.as_int(day) > seen and market.as_int(day) >= FIRST_DAY:
            month = month or (day if month_end(day) or market.as_int(day) == FIRST_DAY else None)
            week = week or (day if week_end(day) else None)
            if month and week:
                break
            day = market.previous_session(day)
        return month, week

    async def history(self, last):
        path = self.folder / f"stocks_{market.as_int(last)}.npz"
        self.folder.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            for old in self.folder.glob("stocks_*.npz"):
                old.unlink()
            self.status = "Reading prices of every US stock"
            data.PRIORITY.set(data.RESEARCH)
            end = min(datetime.now(NY) - timedelta(minutes=20), market.hours(last)[1] + timedelta(hours=1))
            await stocks.download(self.folder, (last - timedelta(days=800)).isoformat(), end.isoformat(), path)
        try:
            raw = await stocks.download(self.folder, path=path)
            if raw["dates"][-1] != market.as_int(last) or np.isfinite(raw["c"][-1]).sum() < 1000:
                raise RuntimeError(f"prices for {last} are not complete yet")
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return raw

    def traded(self, name, b, before, now):
        """The candidate's fills are kept, so what each stock earned can be worked out when the year is over."""
        if name == CANDIDATE:
            self._note("fills", now, before, b["shares"])

    def _note(self, kind, now, *shares):
        log_ = self.store.get("stocks_log", [])
        log_.append([kind, now.isoformat(timespec="minutes"), *({f: [round(q, 6), self.prices.get(f)] for f, q in x.items()} for x in shares)])
        self.store.set("stocks_log", log_)

    async def step(self, client, now):
        await super().step(client, now)
        b, day = self.s.get(CANDIDATE), now.date().isoformat()
        if b and b["shares"] and self.store.get("stocks_noted") != day and now > market.hours(now.date())[1] - timedelta(minutes=5):
            self._note("close", now, b["shares"])
            self.store.set("stocks_noted", day)

    async def refresh(self, client):
        """A failed download must not keep the bots from trading, so it is only logged and tried again later."""
        if self.retry and datetime.now(NY) < self.retry:
            return
        try:
            await self._refresh()
            self.retry = None
        except Exception as e:
            log.exception("stock history failed")
            self.retry = datetime.now(NY) + timedelta(minutes=15)
            self.store.event("Stocks", f"Reading stock prices failed and will be retried: {str(e)[:100]}")

    async def _refresh(self):
        now = datetime.now(NY)
        d = now.date()
        last = d if market.is_session(d) and now > market.hours(d)[1] + timedelta(minutes=30) else market.previous_session(d)
        month, week = self.due(last)
        if not (month or week):
            return
        raw = await self.history(last)
        await asyncio.to_thread(self.decide, raw, last, month, week)

    def decide(self, raw, last, month, week):
        self.alive = {symbol(s) for s in raw["ids"][np.isfinite(raw["c"][-5:]).any(0)]}
        new = json.loads(json.dumps(self.s))
        blank = lambda: {"cash": config.BOT_CASH, "shares": {}, "trades": 0, "start": None}
        orders, newest = {}, None             # for the evening copies (evening_stocks.py)
        for day in sorted({x for x in (month, week) if x}):
            d = prepare(cut(raw, market.as_int(day)))
            bad, col = bool(round2.crashing(d, len(d["dates"]))[-1]), {symbol(d["ids"][j]): j for j in np.flatnonzero(np.isfinite(d["c"][-1]))}
            for i, v in VARIANTS.items():
                b = new.setdefault(i, blank()) if day == month else new.get(i)
                if b is None:
                    continue
                shut = b.get("shut", bad)
                if crashes(v) and week == day:
                    shut = bad
                if day == month:
                    b["month"], chosen, pool = weights(d, replace(v, crash=False) if crashes(v) else v)
                    b["picks"] = [symbol(d["ids"][j]) for j in chosen]
                    b["want"] = {"BIL": 1.0} if crashes(v) and shut else b["month"]
                    orders[i], newest = b["want"], day
                    if i == CANDIDATE:
                        self._random(new, d, v, chosen, pool, col, market.as_int(day), blank)
                elif crashes(v) and shut != b.get("shut", shut):
                    b["want"] = {"BIL": 1.0} if shut else b["month"]
                    orders[i], newest = b["want"], day
                b["shut"] = shut
            if day == month and MARK not in new:
                new[MARK] = blank() | {"want": {"SPY": 1.0}}
        self.s = new
        self.store.set("stocks_bots", self.s)
        self.store.set("stocks_alive", sorted(self.alive))
        self.store.set("stocks_seen", market.as_int(last))
        if orders:
            self.store.set("stocks_decision", {"seen": market.as_int(last), "day": market.as_int(newest), "want": orders})
        c = new.get(CANDIDATE, {})
        self.store.event("Stocks", f"Stock portfolios decided at the {last} close. The candidate wants {', '.join(f'{f} {p:.0%}' for f, p in (c.get('want') or {}).items()) or 'no change'}")

    @staticmethod
    def _random(new, d, v, chosen, pool, col, day, blank):
        """Random stocks from the same pool, replacing as many as the candidate did, sized by the same rule."""
        ids = {symbol(d["ids"][j]) for j in chosen}
        before = new.get("candidate_before", {}).get("picks")
        stay = len(ids & set(before)) if before else 0
        for n in range(RANDOM):
            g, b = np.random.default_rng([n, day]), new.setdefault(f"random-{n}", blank())
            have = np.array([col[s] for s in b.get("picks", []) if s in col], int)
            old = g.permutation(have[np.isin(have, pool)])[:min(stay, len(chosen))]
            fresh = np.setdiff1d(pool, have)
            fresh = fresh if len(fresh) >= len(chosen) - len(old) else np.setdiff1d(pool, old)
            mine = np.r_[old, g.choice(fresh, len(chosen) - len(old), replace=False)].astype(int)
            b["want"], b["picks"] = weights(d, v, mine)[0], [symbol(d["ids"][j]) for j in mine]
        new["candidate_before"] = {"picks": sorted(ids), "shares": {}, "cash": 0.0, "trades": 0, "start": None}

    def page(self):
        value = {i: round(self.value(b) - config.BOT_CASH, 2) for i, b in self.s.items() if b["start"]}
        luck = np.array([x for i, x in value.items() if i.startswith("random-")])
        rows, off = [], self.paused()
        for i, v in VARIANTS.items():
            b = self.s.get(i, {})
            rows.append({"id": i, "name": v.name, "candidate": i == CANDIDATE, "stopped": off.get(i, ""), "tested": RESULTS[i], "long": FULL.get(i), "live_pnl": value.get(i, 0.0), "live_over_spy": round(value[i] - value.get(MARK, 0.0), 2) if i in value else None, "live_trades": b.get("trades", 0),
                         "holding": sorted(b.get("shares", {}), key=lambda f: -b["shares"][f] * self.prices.get(f, 0)), "next": b.get("want")})
        mine = value.get(CANDIDATE)
        return {"status": self.status, "rows": rows, "spy": RESULTS["SPY"], "live_spy": value.get(MARK), "started": self.s.get(MARK, {}).get("start"), "first_day": FIRST_DAY,
                "random": {"bots": len(luck), "all_started": len(luck) == RANDOM, "average": round(float(luck.mean()), 2), "top_5_percent": round(float(np.quantile(luck, .95)), 2), "candidate_beats": round(float((luck < mine).mean()), 3) if mine is not None else None} if len(luck) else None}
