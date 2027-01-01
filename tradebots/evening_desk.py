"""Evening copies of fund strategies, beside the regular ones. Unproven, paper only.

Each decides on the day's closing prices and trades that evening against the quote standing a millisecond before 16:30 New York,
by the rules of the long test (lab/evening.py, whose functions it calls): every fund the order touches must have had $20,000
traded from 16:25 to 16:29 and a quote within the last minute no wider than 25 basis points each way. If one fails, the whole
order goes to the next open.

The free price plan shows those quotes 15 minutes late. So the trade is written down from 16:51 on, at the 16:30 quote. Trading
real money this way would need live whole-market quotes. After an outage that lasts past the next open, the missed order goes
to a later open; the long test has no outages."""
import asyncio
import json
import logging
from datetime import datetime, timedelta

import numpy as np

from . import config, data, index_bots, market
from .data import NY
from .feed import KNOWN

log = logging.getLogger("evening")
PREFIX = "evening:"


def decide(raw, last, following) -> dict:
    """{rule: its order at the last close, or None}, exactly as the long test asks for it."""
    dates = raw["SPY"]["date"]
    for f in index_bots.FUNDS:
        dates = np.intersect1d(dates, raw[f]["date"])
    if not len(dates) or dates[-1] != last:
        raise RuntimeError("the newest session is not available yet")
    px = {f: {k: raw[f][k][np.isin(raw[f]["date"], dates)] for k in ("o", "h", "l", "c", "date")} for f in index_bots.FUNDS}
    ends, first = index_bots.period_ends(dates, following), int(np.searchsorted(dates, index_bots.START)) - 1
    return {i: index_bots.targets(index_bots.BY_ID[i], px, ends, first)[-1] for i in KNOWN["evening"]}


class EveningDesk(index_bots.IndexDesk):
    KEY, KIND = "evening", "evening"

    def __init__(self, store, regular):
        super().__init__(store)
        self.regular = regular          # the desk of the regular versions: their holdings are what a new bot starts with
        self.done = store.get("evening_done")

    async def refresh(self, client):
        now = datetime.now(NY)
        d = now.date()
        last = d if market.is_session(d) and now >= datetime(d.year, d.month, d.day, 16, 51, tzinfo=NY) else market.previous_session(d)
        if self.done is None:           # starts with the next evening, never with one already past
            self._finish(last)
        if self.done >= market.as_int(last):
            return
        study = self.regular.study
        if not study or study["last"] != market.as_int(last):
            return                      # the regular desk has not finished today's prices yet
        self.status = "Trading the evening"
        following = market.next_open(market.hours(last)[1] + timedelta(minutes=1)).date()
        raw = await data.fetch_daily(list(index_bots.FUNDS), datetime(2015, 12, 28))
        raw = {f: {k: x[b["date"] <= market.as_int(last)] for k, x in b.items()} for f, b in raw.items()}
        orders = await asyncio.to_thread(decide, raw, market.as_int(last), market.as_int(following))
        weights = {r["id"]: r["weights"] for r in study["rows"]}
        # closing prices first: what each bot is worth when it decides
        close = await self._closes(client, last)
        intime = now < market.hours(following)[0]  # once the next session is open, step has brought share counts up to date itself
        if intime:
            await self._adjust(client, last)
        off, want = self.paused(), {}
        for i, order in orders.items():
            b, rule = self.s.setdefault(PREFIX + i, {"cash": config.BOT_CASH, "shares": {}, "trades": 0, "start": None}), index_bots.BY_ID[i]
            b["want"] = None            # an order from an earlier day that never traded is replaced, as the test does
            if PREFIX + i in off:
                continue
            if not b["shares"]:
                order = order or weights[i]
            elif order is not None and rule.kind == "vol":
                worth = b["cash"] + sum(q * close[f] for f, q in b["shares"].items())
                if abs(index_bots._exposure(rule, order) - index_bots._exposure(rule, {f: q * close[f] / worth for f, q in b["shares"].items()})) < 0.10:
                    order = None
            if order is not None:
                want[PREFIX + i] = {f: float(w) for f, w in order.items() if w > 0}
        night = {}
        if want and intime:
            from .lab.evening import tonight
            funds = {f for i, w in want.items() for f in (*w, *self.s[i]["shares"])}
            found = await tonight(config.DATA_DIR / "evening_quotes.json", {market.as_int(last): funds})
            night = {f: x for (_, f), x in found.items() if abs(x[0] - 1) <= .4}
        at, traded = datetime(last.year, last.month, last.day, 16, 30, tzinfo=NY), 0
        for i, w in want.items():
            b = self.s[i]
            if set(w) | set(b["shares"]) <= set(night):
                self._trade(i, b, w, {f: x[0] * close[f] for f, x in night.items()}, {f: max(x[1], index_bots.COST[f]) for f, x in night.items()}, at)
                traded += 1
            else:
                b["want"] = w
        self.prices |= close
        self._finish(last)
        if want:
            self.store.event("Evening funds", f"{traded} of {len(want)} orders traded at the 4:30 PM New York quote. {len(want) - traded} wait for the next open")

    def _finish(self, last):
        """Save the holdings and the evening they belong to in one step, so a restart never trades an evening twice."""
        done = market.as_int(last)
        try:
            with self.store.write() as db:
                db.executemany("insert or replace into kv values(?,?)", [(f"{self.KEY}_prices", json.dumps(self.prices)), (f"{self.KEY}_bots", json.dumps(self.s)), ("evening_done", json.dumps(done))])
        except Exception:
            self.s = self.store.get(f"{self.KEY}_bots", {})  # back to what is saved, so the next try starts clean
            raise
        self.done = done

    async def _closes(self, client, day) -> dict:
        a = datetime(day.year, day.month, day.day, tzinfo=NY)
        r = await client.get(f"{data._ALPACA}/bars", params={"symbols": ",".join(index_bots.FUNDS), "timeframe": "1Day", "start": a.isoformat(), "end": (a + timedelta(hours=16, minutes=30)).isoformat(), "adjustment": "raw", "feed": "sip", "limit": 1000}, headers=data._alpaca_headers())
        r.raise_for_status()
        out = {f: b[-1]["c"] for f, b in (r.json().get("bars") or {}).items() if b}
        if set(out) < set(index_bots.FUNDS):
            raise RuntimeError("closing prices are missing")
        return out

    def _trade(self, i, b, w, price, cost, at):
        old = {f: q * price[f] for f, q in b["shares"].items()}
        value, fee = b["cash"] + sum(old.values()), 0.0
        for _ in range(20):
            fee = sum(cost[f] * abs(w.get(f, 0) * (value - fee) - old.get(f, 0)) for f in set(w) | set(old))
        moved = sum(abs(w.get(f, 0) * (value - fee) - old.get(f, 0)) for f in set(w) | set(old))
        b.update(shares={f: float(x * (value - fee) / price[f]) for f, x in w.items()}, cash=0.0, want=None, trades=b["trades"] + int(moved > .01), adjusted=at.date().isoformat(), start=b["start"] or at.isoformat(timespec="minutes"), paid={f: price[f] for f in w})

    def page(self):
        off, rows = self.paused(), []
        for i, t in KNOWN["evening"].items():
            b = self.s.get(PREFIX + i) or {"cash": config.BOT_CASH, "shares": {}, "trades": 0, "start": None}
            rows.append({"id": PREFIX + i, "name": index_bots.BY_ID[i].name, "test": t, "live_pnl": round(self.value(b) - config.BOT_CASH, 2) if b["start"] else 0.0, "stopped": off.get(PREFIX + i, ""), "live_trades": b["trades"], "holding": sorted(b["shares"]), "next": b.get("want"), "started": b["start"]})
        return {"status": self.status, "rows": rows, "last_evening": self.done}
