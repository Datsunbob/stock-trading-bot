"""Evening copies of stock portfolios, beside the regular ones. Unproven, paper only.

Each follows the same decisions as its regular version, but trades what it can the evening they are made, against the quote
standing a millisecond before 16:30 New York, and finishes the rest at the next open. The trading itself is done by the long
test's own functions (at_close, at_open and tonight in lab/evening.py). Those quotes reach the free plan 15 minutes late, so the
trades are written down once the regular version has decided, usually about 17:00, at the 16:30 quotes."""
import asyncio
import json
import logging
from datetime import date, datetime, timedelta

from . import config, data, market
from .data import NY
from .feed import KNOWN
from .index_bots import IndexDesk

log = logging.getLogger("evening")
PREFIX = "evening-stock:"
FUNDS = ("SPY", "QQQ", "BIL")      # no extra cost for moving the price


class EveningStocks(IndexDesk):
    KEY, KIND = "evening_stocks", "evening_stock"

    def __init__(self, store, regular):
        super().__init__(store)
        self.regular, self.seen = regular, store.get("evening_stocks_seen")

    def names(self):
        return sorted({f for b in self.s.values() for f in (*b["shares"], *(b.get("want") or {}))} | {"SPY"})

    def cost(self, f):
        return self.regular.cost(f)

    def _save(self, seen=None):
        """Holdings and the decision they follow are saved in one step, so a restart never trades a decision twice."""
        rows = [(f"{self.KEY}_bots", json.dumps(self.s)), (f"{self.KEY}_prices", json.dumps(self.prices))]
        try:
            with self.store.write() as db:
                db.executemany("insert or replace into kv values(?,?)", rows + ([("evening_stocks_seen", json.dumps(seen))] if seen else []))
        except Exception:
            self.s = self.store.get(f"{self.KEY}_bots", {})
            raise
        self.seen = seen or self.seen

    async def refresh(self, client):
        if self.seen is None:               # starts with its regular version's first purchase, at the same open
            regular = self.regular.s
            if not all((regular.get(i) or {}).get("want") and not regular[i]["shares"] for i in KNOWN["evening_stocks"]):
                return
            self.s = {PREFIX + i: {"cash": config.BOT_CASH, "shares": {}, "trades": 0, "start": None, "want": dict(regular[i]["want"]), "done": []} for i in KNOWN["evening_stocks"]}
            self._save(self.store.get("stocks_seen"))
            return
        new = self.store.get("stocks_decision")
        if not new or new["seen"] <= self.seen:
            return
        now, day = datetime.now(NY), date.fromisoformat(f"{str(new['day'])[:4]}-{str(new['day'])[4:6]}-{str(new['day'])[6:]}")
        if now < datetime(day.year, day.month, day.day, 16, 51, tzinfo=NY):
            return
        off = self.paused()
        todo = {PREFIX + i: w for i, w in new["want"].items() if PREFIX + i in self.s and PREFIX + i not in off}
        intime = now < market.next_open(market.hours(day)[1] + timedelta(minutes=1))
        got, close = {}, {}
        if intime and todo:
            from .lab.evening import tonight
            self.status = "Trading the evening"
            await self._adjust(client, day)
            names = {f for i, w in todo.items() for f in (*w, *self.s[i]["shares"])}
            close = await self._closes(client, sorted(names), day)
            found = await tonight(config.DATA_DIR / "evening_stock_quotes.json", {market.as_int(day): names & set(close)})
            got = {f: (x[0] * close[f], max(x[1], self.cost(f)) + .0002 * (f not in FUNDS)) for (_, f), x in found.items()}
        at, traded, whole = datetime(day.year, day.month, day.day, 16, 30, tzinfo=NY), 0, 0
        for i, w in todo.items():
            b, done = self.s[i], set()
            if intime and {*w, *b["shares"]} <= set(close):
                from .lab.evening import at_close
                here = {*w, *b["shares"]}
                b["shares"], b["cash"], done, moved = at_close(b["shares"], b["cash"], w, {f: close[f] for f in here}, {f: got[f] for f in here & set(got)})
                if moved > .01:
                    self._note(b, at, {f: got[f][0] for f in here & set(got)})
                    traded += 1
                whole += done == here
                done = done if done != here else None
            b.update(want=None, done=[]) if done is None else b.update(want=dict(w), done=sorted(done))
        self.prices |= close
        self._save(new["seen"])
        if todo:
            self.store.event("Evening portfolios", f"{traded} of {len(todo)} portfolios traded at the 4:30 PM New York quotes, {whole} of them completely. The rest is finished at the next open")

    @staticmethod
    def _note(b, at, price):
        b["trades"] += 1
        b["start"], b["adjusted"] = b["start"] or at.isoformat(timespec="minutes"), at.date().isoformat()
        b["paid"] = {f: price.get(f, b.get("paid", {}).get(f)) for f in b["shares"]}

    async def _closes(self, client, names, day) -> dict:
        a, out = datetime(day.year, day.month, day.day, tzinfo=NY), {}
        for i in range(0, len(names), 200):
            r = await client.get(f"{data._ALPACA}/bars", params={"symbols": ",".join(names[i:i + 200]), "timeframe": "1Day", "start": a.isoformat(), "end": (a + timedelta(hours=16, minutes=30)).isoformat(), "adjustment": "raw", "feed": "sip", "limit": 1000}, headers=data._alpaca_headers())
            r.raise_for_status()
            out |= {f: b[-1]["c"] for f, b in (r.json().get("bars") or {}).items() if b}
        if "SPY" not in out and "SPY" in names:
            raise RuntimeError("closing prices are missing")
        return out

    async def step(self, client, now):
        from .lab.evening import at_open
        q, opened = await data.fetch_quotes(client, self.names()), market.hours(now.date())[0].timestamp()
        off = self.paused()
        busy = [i for i, b in self.s.items() if (b["shares"] if i in off else b.get("want"))]
        need = {"SPY"} | {f for i in busy for f in (*(self.s[i].get("want") or {}), *self.s[i]["shares"])}
        need -= {f for f, x in q.items() if x["time"] >= opened + 60}
        if busy and need and now.timestamp() >= opened + 1080:   # no trade on the live feed yet: use all exchanges, 16 minutes late
            q |= {f: x for f, x in (await data.late_quotes(client, sorted(need), now)).items() if x["time"] >= opened + 60}
        self.prices |= {f: x["price"] for f, x in q.items()}
        self.store.set(f"{self.KEY}_prices", self.prices)
        if now.timestamp() < opened + 60:
            return
        await self._adjust(client, now.date())
        fresh = {f for f, x in q.items() if x["time"] >= opened + 60}
        for i in busy:
            b = self.s[i]
            w, done = ({}, set()) if i in off else (b["want"], set(b["done"]))
            here = {*w, *b["shares"], "SPY"}
            stuck = here - fresh
            if "SPY" in stuck or stuck and now.timestamp() < opened + 1800:
                continue                                  # a stock gets half an hour to trade
            price = {f: self.prices.get(f) or b.get("paid", {}).get(f) or 1.0 for f in here}
            b["shares"], b["cash"], moved = at_open(b["shares"], b["cash"], w, done, price, stuck, {f: self.cost(f) for f in here}, "SPY")
            b.update(want=None, done=[])
            if moved > .01:
                self._note(b, now, price)
            self._save()

    def page(self):
        off, rows = self.paused(), []
        names = {r["id"]: r["name"] for r in self.regular.page()["rows"]}
        for i, t in KNOWN["evening_stocks"].items():
            b = self.s.get(PREFIX + i) or {"cash": config.BOT_CASH, "shares": {}, "trades": 0, "start": None}
            rows.append({"id": PREFIX + i, "name": names.get(i, i), "test": t, "live_pnl": round(self.value(b) - config.BOT_CASH, 2) if b["start"] else 0.0, "stopped": off.get(PREFIX + i, ""), "live_trades": b["trades"], "holding": sorted(b["shares"]), "next": b.get("want"), "started": b["start"]})
        return {"status": self.status, "rows": rows}
