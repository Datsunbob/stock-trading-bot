"""Catalyst bots that also trade early and in the evening, beside the regular ones. Unproven, paper only.

They are not simulated a second way: once a day's evening trading is over and its whole-market prices are out (about 20:25 New
York), the day is collected by the long test's own code and the long test's simulator (lab/catalyst_hours.py) runs over every
day since the start. So a live result is what the test would report for the same days, with the free feed's 15-minute delay
after 17:00 in it. Trades therefore appear once a day, not as they happen.

A day is saved as it was first collected and never changed, so a booked trade is not revised. Later days only add the prices
of stocks that are still held."""
import asyncio
import json
import logging
import pickle
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
from multiprocessing import get_context
from pathlib import Path

from . import catalyst as cat, config, data, market
from .catalyst_desk import CatalystDesk, bars_by_slot, fetch_bars
from .config import NY
from .lab import catalyst_hours as test

log = logging.getLogger("late catalyst")
KNOWN = json.loads((Path(__file__).parent / "catalyst_late_bots.json").read_text())["bots"]   # [{plan, size, test figures}]
START = date(2027, 1, 4)
WHEN = "Updated once a day, by about 9 PM New York"


def bot_id(b) -> str:
    return f"catalyst-late:{b['plan']}:{'half' if b['size'] < 1 else 'full'}"


def number(d) -> int:
    return d.year * 10000 + d.month * 100 + d.day


def joined(saved: dict) -> list:
    """The days in order, each holding the candles of stocks bought on earlier days, as the test's loader makes them."""
    days = {k: d | {"follow": {}} for k, d in sorted(saved.items())}
    for k, d in saved.items():
        for (later, s), b in d["follow_out"].items():
            if later in days:
                days[later]["follow"][k, s] = b
    return list(days.values())


def moment(at) -> float:
    day, slot = at
    return (datetime.strptime(str(day), "%Y%m%d").replace(hour=8, tzinfo=NY) + timedelta(minutes=5 * slot)).timestamp()


def simulate(saved, bots, off) -> dict:
    """The long test's simulator over every saved day."""
    days, extra = joined(saved["regular"]), {d["day"]: d for d in joined(saved["extra"])}
    rows = {}
    for b in bots:
        k = bot_id(b)
        r = test.run(cat.BY_ID[b["plan"]], days, extra, b["size"], "free", off.get(k, ()))
        whole = [cat.CASH, *map(float, r["curve"])]
        rows[k] = {"equity": whole[-1], "peak": max(whole), "trades": len(r["log"]), "wins": int(sum(x[6] > 0 for x in r["log"])), "holding": sorted(r["open"]), "halted": bool(r["halted"]),
                   "last_trade": moment(r["log"][-1][5]) if r["log"] else None,
                   "log": [{"ticker": x[0], "qty": x[1], "entry": x[2], "exit": x[3], "opened": moment(x[4]), "closed": moment(x[5]), "pnl": x[6], "reason": x[7], "why": x[8]} for x in r["log"]]}
    return rows


class CatalystLate:
    KIND = "catalyst_late"

    def __init__(self, store, folder=None):
        self.store, self.folder = store, Path(folder or config.DATA_DIR / "catalyst_late")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "days.pkl"
        self.days = pickle.loads(self.path.read_bytes()) if self.path.exists() else {"regular": {}, "extra": {}}
        self.off = store.get("catalyst_late_off", {})      # {bot: [days it was paused]}
        self.desk, self.rows, self.shown, self.waits, self.apart, self.status = None, {}, 0, {}, True, "Getting ready"

    # ---------------------------------------------------------------- collecting

    @staticmethod
    def newest(now) -> date:
        """The last session whose evening trading is over and published."""
        d = now.date()
        return d if market.is_session(d) and now >= datetime(d.year, d.month, d.day, 20, 25, tzinfo=NY) else market.previous_session(d)

    async def _ready(self, client, y):
        """What the collectors need for a year: volume patterns of the year before, and company names."""
        from .lab import old_news
        data.PRIORITY.set(data.HISTORY)
        if self.desk is None:
            self.desk = CatalystDesk(self.store, self.folder)
            self.desk.test_feed = "iex"
        years = range(START.year, y + 1)
        self.desk.curves = await old_news.curves(self.desk, client, self.folder / f"curves_{y}.json", years)
        return await test.curves(self.desk.slow, client, self.folder / f"usual_{y}.json", years), await self.desk._asset_names(client)

    async def prepare(self, client):
        """Before the first session: the slow part, reading two months of older headlines for the earnings dates."""
        await self._ready(client, START.year)
        d = START.replace(day=1)
        for _ in range(2):
            d = (d - timedelta(days=1)).replace(day=1)
            await self.desk._news_file(client, d.year, d.month)
        self.status = f"Ready. First trades possible {START:%A, %B %-d}"

    async def _month(self, client, y, m):
        """One month, by the long test's own code: (regular days, early and evening days)."""
        usual, names = await self._ready(client, y)
        a, b = self.folder / "regular.pkl.gz", self.folder / "extra.pkl.gz"
        await self.desk._month(client, names, y, m, a)
        await test.month(self.desk, client, names, y, m, b, usual, seeds=0)
        return [await asyncio.to_thread(_raw, f) for f in (a, b)]

    async def collect(self, client, d):
        """Every session up to d that is not saved yet, and d's prices of stocks bought in the sessions before."""
        sessions, x = [], d
        while x >= START:
            sessions.insert(0, x)
            x = market.previous_session(x)
        last = max(self.days["extra"], default=0)
        missing = [x for x in sessions if number(x) > last]  # a day is never added behind one already booked
        found = {"regular": {}, "extra": {}}
        for y, m in sorted({(x.year, x.month) for x in missing}):
            for name, days in zip(found, await self._month(client, y, m)):
                found[name] |= {x["day"]: x for x in days}
        for x in list(missing):
            there = [number(x) in f for f in found.values()]
            if not any(there) and x < d:                    # no index prices either, and a later day has them: the market was shut
                log.warning("no session on %s", x)
                missing.remove(x)
            elif not all(there):
                raise RuntimeError(f"{x} is not complete yet")
        sessions = [x for x in sessions if x in missing or number(x) in self.days["extra"]]
        # the prices of later days all come from _follow, which checks their scale and never sees an unfinished day
        whole = {name: {k: x | {"follow_out": dict(x["follow_out"])} for k, x in self.days[name].items()} | {number(x): found[name][number(x)] | {"follow_out": {}} for x in missing} for name in found}
        await self._follow(client, whole, sessions, missing)
        for q in self.store.rows("select bot, at from stops where kind=?", self.KIND):     # a pause counts for whole days, from the day it was made on
            since = number(datetime.fromisoformat(q["at"]).date())                       # saved first, so no day is ever shown without it
            self.off[q["bot"]] = sorted({*self.off.get(q["bot"], []), *(number(x) for x in missing if number(x) >= since)})
        self.store.set("catalyst_late_off", self.off)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(whole))
        tmp.replace(self.path)
        self.days = whole                                   # only once it is safely on disk
        return missing

    async def _follow(self, client, whole, sessions, missing):
        """The prices, in the days after, of stocks that may be held overnight. They are looked up for the setups as saved, because
        a headline revised since could drop its stock from a fresh collection."""
        for name, feed, opens, size in (("regular", "iex", 570, 0), ("extra", "sip", test.OPENS, test.PRE + test.POST)):
            for i, bought in enumerate(sessions):
                day = whole[name][number(bought)]
                stocks = sorted({x.symbol for x in (q[0] if name == "extra" else q for q in day["setups"]) if x.can_hold})
                at = lambda x, h: datetime(x.year, x.month, x.day, h, tzinfo=NY)
                end = at(bought, 8) + timedelta(days=7) if name == "extra" else market.hours(bought)[1] + timedelta(days=7)     # the test looks no further
                later = [x for x in sessions[i + 1:] if x in missing and at(x, 4) < end]
                if not stocks or not later:
                    continue
                when = lambda r: datetime.fromisoformat(r["t"].replace("Z", "+00:00")).astimezone(NY).date()

                async def closes(kind):
                    return {t: {when(r): r["c"] for r in rows} for t, rows in (await fetch_bars(self.desk.slow, client, stocks, "1Day", at(bought, 0), at(bought, 23), kind)).items()}
                raw, split = await closes("raw"), await closes("split")
                rows = await fetch_bars(self.desk.slow, client, stocks, "5Min", at(bought, 23) if name == "extra" else market.hours(bought)[1], min(at(later[-1], 20) - timedelta(seconds=1), end), "split", feed)
                if await closes("split") != split:
                    raise RuntimeError("a split was booked in between")
                for t in stocks:
                    a, b = raw.get(t, {}).get(bought), split.get(t, {}).get(bought)
                    if not a or not b:
                        if rows.get(t):
                            self.waits[t, bought] = self.waits.get((t, bought), 0) + 1
                            if self.waits[t, bought] <= 12: # usually back soon: try again for two hours before going without
                                raise RuntimeError(f"no close for {t} on {bought}")
                            log.warning("%s has later prices but no close on %s", t, bought)
                        continue
                    traded = sorted({when(q) for q in rows.get(t, [])})[:4]                 # the first four days with any print, as in the test
                    for x in (x for x in later if x in traded):
                        slots = bars_by_slot([q for q in rows.get(t, []) if when(q) == x], test.regular(x) + size, a / b, opens)   # the price scale of the day it was bought
                        if slots:
                            day["follow_out"][number(x), t] = slots

    # ---------------------------------------------------------------- results

    def paused(self) -> dict:
        return {r["bot"]: r["reason"] for r in self.store.rows("select bot, reason from stops where kind=?", self.KIND)}

    def replay(self, apart=False):
        """apart: in a process of its own. The simulator changes the trading cost and risk it shares with the regular bots while
        it places an order, which must never reach them."""
        job = self.days, KNOWN, self.off
        if apart:
            with ProcessPoolExecutor(1, get_context("spawn")) as pool:
                self.rows = pool.submit(simulate, *job).result()
        else:
            self.rows = simulate(*job)
        self.shown = max(self.days["extra"])

    def _note_pauses(self, now):
        """Every ten minutes: today counts as paused for a bot that is paused now, also if it is let go before the day is collected."""
        today, new = number(now.date()), False
        for k in self.paused():
            if today not in self.off.get(k, []) and today > max(self.days["extra"], default=0):
                self.off[k], new = sorted({*self.off.get(k, []), today}), True
        if new:
            self.store.set("catalyst_late_off", self.off)

    async def step(self, client, now):
        self._note_pauses(now)
        d = self.newest(now)
        if d < START:
            if self.desk is None or not self.status.startswith("Ready"):
                await self.prepare(client)
            return
        if number(d) == self.shown:
            return
        if not self.rows and self.days["extra"]:            # after a restart, first show what is already booked
            await asyncio.to_thread(self.replay, self.apart)
            if number(d) == self.shown:
                self.status = f"Trades to {d:%A, %B %-d}. {WHEN}"
                return
        self.status = f"Collecting {d:%A, %B %-d}"
        before = sum(r["trades"] for r in self.rows.values())
        if number(d) not in self.days["extra"]:
            await self.collect(client, d)
        await asyncio.to_thread(self.replay, self.apart)
        log.info("%s: %d bots, %+d closed trades", d, len(self.rows), sum(r["trades"] for r in self.rows.values()) - before)
        self.status = f"Trades to {d:%A, %B %-d}. {WHEN}"

    async def loop(self):
        async with data.new_client(60) as client:
            while True:
                try:
                    await self.step(client, datetime.now(NY))
                except Exception as e:
                    log.exception("early and evening catalyst bots")
                    self.status = f"Retrying: {type(e).__name__}"
                await asyncio.sleep(600)

    def page(self):
        off, out = self.paused(), []
        for b in KNOWN:
            k = bot_id(b)
            r = self.rows.get(k) or {"equity": cat.CASH, "peak": cat.CASH, "trades": 0, "wins": 0, "holding": [], "halted": False, "last_trade": None, "log": []}
            out.append(r | {"id": k, "name": cat.BY_ID[b["plan"]].name + f", {'half' if b['size'] < 1 else 'full'} size in the extra hours", "test": b["test"], "live_pnl": round(r["equity"] - cat.CASH, 2), "stopped": off.get(k, "") or ("67% below its best value" if r["halted"] else "")})
        return {"status": self.status, "rows": out}


def _raw(path):
    """A month's days as they were collected, with the later prices not yet handed on."""
    import gzip
    with gzip.open(path, "rb") as f:
        return pickle.load(f)
