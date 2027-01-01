"""Early, regular and after-hours trading on 60-minute to 4-hour candles, beside the regular fast bots. Unproven, paper only.

These bots are not simulated a second way: every few minutes the long test's own simulator (lab/extended2.py) runs again from
the first day over the minutes that have arrived, so a live result is what the test would report for the same minutes. It acts on
a minute only once a live bot could have known it, with the free feed's 15-minute delay outside 8:00 to 17:00 New York.

Whole-market minutes come 16 minutes late on the free plan, so each trade shows up here about that much after the moment it is
booked at. Minutes are saved as they came and never changed, so a booked trade is not revised. Splits and dividends rescale the
days before them, as in the test."""
import asyncio
import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from . import config, data, fast, market
from .data import NY
from .strategies import Bars

log = logging.getLogger("longer")
PREFIX = "longer:"
KNOWN = json.loads((Path(__file__).parent / "longer_bots.json").read_text())   # {"bots": [...], "costs": {ticker: [minutes, costs]}}
START = date(2027, 1, 4)
HISTORY = 400          # calendar days of candles before START: about four times the longest average any rule uses
DELAY = timedelta(minutes=16)
RULES = {r.id: r for r in fast.RULES}
SYMBOLS = sorted({b["ticker"] for b in KNOWN["bots"]})
E0 = datetime(1970, 1, 1).toordinal()


def bot_id(b) -> str:
    return f"{PREFIX}{b['ticker']}:{b['minutes']}:{b['book']}:{b['sid']}"


def day_number(d: date) -> int:
    return d.toordinal() - E0


class LongerDesk:
    KEY, KIND = "longer", "longer"

    def __init__(self, store, folder=None):
        self.store, self.folder = store, Path(folder or config.DATA_DIR / "longer")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.history, self.days, self.upto = {}, {}, None        # {ticker: half-hour candles}, {day: {ticker: minutes}}, newest minute's end
        saved = store.get("longer_factors", {"days": [], "factors": []})
        self.factors, self.adjusted = saved["factors"], saved["days"]   # [day, ticker, price factor, split factor] for the days before it
        self.off = store.get("longer_off", {})                   # {bot: [[from, to or None], ...]}: when it was paused
        self.rows, self.status = {}, "Waiting for the first session"
        for path in sorted(self.folder.glob("day-*.npz")):
            self._take(date.fromisoformat(path.stem[4:]), self._load(path))

    # ---------------------------------------------------------------- minutes

    @staticmethod
    def _load(path) -> dict:
        out = {}
        with np.load(path) as z:
            for k in z.files:
                if k != "upto":
                    s, c = k.rsplit(".", 1)
                    out.setdefault(s, {})[c] = z[k]
            out["upto"] = float(z["upto"]) if "upto" in z.files else None
        return out

    def _save(self, name, tables, upto=None):
        tmp = self.folder / f"new-{name}.npz"
        np.savez(tmp, **{f"{s}.{c}": x for s, b in tables.items() for c, x in b.items()}, **({"upto": upto} if upto else {}))
        tmp.rename(self.folder / f"{name}.npz")

    def _take(self, d, tables):
        self.upto = tables.pop("upto")
        self.days[d] = tables

    async def _fetch(self, client, frame, start, end, adjustment) -> dict:
        rows = {s: [] for s in SYMBOLS}
        async for body in fast._pages(client, f"{data._ALPACA}/bars", {"symbols": ",".join(SYMBOLS), "timeframe": frame, "start": start.isoformat(), "end": end.isoformat(), "limit": 10000, "adjustment": adjustment, "feed": "sip"}):
            for s, b in (body.get("bars") or {}).items():
                rows[s] += [(x["t"], x["o"], x["h"], x["l"], x["c"], x["v"]) for x in b]
        out = {}
        for s, r in rows.items():
            a = np.array([x[1:] for x in r], float).reshape(-1, 5)
            out[s] = {"t": fast._epoch([x[0] for x in r]) if r else np.zeros(0)} | dict(zip("ohlcv", a.T))
        return out

    async def _ratios(self, client, first, last, kind="all") -> dict:
        """{ticker: {day: adjusted close / traded close}} as of now. kind "split" leaves dividends out."""
        a, z = (datetime(d.year, d.month, d.day, h, tzinfo=NY) for d, h in ((first, 0), (last, 23)))
        z = min(z, datetime.now(NY) - DELAY)
        raw, adj = await self._fetch(client, "1Day", a, z, "raw"), await self._fetch(client, "1Day", a, z, kind)
        day = lambda b: [datetime.fromtimestamp(t, NY).date() for t in b["t"]]
        return {s: {d: y / x for d, x, e, y in zip(day(raw[s]), raw[s]["c"], day(adj[s]), adj[s]["c"]) if d == e} for s in SYMBOLS}

    async def _load_history(self, client):
        path = self.folder / "history.npz"
        if not path.exists():
            last = market.previous_session(START)
            end = datetime(last.year, last.month, last.day, 20, tzinfo=NY)
            if datetime.now(NY) < end + DELAY:
                return False
            # half-hour candles build the same hours as minutes do, in a fraction of the download
            data.PRIORITY.set(data.HISTORY)                       # about 600 requests, once
            b = await self._fetch(client, "30Min", end - timedelta(days=HISTORY), end - timedelta(seconds=1), "all")
            r, split = await self._ratios(client, last, last), await self._ratios(client, last, last, "split")
            for s, x in b.items():                                # quoted in the last session's own dollars
                for k in "ohlc":
                    x[k] = x[k] / r[s][last]
                x["v"] = x["v"] * split[s][last]
            self._save("history", b)
        data.PRIORITY.set(data.LIVE)
        self.history = {s: self._inside(x) for s, x in self._load(path).items() if s != "upto"}
        return True

    @staticmethod
    def _inside(b) -> dict:
        from .lab.extended import EARLY, LATE
        day, sec = fast.session_seconds(b["t"]) if len(b["t"]) else (b["t"], b["t"])
        keep = (sec >= EARLY) & (sec < LATE)
        return {k: x[keep] for k, x in b.items()}

    async def _adjust(self, client, d):
        """Before a day's first minute: what today's splits and dividends do to the prices before it."""
        before = market.previous_session(d)
        r, split = await self._ratios(client, before, d), await self._ratios(client, before, d, "split")
        new = []
        for s in SYMBOLS:
            if before not in r[s]:
                raise RuntimeError(f"no close for {s} on {before}")
            f = r[s][before] / r[s].get(d, 1.0)
            if abs(f - 1) > 5e-5:      # smaller is rounding in the prices
                new.append([d.isoformat(), s, f, split[s][before] / split[s].get(d, 1.0)])  # dividends change prices, not volume
        self.store.set("longer_factors", {"days": [*self.adjusted, d.isoformat()], "factors": self.factors + new})
        self.factors, self.adjusted = self.factors + new, [*self.adjusted, d.isoformat()]

    async def collect(self, client, now) -> bool:
        """Add the minutes that have become available. True if there are new ones."""
        known = now - DELAY
        d = max(self.days) if self.days else None
        d = START if d is None else d if self.upto < self._end(d).timestamp() else market.next_open(market.hours(d)[1] + timedelta(minutes=1)).date()
        opening = datetime(d.year, d.month, d.day, 4, tzinfo=NY)
        if known <= opening:
            return False
        end = min(known.replace(second=0, microsecond=0), self._end(d))
        start = datetime.fromtimestamp(self.upto, NY) if d in self.days else opening
        if end <= start:
            return False
        if d not in self.days and d.isoformat() not in self.adjusted:
            await self._adjust(client, d)
        new = await self._fetch(client, "1Min", start, end - timedelta(seconds=1), "raw")
        old = self.days.get(d)
        tables = {s: {k: np.append(old[s][k], new[s][k]) for k in new[s]} for s in SYMBOLS} if old else new
        self._save(f"day-{d.isoformat()}", tables, end.timestamp())
        self._take(d, tables | {"upto": end.timestamp()})
        return True

    @staticmethod
    def _end(d):
        return datetime(d.year, d.month, d.day, 20, tzinfo=NY)

    # ---------------------------------------------------------------- results

    def series(self, s) -> tuple:
        """(half-hour candles before START, minutes since, dollars traded in each), in the newest day's dollars."""
        scale = lambda d: np.prod([(f, v) for at, x, f, v in self.factors if x == s and date.fromisoformat(at) > d] or [(1.0, 1.0)], axis=0)
        put = lambda b, f: {k: x if k == "t" else x / f[1] if k == "v" else x * f[0] for k, x in b.items()}
        past = put(self.history[s], scale(market.previous_session(START)))
        parts = [put(b[s], scale(d)) for d, b in sorted(self.days.items()) if s in b]
        traded = [b[s]["c"] * b[s]["v"] for _, b in sorted(self.days.items()) if s in b]   # dollars that changed hands then, never rescaled
        return past, {k: np.concatenate([p[k] for p in parts]) for k in "tohlcv"}, np.concatenate(traded)

    def replay(self) -> dict:
        from .lab import extended2 as e2
        out, begins = {}, datetime(START.year, START.month, START.day, 4, tzinfo=NY).timestamp()
        for s in SYMBOLS:
            past, m, traded = self.series(s)
            if not len(m["t"]):
                continue
            m, tm = e2.prepare(m, True) | {"money": np.append(0, np.cumsum(traded))[:-1]}, fast.terms(s)
            cost = e2.minute_costs(m, [np.array(x) for x in KNOWN["costs"][s]], tm.cost)
            for minutes in sorted({b["minutes"] for b in KNOWN["bots"] if b["ticker"] == s}):
                size = 60 * minutes
                b = fast.resample({k: np.append(past[k], m[k]) for k in "tohlcv"}, size)
                when, x = e2.signals_at(b, size, m, True), Bars(*(b[k] for k in "ohlcv"))
                when[0][:max(np.searchsorted(b["t"], begins - 86400 * (START - market.previous_session(START)).days) , 0)] = 0.0  # only the last day before START can still send an order
                atr, done = x.atr(), {}
                for bot in (b for b in KNOWN["bots"] if b["ticker"] == s and b["minutes"] == minutes):
                    rule, k = RULES[bot["sid"]], bot_id(bot)
                    if rule.id not in done:
                        with np.errstate(all="ignore"):
                            done[rule.id] = [np.asarray(y, bool) for y in rule.rule(x)]
                    off = np.zeros(len(m["t"]), bool)
                    for a, z in self.off.get(k, []):
                        off |= (m["t"] >= a) & (m["t"] < (z or np.inf))
                    r, eq, st = e2.play(m, b["c"], atr, when, done[rule.id], rule, fast.exposure(bot["book"], s, size), tm, size, begins, 0, cost, off)
                    side, entry, qty, _, began, latest = (float(v) for v in st)
                    out[k] = {"equity": config.BOT_CASH * float(eq[-1]), "peak": config.BOT_CASH * max(1.0, float(eq.max())), "trades": int(r[:, 0].sum()), "wins": int(r[:, 1].sum()), "side": int(side),
                              "entry": entry if side else None, "started": began or None, "last_trade": latest or None}
        return out

    def paused(self) -> dict:
        return {r["bot"]: r["reason"] for r in self.store.rows("select bot, reason from stops where kind=?", self.KIND)}

    def _mark_pauses(self, now):
        """A pause counts from the moment it is seen, and so does its end: booked trades stay as they are."""
        stopped, changed = self.paused(), False
        for k in {*stopped, *self.off}:
            spans = self.off.setdefault(k, [])
            live = bool(spans) and spans[-1][1] is None
            if k in stopped and not live:
                spans.append([now.timestamp(), None]); changed = True
            elif k not in stopped and live:
                spans[-1][1] = now.timestamp(); changed = True
        if changed:
            self.store.set("longer_off", self.off)
        return changed

    async def step(self, client, now):
        if not self.history and not await self._load_history(client):
            return
        fresh = self._mark_pauses(now)
        while await self.collect(client, now):
            fresh = True
        if self.days and (fresh or not self.rows):
            before, rows = sum(r["trades"] for r in self.rows.values()), await asyncio.to_thread(self.replay)
            self.rows = rows
            log.info("%d bots, %d closed trades (%+d), minutes to %s", len(rows), sum(r["trades"] for r in rows.values()), sum(r["trades"] for r in rows.values()) - before, datetime.fromtimestamp(self.upto, NY))
        self.status = f"Minutes to {datetime.fromtimestamp(self.upto, NY):%a %b %-d, %-I:%M %p} New York" if self.upto else "Ready. First trades possible Monday, January 4, from 4:00 AM New York"

    async def loop(self):
        async with data.new_client(60) as client:
            while True:
                try:
                    await self.step(client, datetime.now(NY))
                except Exception as e:
                    log.exception("early and after-hours bots")
                    self.status = f"Retrying: {type(e).__name__}"
                await asyncio.sleep(300)

    def page(self):
        off, out = self.paused(), []
        for b in KNOWN["bots"]:
            k = bot_id(b)
            r = self.rows.get(k) or {"equity": config.BOT_CASH, "trades": 0, "wins": 0, "side": 0, "entry": None, "started": None, "last_trade": None}
            out.append(r | {"id": k, "name": f"{b['ticker']} {b['minutes']}m {RULES[b['sid']].name}", "ticker": b["ticker"], "minutes": b["minutes"], "book": b["book"], "test": {x: b[x] for x in ("pnl", "spy", "worst", "regular", "twice", "trades")}, "live_pnl": round(r["equity"] - config.BOT_CASH, 2), "stopped": off.get(k, "")})
        return {"status": self.status, "rows": out, "upto": self.upto}
