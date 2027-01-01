"""The live early and after-hours bots give what the long test gives for the same minutes, however those arrive."""
import asyncio
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from tradebots import fast, longer_desk as ld, market, stops
from tradebots.data import NY
from tradebots.lab import extended2 as e2
from tradebots.strategies import Bars
from tradebots.trader import Store

at = lambda d, h, m=0: datetime(d.year, d.month, d.day, h, m, tzinfo=NY)


@pytest.fixture
def world(monkeypatch, tmp_path):
    """Two tickers, 120 sessions of made-up minutes. The bots start at session 100; the first ticker splits 2 for 1 two sessions later and pays a dividend after five."""
    sessions, d = [], date(2026, 6, 1)
    while len(sessions) < 108:
        if market.is_session(d):
            sessions.append(d)
        d += timedelta(days=1)
    names, g, full = ld.SYMBOLS[:2], np.random.default_rng(5), {}
    for s in names:
        t = np.concatenate([at(d, 4).timestamp() + 60 * np.arange(960) for d in sessions])
        c = 100 * np.exp(np.cumsum(g.normal(0, .0009, len(t))))
        o = np.r_[100, c[:-1]]
        keep = g.random(len(t)) > .1
        full[s] = {k: x[keep] for k, x in {"t": t, "o": o, "h": np.maximum(o, c) * 1.0003, "l": np.minimum(o, c) * .9997, "c": c, "v": g.uniform(50, 3000, len(t))}.items()}
    start, split, paid = sessions[100], sessions[102], sessions[105]
    monkeypatch.setattr(ld, "START", start)
    monkeypatch.setattr(ld, "SYMBOLS", names)
    pick = [b for b in ld.KNOWN["bots"]]
    bots = [b | {"ticker": s, "minutes": m} for s in names for m, b in ((60, pick[0]), (120, pick[5]), (180, pick[40]), (240, pick[90]), (120, pick[150]))]
    bots += [b | {"book": "leveraged"} for b in bots]
    monkeypatch.setattr(ld, "KNOWN", {"bots": bots, "costs": {s: ld.KNOWN["costs"][s] for s in names}})

    async def fetch(self, client, frame, a, z, adjustment):
        out = {}
        for s in names:
            b = full[s]
            b = {k: x[(b["t"] >= a.timestamp()) & (b["t"] <= z.timestamp())] for k, x in b.items()}
            if frame == "30Min":
                b = fast.resample(b, 1800)
            if frame == "1Day":
                days = [d for d in sessions if a.date() <= d <= z.date() and len(b["t"]) and at(d, 16).timestamp() <= b["t"][-1]]
                last = [np.searchsorted(b["t"], at(d, 16).timestamp()) - 1 for d in days]
                b = {"t": np.array([at(d, 0).timestamp() for d in days])} | {k: b[k][last] for k in "ohlcv"}
            when = np.array([datetime.fromtimestamp(x, NY).date() for x in b["t"]])
            if s == names[0] and len(b["t"]):   # `full` is in dollars after the split; before it, prices traded at twice that
                f = np.where(when < split, 2.0, 1.0)     # and then a 1% dividend, which leaves volume alone
                g = np.where(when < paid, 1 / .99, 1.0)
                if adjustment != "raw" and now[0].date() >= split:
                    f = np.ones(len(f))
                if adjustment == "all" and now[0].date() >= paid:
                    g = np.ones(len(g))
                b = b | {k: b[k] * f * g for k in "ohlc"} | {"v": b["v"] / f}
            out[s] = b
        return out
    now = [at(start, 3)]

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now[0]
    monkeypatch.setattr(ld, "datetime", Clock)
    monkeypatch.setattr(ld.LongerDesk, "_fetch", fetch)
    store = Store(tmp_path / "x.db")
    store.db.executescript(stops.SCHEMA)
    return sessions, full, bots, now, store, tmp_path


def whole_test(full, bots, start, end):
    """The long test itself over every minute up to `end`, except that nothing opens before `start`."""
    out = {}
    for bot in bots:
        s, size = bot["ticker"], 60 * bot["minutes"]
        raw = {k: x[full[s]["t"] < end] for k, x in full[s].items()}
        m, tm = e2.prepare(raw, True), fast.terms(s)
        b = fast.resample(raw, size)
        x = Bars(*(b[k] for k in "ohlcv"))
        with np.errstate(all="ignore"):
            sig = [np.asarray(y, bool) for y in ld.RULES[bot["sid"]].rule(x)]
        cost = e2.minute_costs(m, [np.array(c) for c in ld.KNOWN["costs"][s]], tm.cost)
        r, eq, _ = e2.play(m, b["c"], x.atr(), e2.signals_at(b, size, m, True), sig, ld.RULES[bot["sid"]], fast.exposure(bot["book"], s, size), tm, size, start, 0, cost)
        out[ld.bot_id(bot)] = 1000 * eq[-1], r[:, 0].sum()
    return out


def run(desk, now, times):
    for t in times:
        now[0] = t
        asyncio.run(desk.step(None, t))


def test_matches_the_long_test_however_minutes_arrive(world):
    sessions, full, bots, now, store, path = world
    desk = ld.LongerDesk(store, path / "a")
    run(desk, now, [at(sessions[100], 3)])
    assert not desk.rows
    g, traded, seen = np.random.default_rng(1), 0, {}
    for i, d in enumerate(sessions[100:107]):
        hours = sorted(g.uniform(4.3, 20.4, 6))
        if i == 4:
            hours = []                       # the service is down for a day
        for t, since in ((11, 0), (21, 11)):
            run(desk, now, [at(d, 0) + timedelta(hours=float(h)) for h in hours if since < h < t])
            if i == 1:
                desk = ld.LongerDesk(store, path / "a")   # a restart
            if hours:
                run(desk, now, [at(d, t, 7)])
                end = min(now[0] - ld.DELAY, at(d, 20)).replace(second=0).timestamp()
                want = whole_test(full, bots, at(sessions[100], 4).timestamp(), end)
                for k, (equity, trades) in want.items():
                    assert desk.rows[k]["equity"] == pytest.approx(equity, rel=1e-6), (k, d, t)
                    assert desk.rows[k]["trades"] == trades >= seen.get(k, 0)
                    seen[k] = trades
    assert sum(seen.values()) > 30 and [x[2:] for x in desk.factors] == [pytest.approx([.5, .5]), pytest.approx([.99, 1])]


def test_pause_keeps_the_past_and_sells(world):
    sessions, full, bots, now, store, path = world
    desk = ld.LongerDesk(store, path / "b")
    run(desk, now, [at(d, 20, 30) for d in sessions[100:103]])
    k = next(k for k, r in desk.rows.items() if r["side"])
    before = desk.rows[k]
    with store.write() as db:
        db.execute("insert into stops values('longer',?,'test','now',0)", (k,))
    run(desk, now, [at(sessions[103], 3)])
    assert desk.rows[k]["trades"] == before["trades"] and desk.page()["rows"][[ld.bot_id(b) for b in bots].index(k)]["stopped"] == "test"
    run(desk, now, [at(sessions[103], 20, 30)])
    sold = desk.rows[k]
    assert sold["side"] == 0 and sold["trades"] == before["trades"] + 1
    with store.write() as db:
        db.execute("delete from stops")
    run(desk, now, [at(sessions[103], 21)])
    assert desk.rows[k]["equity"] == sold["equity"]      # letting it go again does not rewrite the pause
