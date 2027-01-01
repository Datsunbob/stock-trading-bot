"""The live evening fund bots do what their long test does, order by order."""
import asyncio
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from tradebots import evening_desk as ed, index_bots as ib, market, stops
from tradebots.data import NY
from tradebots.lab import evening
from tradebots.trader import Store

day = lambda x: date(int(x) // 10000, int(x) // 100 % 100, int(x) % 100)


@pytest.fixture
def world(monkeypatch, tmp_path):
    g, d, dates = np.random.default_rng(3), date(2026, 1, 2), []
    while d < date(2028, 1, 20):
        if market.is_session(d):
            dates.append(market.as_int(d))
        d += timedelta(days=1)
    dates, px = np.array(dates, float), {}
    for f in ib.FUNDS:
        s = .0002 if f == ib.CASH else .015
        c = 100 * np.exp(np.cumsum(g.normal(0, s, len(dates))))
        px[f] = {"date": dates, "o": np.r_[100, c[:-1]] * np.exp(g.normal(0, s / 3, len(dates))), "h": c, "l": c, "c": c, "v": np.ones(len(dates))}
    monkeypatch.setattr(ib, "START", 20271001)
    night = {(int(t), f): (float(np.exp(g.normal(0, .002))), float(g.uniform(1e-5, 5e-4))) for t in dates for f in ib.FUNDS if g.random() > .05}
    now = [None]

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now[0]
    monkeypatch.setattr(ed, "datetime", Clock)
    monkeypatch.setattr(ib, "datetime", Clock)

    async def daily(names, start):
        return {f: {k: x[dates <= market.as_int(now[0].date())] for k, x in px[f].items()} for f in names}

    async def tonight(path, want):
        (t, funds), = want.items()
        return {(t, f): night[t, f] for f in funds if (t, f) in night}

    async def quotes(client, names):
        t = int(np.searchsorted(dates, market.as_int(now[0].date())))
        return {f: {"price": float(px[f]["o"][t]), "time": now[0].timestamp() - 5} for f in names}

    async def closes(self, client, d):
        return {f: float(px[f]["c"][int(np.searchsorted(dates, market.as_int(d)))]) for f in ib.FUNDS}

    async def same(self, client, today):  # no splits or dividends in these prices
        pass
    monkeypatch.setattr(ib.data, "fetch_daily", daily)
    monkeypatch.setattr(ib.data, "fetch_quotes", quotes)
    monkeypatch.setattr(evening, "tonight", tonight)
    monkeypatch.setattr(ed.EveningDesk, "_closes", closes)
    monkeypatch.setattr(ed.EveningDesk, "_adjust", same)
    store = Store(tmp_path / "x.db")
    store.db.executescript(stops.SCHEMA)
    regular = SimpleNamespace(study={"last": 0, "rows": [{"id": i, "weights": {}} for i in ib.BY_ID]})
    return px, dates, night, now, store, regular


def run(desk, now, d, regular, close=None):
    now[0] = datetime(d.year, d.month, d.day, 9, 32, tzinfo=NY)
    asyncio.run(desk.refresh(None))
    asyncio.run(desk.step(None, now[0]))
    if close:
        close()
    regular.study["last"] = market.as_int(d)
    now[0] = now[0].replace(hour=16, minute=52)
    asyncio.run(desk.refresh(None))


def test_live_matches_the_long_test(world):
    px, dates, night, now, store, regular = world
    desk, first = ed.EveningDesk(store, regular), int(np.searchsorted(dates, ib.START)) - 1
    assert len(ed.KNOWN["evening"]) == 23
    now[0] = datetime.combine(day(dates[first - 1]), datetime.min.time(), NY).replace(hour=18)
    regular.study["last"] = int(dates[first - 1])
    asyncio.run(desk.refresh(None))
    assert not desk.s                                            # an evening already past is left alone
    ends = ib.period_ends(dates, 20280120)
    want = {i: evening.same_evening(ib.BY_ID[i], px, ends, first, night) for i in ed.KNOWN["evening"]}
    for t in range(first, len(dates) - 1):
        def close():                                             # the test values the account at the close, before the evening's trades
            for i, (eq, _, _) in want.items():
                b = desk.s.get(ed.PREFIX + i, {"cash": 1000.0, "shares": {}})
                assert b["cash"] + sum(q * px[f]["c"][t] for f, q in b["shares"].items()) == pytest.approx(1000 * eq[t]), (i, t)
        run(desk, now, day(dates[t]), regular, close)
        if t == first + 20:
            desk = ed.EveningDesk(store, regular)                # a restart changes nothing
    assert sum(b["trades"] for b in desk.s.values()) > 60 and any(done < asked for _, asked, done in want.values())
    assert {r["id"] for r in desk.page()["rows"]} == set(desk.s)


def test_paused_bot_sells_at_the_next_open(world):
    px, dates, _, now, store, regular = world
    desk, t = ed.EveningDesk(store, regular), 330
    now[0] = datetime.combine(day(dates[t - 1]), datetime.min.time(), NY).replace(hour=18)
    regular.study["last"] = int(dates[t - 1])
    asyncio.run(desk.refresh(None))
    regular.study["rows"] = [{"id": i, "weights": {"SPY": 1.0}} for i in ib.BY_ID]
    run(desk, now, day(dates[t]), regular); run(desk, now, day(dates[t + 1]), regular)
    k = next(iter(desk.s))
    assert desk.s[k]["shares"]
    with store.write() as db:
        db.execute("insert into stops values('evening',?,'test','now',0)", (k,))
    run(desk, now, day(dates[t + 2]), regular); run(desk, now, day(dates[t + 3]), regular)
    assert not desk.s[k]["shares"] and desk.s[k]["cash"] > 900


def test_failed_save_is_tried_again_from_the_start(world, monkeypatch):
    px, dates, _, now, store, regular = world
    desk, t = ed.EveningDesk(store, regular), 330
    now[0] = datetime.combine(day(dates[t - 1]), datetime.min.time(), NY).replace(hour=18)
    regular.study["last"] = int(dates[t - 1])
    asyncio.run(desk.refresh(None))
    regular.study |= {"last": int(dates[t]), "rows": [{"id": i, "weights": {"SPY": 1.0}} for i in ib.BY_ID]}
    now[0] = datetime.combine(day(dates[t]), datetime.min.time(), NY).replace(hour=17)
    write = type(store).write

    def broken(self):
        raise OSError("disk full")
    monkeypatch.setattr(type(store), "write", broken)
    with pytest.raises(OSError):
        asyncio.run(desk.refresh(None))
    assert not desk.s and desk.done == int(dates[t - 1])
    monkeypatch.setattr(type(store), "write", write)
    asyncio.run(desk.refresh(None))
    assert len(desk.s) == 23 and desk.done == int(dates[t])
