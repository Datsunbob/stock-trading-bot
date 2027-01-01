"""The live evening portfolios do what their long test does, including stocks that can't trade and orders finished next morning."""
import asyncio
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from tradebots import evening_stocks as es, index_bots as ib, market, stops
from tradebots.data import NY
from tradebots.lab import evening
from tradebots.trader import Store


@pytest.fixture
def world(monkeypatch, tmp_path):
    g, d, days = np.random.default_rng(8), date(2027, 1, 4), []
    while len(days) < 60:
        if market.is_session(d):
            days.append(d)
        d += timedelta(days=1)
    names = ["SPY", "QQQ", "BIL", *(f"S{i}" for i in range(9))]
    C = 50 * np.exp(np.cumsum(g.normal(0, .02, (60, 12)), 0))
    O = C * np.exp(g.normal(0, .01, C.shape))
    live = g.random(C.shape) > .06
    live[:, 0] = True
    O[~live] = np.nan
    for t in range(60):                                       # the test's prices: a stock that does not trade keeps its last one
        for j in range(12):
            if not live[t, j]:
                O[t, j] = C[t, j] = C[t - 1, j] if t else 50.0
    ids = ["a", "b", "c"]
    plans = {i: {} for i in ids}
    for k, i in enumerate(ids):
        for t in range(-1, 60, 7 + k):
            j = g.choice(np.arange(1, 12), 4, replace=False)
            plans[i][t] = {names[x]: float(w) for x, w in zip((0, *j), g.dirichlet(np.ones(5)))}
    night = {(t, j): (float(np.exp(g.normal(0, .003))), float(g.uniform(1e-5, 1e-3))) for t in range(60) for j in range(12) if live[t, j] and g.random() < .6}
    now = [None]
    t_of = lambda: days.index(now[0].date())

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now[0]
    monkeypatch.setattr(es, "datetime", Clock)
    monkeypatch.setattr(es, "KNOWN", {"evening_stocks": {i: {"pnl": 1.0, "spy": 1.0, "worst": 20.0} for i in ids}})

    async def quotes(client, want):
        return {n: {"price": float(O[t_of(), names.index(n)]), "time": now[0].timestamp() - 5} for n in want if live[t_of(), names.index(n)]}

    async def late(client, want, at):
        return {}

    async def tonight(path, want):
        (day, some), = want.items()
        return {(day, n): night[t_of(), names.index(n)] for n in some if (t_of(), names.index(n)) in night}

    async def closes(self, client, want, day):
        return {n: float(C[t_of(), names.index(n)]) for n in want}

    async def same(self, client, today):
        pass
    monkeypatch.setattr(es.data, "fetch_quotes", quotes)
    monkeypatch.setattr(es.data, "late_quotes", late)
    monkeypatch.setattr(evening, "tonight", tonight)
    monkeypatch.setattr(es.EveningStocks, "_closes", closes)
    monkeypatch.setattr(es.EveningStocks, "_adjust", same)
    store = Store(tmp_path / "x.db")
    store.db.executescript(stops.SCHEMA)
    store.set("stocks_seen", 20261231)
    regular = SimpleNamespace(s={i: {"shares": {}, "want": plans[i][-1]} for i in ids}, cost=lambda f: .0002 if f in ("SPY", "QQQ", "BIL") else .0005, page=lambda: {"rows": []})
    return days, names, O, C, live, plans, night, now, store, regular


def test_live_matches_the_long_test(world):
    days, names, O, C, live, plans, night, now, store, regular = world
    cost = np.array([regular.cost(n) for n in names])
    want = {}
    for i, p in plans.items():
        when = np.array(sorted(p)) + 1                         # the test starts a day earlier, so there is a close to decide at
        idx = np.array([[names.index(n) for n in p[t]] for t in sorted(p)])
        w = np.array([list(p[t].values()) for t in sorted(p)])
        pad = lambda x: np.vstack([x[:1], x])
        at = lambda t, j: (x := night.get((t - 1, j))) and (x[0] * C[t - 1, j], max(x[1], cost[j]) + .0002 * (j > 2))
        want[i] = evening.split_rebalance(pad(O), pad(C), pad(live), when, idx, w, cost, 1, at)[0][1:]
    now[0] = datetime(2027, 1, 3, 12, tzinfo=NY)
    desk = es.EveningStocks(store, regular)
    asyncio.run(desk.refresh(None))
    for t, d in enumerate(days):
        now[0] = datetime(d.year, d.month, d.day, 9, 32, tzinfo=NY)
        asyncio.run(desk.step(None, now[0]))
        now[0] = now[0].replace(hour=10, minute=1)             # half an hour for the stocks that did not trade
        asyncio.run(desk.step(None, now[0]))
        for i in plans:
            b = desk.s[es.PREFIX + i]
            assert b["cash"] + sum(q * C[t, names.index(n)] for n, q in b["shares"].items()) == pytest.approx(1000 * want[i][t], rel=1e-9), (i, t)
        desk.prices |= {n: float(C[t, k]) for k, n in enumerate(names)}
        orders = {i: p[t] for i, p in plans.items() if t in p}
        if orders:
            store.set("stocks_decision", {"seen": market.as_int(d), "day": market.as_int(d), "want": orders})
        now[0] = now[0].replace(hour=16, minute=40)
        asyncio.run(desk.refresh(None))
        assert not orders or desk.seen < market.as_int(d)       # not before the quotes can be seen
        now[0] = now[0].replace(hour=17, minute=5)
        asyncio.run(desk.refresh(None))
        asyncio.run(desk.refresh(None))                         # asking again trades nothing more
        if t % 9 == 4:
            desk = es.EveningStocks(store, regular)             # a restart changes nothing
            desk.prices |= {n: float(C[t, k]) for k, n in enumerate(names)}
    assert sum(b["trades"] for b in desk.s.values()) > 30


def test_paused_and_missed_evening(world):
    days, names, O, C, live, plans, night, now, store, regular = world
    desk = es.EveningStocks(store, regular)
    now[0] = datetime(2027, 1, 3, 12, tzinfo=NY)
    asyncio.run(desk.refresh(None))
    def morning(d):
        for h, m in ((9, 32), (10, 1)):
            now[0] = datetime(d.year, d.month, d.day, h, m, tzinfo=NY)
            asyncio.run(desk.step(None, now[0]))
    morning(days[0])
    k = es.PREFIX + "a"
    store.set("stocks_decision", {"seen": market.as_int(days[0]), "day": market.as_int(days[0]), "want": {"b": {"SPY": 1.0}}})
    with store.write() as db:
        db.execute("insert into stops values('evening_stock',?,'test','now',0)", (k,))
    now[0] = datetime(days[1].year, days[1].month, days[1].day, 9, 40, tzinfo=NY)
    asyncio.run(desk.refresh(None))                             # the evening was missed: no trade at its prices
    assert desk.s[es.PREFIX + "b"]["want"] == {"SPY": 1.0} and desk.s[es.PREFIX + "b"]["done"] == []
    morning(days[1])
    assert not desk.s[k]["shares"] and desk.s[k]["cash"] > 900 and set(desk.s[es.PREFIX + "b"]["shares"]) == {"SPY"}
