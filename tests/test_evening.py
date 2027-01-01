import asyncio
import json
import logging

import numpy as np

from tradebots import index_bots
from tradebots.lab import evening


def test_funds_evening_price_replaces_the_next_open(tmp_path, monkeypatch, caplog):
    from datetime import date, timedelta
    d, days = date(2015, 12, 28), []
    while d < date(2026, 12, 31):
        if d.weekday() < 5:
            days.append(d.year * 10000 + d.month * 100 + d.day)
        d += timedelta(days=1)
    n, g = len(days), np.random.default_rng(1)
    raw = {}
    for f in index_bots.FUNDS:
        c = 100 * np.exp(np.cumsum(g.normal(.0003, .01, n)))
        raw[f] = {"date": np.array(days), "c": c, "h": c, "l": c, "o": np.append(100, c[:-1]) * np.exp(g.normal(0, .01, n))}

    async def daily(*a, **k): return raw
    async def tonight(path, want): return {(day, f): (1.0, .0001) for day, fs in want.items() for f in fs}
    monkeypatch.setattr(evening.data, "fetch_daily", daily)
    monkeypatch.setattr(evening, "tonight", tonight)
    caplog.set_level(logging.INFO, "lab")
    asyncio.run(evening.funds(tmp_path, 20261231))
    rows = {r["id"]: r for m in caplog.messages if m.startswith("EVENING {") for r in [json.loads(m[8:])]}
    assert len(rows) == len(index_bots.RULES)
    hold = rows["hold-SPY"]
    assert abs(hold["evening"] - hold["spy"]) < 40  # a held fund gains nothing from the evening
    assert sum(r["evening"] != r["morning"] for r in rows.values()) > 20


def test_the_evening_simulator_trades_all_or_nothing(monkeypatch):
    n, g = 900, np.random.default_rng(3)
    days = np.array([int((np.datetime64("2016-01-01") + k).astype(str).replace("-", "")) for k in range(n)])
    px = {}
    for f in index_bots.FUNDS:
        c = 100 * np.exp(np.cumsum(g.normal(.0003, .01, n)))
        px[f] = {"date": days, "c": c, "h": c, "l": c, "o": np.append(100, c[:-1]) * np.exp(g.normal(0, .01, n))}
    ends = index_bots.period_ends(days, 20300101)
    for r in index_bots.RULES:  # nothing fills in the evening: the live rules' own simulator gives the same account
        eq, asked, done = evening.same_evening(r, px, ends, 260, {})
        assert done == 0 and np.allclose(eq, index_bots.simulate(r, px, ends, 260)["equity"])
    r = index_bots.BY_ID["trend-SPY-200-bil"]
    only = {(int(d), "SPY"): (1.0, 0.0) for d in days}  # one side of a switch has no evening price, so the switch waits
    w = index_bots.targets(r, px, ends, 260)
    eq, asked, done = evening.same_evening(r, px, ends, 260, only)
    assert done <= 1 and asked > 3


def world(n=400, m=12, seed=4):
    g = np.random.default_rng(seed)
    C = 50 * np.exp(np.cumsum(g.normal(.0003, .02, (n, m)), 0))
    O = np.vstack([C[:1], C[:-1]]) * np.exp(g.normal(0, .008, (n, m)))
    when = np.arange(99, n - 1, 15)
    idx = np.array([np.r_[g.permutation(np.arange(3, m))[:5], 2] for _ in when])
    w = np.tile(np.r_[np.full(5, .16), .2], (len(when), 1))
    return O, C, g.random((n, m)) > .02, when, idx, w, np.full(m, .0005)


def test_portfolio_without_evening_trades_matches_the_next_open():
    from tradebots.lab.portfolio import rebalance
    O, C, live, when, idx, w, cost = world()
    eq, moved, late = evening.split_rebalance(O, C, live, when, idx, w, cost, 100, lambda t, j: None)
    want, turn = rebalance(O, C, live, when, idx, w, cost, 0, 100)
    assert late == 0 and np.allclose(eq, want, rtol=1e-6) and abs(moved - turn.sum()) < 1e-3


def test_portfolio_evening_trades_never_borrow_and_pay_their_price():
    O, C, live, when, idx, w, cost = world()
    at = lambda k, c=.0005: (lambda t, j: (C[t, j] * k, c))
    flat, moved, late = evening.split_rebalance(O, C, live | True, when, idx, w, cost, 100, at(1.0))
    assert late / moved > .95
    dear = evening.split_rebalance(O, C, live | True, when, idx, w, cost, 100, at(1.0, .01))[0]
    assert dear[-1] < flat[-1]
    some = lambda t, j: (C[t, j], .0005) if (t + j) % 3 else None               # a mix of evening and morning
    mix, moved, late = evening.split_rebalance(O, C, live, when, idx, w, cost, 100, some)
    assert 0 < late < moved and np.isfinite(mix).all() and .7 < mix[-1] / flat[-1] < 1.4


def test_a_stock_that_cannot_open_leaves_its_share_to_the_index_fund():
    O, C, live, when, idx, w, cost = world()
    live = np.ones_like(live)
    live[when[0] + 1, idx[0][0]] = False
    one = (when[:1], idx[:1], w[:1])
    only = lambda t, j: (C[t, j], .0005) if j == 2 else None                    # T-bills trade in the evening, the stocks wait
    eq = evening.split_rebalance(O, C, live, *one, cost, 100, only)[0]
    plain = evening.split_rebalance(O, C, live, *one, cost, 100, lambda t, j: None)[0]
    assert np.allclose(eq, plain, rtol=.02)
