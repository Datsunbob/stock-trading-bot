import numpy as np
import pandas as pd
import pytest

from tradebots.lab import audit, round1 as r1, round2 as r2, run
from tradebots.lab.portfolio import prepare, rebalance, slots
from tradebots.lab.stocks import NOT_COMMON, pieces, spikes


@pytest.fixture(scope="module")
def world():
    g = np.random.default_rng(1)
    dates = np.array([int(x.strftime("%Y%m%d")) for x in pd.bdate_range("2016-01-04", "2026-12-24")])
    n, m = len(dates), 90
    c = 50 * np.exp(np.cumsum(g.normal(.0003, .015, (n, m)), 0)); c[:, 2] = 100 * 1.0001 ** np.arange(n)
    o = np.vstack([c[:1], c[:-1]]) * np.exp(g.normal(0, .004, (n, m)))
    v = g.lognormal(13, .4, (n, m))
    c[1500:, 20] = np.nan; o[1500:, 20] = np.nan  # delisted
    c[:800, 21] = np.nan; o[:800, 21] = np.nan    # listed later
    ids = np.array(["SPY", "QQQ", "BIL", "IEF", "GLD"] + [f"S{i}" for i in range(m - 5)])
    from datetime import datetime
    from tradebots.config import NY
    times = {f"S{i}": [datetime(y, q, 10 + i % 15, 17, tzinfo=NY).timestamp() for y in range(2016, 2027) for q in (2, 5, 8, 11)] for i in range(60)}
    return {"dates": dates, "ids": ids, "c": c, "o": o, "v": v, "dollars": c * v, "raw": c}, times


def test_the_list_is_frozen():
    assert len(r1.VARIANTS) == 45 and len({v.id for v in r1.VARIANTS}) == 45


def test_every_variant_runs_and_the_future_changes_nothing(world):
    d, times = world
    a, first = run.load(d, times); cut = 1900
    later = {k: (np.where((np.arange(len(x)) > cut)[:, None], x * np.linspace(.5, 2, x.shape[1]), x) if k in ("c", "o", "dollars", "raw", "v") else x) for k, x in d.items()}
    real = {v.id: run.curve(v, a, first)[0] for v in (*r1.VARIANTS, *r2.VARIANTS)}
    b, _ = run.load(later, times)
    for v in (*r1.VARIANTS, *r2.VARIANTS):
        e = run.curve(v, b, first)[0]
        assert np.isfinite(real[v.id]).all() and np.allclose(e[:cut + 1], real[v.id][:cut + 1]), v.id


def test_holding_one_fund_matches_it_and_wealth_is_kept(world):
    d = prepare(world[0]); n, m = d["pc"].shape; first = 300
    eq, turn = rebalance(d["po"], d["pc"], d["live"], np.array([299]), np.array([[0]]), np.ones((1, 1)), np.zeros(m), 0, first)
    assert eq[-1] == pytest.approx(d["pc"][-1, 0] / d["po"][300, 0]) and turn.sum() == pytest.approx(1)
    flat = np.full((n, m), 10.0)
    eq, _ = rebalance(flat, flat, flat > 0, np.arange(299, n - 1, 20), np.tile([[1, 2, 3]], (len(range(299, n - 1, 20)), 1)), np.full((len(range(299, n - 1, 20)), 3), 1 / 3), np.zeros(m), 0, first)
    assert np.allclose(eq, 1)
    start, picks = r1.flat([[7, 8] if t % 9 == 0 else [] for t in range(n)])
    eq, _ = slots(flat, flat, flat > 0, start, picks, np.full(n, 9), 20, 5, np.zeros(m), 0, first, 0)
    assert np.allclose(eq[first:], 1)
    eq, _ = slots(d["po"], d["pc"], d["live"], np.zeros(n + 1, np.int64), np.array([0]), np.full(n, 9), 20, 5, np.zeros(m), 0, first, 0)
    assert eq[-1] == pytest.approx(d["pc"][-1, 0] / d["po"][300, 0])


def test_slots_buys_next_open_and_sells_on_time():
    n, m = 60, 6; o = np.full((n, m), 10.0); c = o.copy()
    c[20, 5] = 20; o[21:, 5] = c[21:, 5] = 20.0; o[31:, 5] = c[31:, 5] = 40.0  # doubles on day 20, again after the exit
    start, picks = r1.flat([[5] if t == 19 else [] for t in range(n)])
    eq, _ = slots(o, c, o > 0, start, picks, np.full(n, 9), 11, 2, np.zeros(m), 0, 1, 0)
    assert eq[19] == pytest.approx(1) and eq[20] == pytest.approx(1.5) and eq[-1] == pytest.approx(2.5)  # sold at day 31's open
    start, picks = r1.flat([[5] if t == 20 else [] for t in range(n)])
    assert slots(o, c, o > 0, start, picks, np.full(n, 9), 10, 2, np.zeros(m), 0, 1, 0)[0][30] == pytest.approx(1)  # the jump came before the buy


def test_momentum_finds_the_winner_and_random_does_not(world):
    d = {k: x.copy() if hasattr(x, "copy") else x for k, x in world[0].items()}
    d["c"][:, 30:33] *= np.exp(np.arange(len(d["c"])) * .008)[:, None]; d["o"][:, 30:33] *= np.exp(np.arange(len(d["c"])) * .008)[:, None]
    d, first = run.load(d, {})
    v = next(x for x in r1.VARIANTS if x.id == "M252-10-always")
    x = r1.ranked(v, d, first)
    assert all({30, 31, 32} <= set(p.tolist()) for _, _, p, _ in x)
    y = r1.random_like(x, 10, np.random.default_rng(1))
    kept = lambda z: np.mean([len(np.intersect1d(a[2], b[2])) for a, b in zip(z, z[1:])])
    assert all(len(p) == 10 == len(set(p.tolist())) for _, _, p, _ in y) and abs(kept(x) - kept(y)) < 0.6


def test_data_cleaning():
    day = np.array([20240102, 20240103, 20240104, 20240201, 20240202])
    assert pieces(day, np.ones(5), np.ones(5)) == []
    assert spikes(np.array([10, 10, 30, 10, 10.0])).tolist() == [False, True, False] and not spikes(np.array([10, 10, 3, 3, 3.0])).any()
    assert NOT_COMMON.search("Alibaba Group American Depositary Shares") and not NOT_COMMON.search("Apple Inc. Common Stock")


def test_a_stock_that_stopped_trading_cannot_be_bought():
    n, m = 40, 6; o = np.full((n, m), 10.0); live = o > 0; live[21:, 5] = False
    args = np.array([20]), np.array([[5]]), np.ones((1, 1)), np.zeros(m), 0, 1
    c = o.copy(); c[21:, 5] = 5; o[21:, 5] = 5
    assert rebalance(o, c, live, *args)[0][-1] == pytest.approx(1)  # the money went to the S&P 500 fund instead
    start, picks = r1.flat([[5] if t == 20 else [] for t in range(n)])
    assert slots(o, c, live, start, picks, np.full(n, 9), 10, 2, np.zeros(m), 0, 1, 0)[0][-1] == pytest.approx(1)


def test_a_whole_round(world, tmp_path):
    out = run.run(*world, tmp_path, seeds=16, workers=2)
    assert len(out["rows"]) == 45 and sum("sealed" in r for r in out["rows"]) == 1
    run.show(out, "choose"); run.show(out, "sealed", {out["champion"]})
    two = run.run(*world, tmp_path, seeds=8, workers=2, rnd=r2)
    assert two["luck"]["tried"] == 45 + len(r2.VARIANTS) and sum("sealed" in r for r in two["rows"]) <= 1
    run.look_inside("M126-10-always", r1); run.look_inside("V-M126-10-spy", r2)


def test_round_two_keeps_its_promises(world):
    d, first = run.load(*world)
    assert len({v.id for v in r2.VARIANTS}) == len(r2.VARIANTS) == 28
    for v in r2.VARIANTS:
        when, idx, w = run.held(v, d, first)
        assert np.allclose(w.sum(1), 1) and (w >= 0).all() and (np.diff(when) > 0).all(), v.id
        if v.target and v.spare == r1.BIL:
            for t, i, x in zip(when, idx, w):
                r = r2.moves(d, t, i[i >= 0]) @ x[i >= 0]
                assert np.std(r, ddof=1) * 252 ** .5 <= v.target + 1e-9
        if v.calm:
            assert all(len(g) <= 60 for _, g, _, _ in r2.ranked(v, d, first))


def test_crash_state_matches_the_fund_bot(world):
    from tradebots import index_bots as ib
    d = prepare(world[0]); q = d["pc"][:, r1.QQQ] ** 3
    d["pc"][:, r1.QQQ] = q
    want, on = [], ib.in_trend(q, 200)
    for t in range(len(q)):
        want.append(on[t] is False and np.std(np.diff(q[t - 20:t + 1]) / q[t - 20:t], ddof=1) * 252 ** .5 > .25)
    assert r2.crashing(d, 0).tolist() == want and 0 < sum(want) < len(want)


def test_audit_finds_no_skill_in_the_index_itself(world):
    d = prepare(world[0]); eq = d["pc"][:, 0] / d["pc"][0, 0]
    x = audit.explain(d, np.array([299]), np.array([[0, 7]]), np.array([[.5, .5]]), eq, 400, 1500)
    assert abs(x["alpha"]) < 1e-6 and x["beta"] == pytest.approx(1) and x["stocks"] == 1
