import numpy as np
import pytest

from tradebots.engine import (LEVERAGED_BOOK, LONG_BOOK, Terms, liquidation_price, replay, replay_day, run_day, run_swing, simulate, window_stats)
from tradebots.research import shuffled
from tradebots.strategies import STRATEGIES, Bars


def random_bars(n=700, seed=1):
    g = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(g.normal(0.0004, 0.02, n)))
    o = np.concatenate([[100], c[:-1]]) * np.exp(g.normal(0, 0.006, n))
    h, l = np.maximum(o, c) * (1 + g.exponential(0.006, n)), np.minimum(o, c) * (1 - g.exponential(0.006, n))
    return o, h, l, c, g.lognormal(15, 0.4, n)


@pytest.mark.parametrize("s", STRATEGIES, ids=lambda s: s.id)
def test_no_lookahead(s):
    """Rewriting the future must not change any earlier decision, and only the open of t may matter for t."""
    base, k = random_bars(), 500
    changed = [x.copy() for x in base]
    for x in changed:
        x[k:] *= 1.7
    changed[0][k] = base[0][k]
    changed[1][k], changed[2][k] = max(changed[1][k], base[0][k]), min(changed[2][k], base[0][k])
    a, b = s.rule(Bars(*base)), s.rule(Bars(*changed))
    upto = k + 1 if s.style == "day" else k
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x[:upto], y[:upto])


@pytest.mark.parametrize("s", STRATEGIES, ids=lambda s: s.id)
def test_every_strategy_trades_and_books_behave(s):
    bars = Bars(*random_bars())
    for book in (LONG_BOOK, LEVERAGED_BOOK):
        eq, pos, done, still = simulate(s, book, bars, Terms(), 210)
        assert np.isfinite(eq).all() and (eq >= 0).all() and (eq[:209] == 1).all()
        if book == LONG_BOOK:
            assert pos.min() >= 0
        # finished trades compound to the final equity when nothing is left open
        if still[-1, 0] == 0:
            t = done[done[:, :, 0] > 0]
            assert np.prod(t[:, 1] / t[:, 0]) == pytest.approx(eq[-1], rel=1e-6)

def swing(o, h, l, c, el, xl, es=None, xs=None, stop=100.0, target=0.0, ll=1.0, ls=0.0, cost=0.0, atr=1.0, margin=0.0, borrow=0.0, hold=0):
    n, no = len(c), np.zeros(len(c), bool)
    f = lambda x: np.array(x, float)
    b = lambda x: no if x is None else np.array(x, bool)
    return run_swing(f(o), f(h), f(l), f(c), np.full(n, atr), b(el), b(xl), b(es), b(xs), stop, target, hold, ll, ls, cost, 0.0, .25, .30, margin, borrow)


def test_swing_enters_next_open_and_exits_next_open():
    eq, pos, done, still = swing([10, 10, 11, 12], [10, 11, 12, 12], [10, 10, 11, 12], [10, 11, 12, 12], [1, 0, 0, 0], [0, 0, 1, 0])
    np.testing.assert_allclose(eq, [1, 1.1, 1.2, 1.2])
    assert done[3, 0].tolist() == pytest.approx([1, 1.2, 1, 0]) and still[2].tolist() == [1, 1]


def test_costs_are_charged_both_ways():
    eq, *_ = swing([10] * 3, [10] * 3, [10] * 3, [10] * 3, [1, 0, 0], [0, 1, 0], cost=0.001)
    assert eq[-1] == pytest.approx((1 - 0.001) / (1 + 0.001))


def test_stop_and_gap_through_stop():
    eq, *_ = swing([10, 10, 9], [10, 10, 9], [10, 8.5, 9], [10, 9, 9], [1, 0, 0], [0, 0, 0], stop=1.0)
    assert eq[-1] == pytest.approx(0.9)
    eq, *_ = swing([10, 10, 7], [10, 10, 7], [10, 9.5, 7], [10, 10, 7], [1, 0, 0], [0, 0, 0], stop=1.0)
    assert eq[-1] == pytest.approx(0.7)


def test_stop_beats_target_inside_one_bar():
    eq, *_ = swing([10, 10], [10, 12], [10, 8], [10, 10], [1, 0], [0, 0], stop=1.0, target=1.0)
    assert eq[-1] == pytest.approx(0.9)


def test_gap_through_target_fills_at_the_open():
    eq, *_ = swing([10, 10, 12], [10, 10.5, 13], [10, 10, 7], [10, 10, 8], [1, 0, 0], [0, 0, 0], stop=1.0, target=1.0)
    assert eq[-1] == pytest.approx(1.2)


def test_short_with_leverage_and_financing():
    eq, *_ = swing([10, 10, 9], [10, 10, 9], [10, 10, 9], [10, 10, 9], [0] * 3, [0] * 3, [1, 1, 0], [0] * 3, ll=2, ls=2, borrow=0.252)
    assert eq[-1] == pytest.approx(1.2 - 2 * 0.001)
    eq, *_ = swing([10, 10, 11], [10, 10, 11], [10, 10, 11], [10, 10, 11], [1, 1, 0], [0] * 3, ll=2, margin=0.252)
    assert eq[-1] == pytest.approx(1.2 - 0.001)


def test_liquidation_leaves_exactly_the_maintenance_margin():
    for side, lev in ((1, 3), (1, 2), (-1, 2)):
        qty, cash = lev / 100, 0.98  # 2% already spent on fees and interest
        p = liquidation_price(100.0, side, qty, cash, .25, .30)
        assert (cash + side * qty * (p - 100)) / (qty * p) == pytest.approx(.25 if side > 0 else .30)
    _, _, done, _ = swing([10, 10], [10, 10], [10, 5], [10, 6], [1, 0], [0, 0], ll=2)
    assert done[1, 0, 3] == 1
    # a gap past both the stop and the liquidation level is a liquidation
    _, _, done, _ = swing([10, 10, 6], [10, 10, 6], [10, 10, 6], [10, 10, 6], [1, 0, 0], [0] * 3, ll=2, stop=1.0)
    assert done[2, 0, 3] == 1


def test_loss_then_new_trade_same_day_are_two_trades():
    # stopped short at the open, then a fresh long the same day that hits its target
    _, _, done, _ = swing([10, 10, 12], [10, 10, 14], [10, 10, 12], [10, 10, 13], [0, 1, 0], [0] * 3, [1, 0, 0], [0] * 3, stop=1.0, target=1.0, ls=1.0)
    assert (done[2, :, 1] / done[2, :, 0]).tolist() == pytest.approx([0.8, 13 / 12])


def day(o, h, l, c, wl, ws, tl=0.0, ts=0.0, stop=100.0, ll=1.0, ls=0.0, cost=0.0, slip=0.0):
    f = lambda x: np.array([10.0, x])
    return run_day(f(o), f(h), f(l), f(c), np.ones(2), np.array([0, wl], bool), np.array([0, ws], bool), np.array([0.0, tl]), np.array([0.0, ts]),
                   stop, 0.0, ll, ls, cost, slip, .25, .30)[0][-1]


def test_day_trades():
    assert day(10, 11, 9.5, 11, 1, 0) == pytest.approx(1.1)
    assert day(10, 11, 9.5, 11, 1, 0, ll=3) == pytest.approx(1.3)
    assert day(10, 11, 9.5, 11, 1, 0, tl=10.5) == pytest.approx(11 / 10.5)
    assert day(10, 11, 9.5, 11, 1, 0, tl=10.5, slip=0.01) == pytest.approx(11 / 10.605)
    assert day(10, 10.4, 9.5, 10, 1, 0, tl=10.5) == 1
    assert day(10.8, 11, 10.8, 11, 1, 0, tl=10.5) == pytest.approx(11 / 10.8)   # opened beyond the trigger
    assert day(10, 11, 8, 11, 1, 0, stop=1) == pytest.approx(0.9)
    # the open is already through the long trigger, so the short order is never first
    assert day(10.5, 11, 9.9, 11, 1, 1, tl=10, ts=9.9, ls=1) == pytest.approx(11 / 10.5)
    # both sides triggered: the losing one counts
    assert day(10, 11, 9, 11, 1, 1, tl=10.5, ts=9.5, ls=1) == pytest.approx(1 - 1.5 / 9.5)


def test_window_stats():
    eq, still = np.array([1, 1.1, 0.99, 1.2]), np.zeros((4, 2))
    done = np.zeros((4, 2, 4))
    done[1, 0], done[2, 0], done[3, 0] = (1, 1.1, 1, 0), (1.1, .99, 2, 0), (.99, 1.2, 3, 0)
    s = window_stats(eq, done, still, 1, 4)
    r = np.array([.1, -.1, 1.2 / .99 - 1])
    assert s[0] == pytest.approx(0.2) and s[2] == pytest.approx(0.1) and s[5] == 3 and s[6] == pytest.approx(2 / 3)
    assert s[1] == pytest.approx(r.mean() / r.std() * 252 ** .5) and s[9] == pytest.approx(1.1 * .9 - 1)


def test_best_trade_counts_only_inside_the_window():
    eq, done, still = np.array([1, 1.2, 1.26]), np.zeros((3, 2, 4)), np.zeros((3, 2))
    done[2, 0] = (1, 1.26, 1, 0)
    s = window_stats(eq, done, still, 2, 3)
    assert s[0] == pytest.approx(0.05) and s[9] == pytest.approx(0)
    # up 50% before the window and down 20% inside it is a losing trade for this window
    eq, done[2, 0] = np.array([1, 1.5, 1.2]), (1, 1.2, 1, 0)
    s = window_stats(eq, done, still, 2, 3)
    assert s[6] == 0 and s[7] == 0


def test_profit_factor_uses_money_and_best_loss_is_removed():
    eq, done, still = np.array([1, 2, 1.0]), np.zeros((3, 2, 4)), np.zeros((3, 2))
    done[1, 0], done[2, 0] = (1, 2, 1, 0), (2, 1, 2, 0)
    assert window_stats(eq, done, still, 1, 3)[7] == pytest.approx(1)
    eq, done[1, 0], done[2, 0] = np.array([1, .9, .72]), (1, .9, 1, 0), (.9, .72, 2, 0)
    assert window_stats(eq, done, still, 1, 3)[9] == pytest.approx(-0.2)


def test_shuffle_keeps_total_return_and_bar_shape():
    b = dict(zip("ohlcv", random_bars())) | {"date": np.arange(700)}
    z = shuffled(b, (210, 400), np.random.default_rng(0))
    assert z["c"][-1] == pytest.approx(b["c"][-1]) and z["c"][399] == pytest.approx(b["c"][399])
    assert (z["h"] >= np.maximum(z["o"], z["c"]) - 1e-9).all()


def fair_market(days=1500, steps=390, seed=5):
    """A market with no drift and no pattern, built from one-minute steps so highs and lows are honest."""
    g = np.random.default_rng(seed)
    path = np.cumsum(g.normal(-0.5 * 0.015 ** 2 / steps, 0.015 / steps ** .5, (days, steps)), axis=1)  # -s^2/2 keeps the price fair
    gap = g.normal(-0.5 * 0.006 ** 2, 0.006, days)
    start = np.cumsum(gap) + np.concatenate([[0], np.cumsum(path[:, -1])[:-1]])
    p = 100 * np.exp(np.column_stack([np.zeros(days), path]) + start[:, None])
    return p[:, 0], p.max(1), p.min(1), p[:, -1], g.lognormal(15, .4, days)


def test_nothing_makes_money_in_a_fair_market_without_costs():
    """The strongest check on fills: with free trading, no rule may earn anything beyond noise."""
    # Prices here jump in one-minute steps, so an order at a level really fills 0.58 of a step beyond it.
    # 200 rules on 12 markets: a t-score over 6 happens by chance about once in 100 runs of this test.
    free = Terms(cost=0.0, slip=0.5826 * 0.015 / 390 ** .5)
    log = {LONG_BOOK: [], LEVERAGED_BOOK: []}
    for seed in range(12):
        bars = Bars(*fair_market(seed=seed))
        for book, rows in log.items():
            rows.append([_mean_daily(simulate(s, book, bars, free, 210, (0.0, 0.0))[0]) for s in STRATEGIES])
    for book, rows in log.items():
        a = np.array(rows)
        t = a.mean(0) / (a.std(0, ddof=1) / len(a) ** .5 + 1e-12)
        assert a.mean() * 252 < 0.02, f"{book}: average rule earns {a.mean() * 252:.1%} a year from nothing"
        assert (t > 6).sum() == 0, [(STRATEGIES[i].id, round(t[i], 1), round(a[:, i].mean() * 252, 3)) for i in np.where(t > 6)[0]]


def _mean_daily(eq):
    return float(np.mean(eq[210:] / np.maximum(eq[209:-1], 1e-9) - 1))


def test_five_minute_replay_agrees_with_daily_bars():
    """Same market seen both ways. Fills differ a little by design, so compare results across all day rules."""
    g = np.random.default_rng(9)
    days, k = 900, 78
    step = np.cumsum(g.normal(0, .015 / k ** .5, (days, k)), axis=1)
    gap = g.normal(0, .006, days)
    p = 100 * np.exp(np.column_stack([np.zeros(days), step]) + (np.cumsum(gap) + np.concatenate([[0], np.cumsum(step[:, -1])[:-1]]))[:, None])
    fo, fc = p[:, :-1], p[:, 1:]
    dates = np.arange(days)
    five = {"date": np.repeat(dates, k), "minute": np.tile(570 + 5 * np.arange(k), days), "o": fo.ravel(), "c": fc.ravel(), "h": np.maximum(fo, fc).ravel(), "l": np.minimum(fo, fc).ravel(), "w": fo.ravel()}
    bars = Bars(p[:, 0], p.max(1), p.min(1), p[:, -1], np.ones(days))
    for book in (LONG_BOOK, LEVERAGED_BOOK):
        for s in (s for s in STRATEGIES if s.style == "day"):
            a = simulate(s, book, bars, Terms(), 210)
            b = replay(s, book, bars, Terms(), 210, dates, five)
            if s.family == "Intraday breakout":
                assert np.mean(np.log(np.maximum(b[0][-1], 1e-6))) >= np.log(max(a[0][-1], 1e-6)) - 0.4, s.name  # daily bars assume the worse order
            else:
                assert b[0][-1] == pytest.approx(a[0][-1], rel=0.03), s.name


def test_relisted_ticker_keeps_only_the_new_company():
    from tradebots.data import one_company
    b = {"date": np.array([20240102, 20240103, 20240124, 20240125.0])} | {k: np.array([.1, .1, 3.5, 3.6]) for k in "ohlc"}
    assert one_company(b)["c"].tolist() == [3.5, 3.6]
    b["date"] = np.array([20240102, 20240103, 20240104, 20240105.0])
    assert one_company(b)["c"].tolist() == [3.5, 3.6]


def five(bars, close, tl=0.0, ts=0.0, ll=1.0, ls=0.0, stop=100.0):
    o, h, l, c = (np.array(x, float) for x in zip(*bars))
    z = len(bars)
    r = replay_day(np.array([0, 0]), np.array([0, z]), o, h, l, c, o, np.array([10.0, close]), np.ones(2), np.array([0, 1], bool), np.array([0, ls > 0], bool),
                   np.array([0.0, tl]), np.array([0.0, ts]), stop, ll, ls, 0.0, 0.0, .25, .30)
    return r[0][-1], r[2][1, 0, 3]


def test_five_minute_fills():
    assert five([(102, 104, 98, 103)], 103, tl=101, ts=99, ls=1)[0] == pytest.approx(103 / 102)             # already through at the open
    assert five([(100, 101.1, 98.9, 100.5)], 96, tl=101, ts=99, ll=3, ls=2)[0] == pytest.approx(1 + 3 * (96 / 101 - 1))  # worse side
    assert five([(100, 100, 100, 100), (102, 103, 98, 103)], 103, tl=101, stop=2)[0] == pytest.approx(100 / 102)  # stop after an entry at the bar's open
    x, liq = five([(100, 100, 100, 100), (85, 85, 85, 85)], 85, ll=3, stop=5)
    assert x == pytest.approx(0.55) and liq == 1


def test_index_mark():
    from tradebots.research import beats_index, index_return
    spy = {"date": np.array([1, 2, 3, 4, 5.0]), "c": np.array([100, 110, 99, 120, 130.0])}
    ret, drop = index_return(spy, 1, 4)
    assert ret == pytest.approx(0.2) and drop == pytest.approx(0.1)
    import pandas as pd
    df = pd.DataFrame({"prior_days": [300] * 3, "prior_ret": [1, 1, .1], "recent_ret": [.3, .1, .3], "prior_trades": [9] * 3, "recent_trades": [9] * 3, "spy_prior": [.5] * 3, "spy_recent": [.2] * 3})
    assert beats_index(df).tolist() == [True, False, False]
