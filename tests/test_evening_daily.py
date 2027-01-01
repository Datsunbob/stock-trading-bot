"""Daily bots that trade after the close, on hand-made prices."""
import numpy as np
import pytest

from tradebots.engine import LEVERAGED_BOOK, LONG_BOOK, Terms, simulate
from tradebots.lab.evening_daily import after
from tradebots.strategies import STRATEGIES, Bars


@pytest.fixture(scope="module")
def bars():
    g = np.random.default_rng(3)
    c = 100 * np.exp(np.cumsum(g.normal(.0004, .02, 900)))
    o = np.append(100, c[:-1]) * np.exp(g.normal(0, .008, 900))
    return Bars(o, np.maximum(o, c) * 1.01, np.minimum(o, c) * .99, c, g.uniform(1e6, 2e6, 900))


def test_without_evening_fills_nothing_changes(bars):
    tm, no = Terms(), np.zeros(900, bool)
    for s in STRATEGIES:
        for book in (LONG_BOOK, LEVERAGED_BOOK):
            eq, trades, nights = after(s, book, bars, tm, 250, bars.o, no, np.full(900, tm.cost))
            assert nights == 0 and (np.allclose(eq, simulate(s, book, bars, tm, 250)[0])), s.name


def test_evening_at_the_next_open_price_costs_about_the_same(bars):
    """Filled at what turns out to be the next open, only the extra night's interest and the order of exits can differ."""
    tm, yes = Terms(), np.ones(900, bool)
    for s in [s for s in STRATEGIES if s.style != "day"]:
        a, b = after(s, LONG_BOOK, bars, tm, 250, bars.o, yes, np.full(900, tm.cost)), simulate(s, LONG_BOOK, bars, tm, 250)[0]
        assert a[1] == 0 or a[2] > 0
        assert np.allclose(a[0], b, rtol=1e-3), s.name


def test_buying_cheaper_in_the_evening_pays_and_a_dear_gap_hurts(bars):
    tm, yes = Terms(), np.ones(900, bool)
    s = next(s for s in STRATEGIES if s.style != "day")
    base = after(s, LONG_BOOK, bars, tm, 250, bars.o, yes, np.full(900, tm.cost))[0][-1]
    assert after(s, LONG_BOOK, bars, tm, 250, bars.o, yes, np.full(900, .01))[0][-1] < base


def test_day_bots_sell_at_the_evening_price(bars):
    tm, yes = Terms(), np.ones(900, bool)
    s = next(s for s in STRATEGIES if s.style == "day")
    dear = np.append(bars.o[0], bars.c[:-1] * 1.01)
    assert after(s, LONG_BOOK, bars, tm, 250, dear, yes, np.full(900, tm.cost))[0][-1] > simulate(s, LONG_BOOK, bars, tm, 250)[0][-1]


def test_a_day_bot_that_counted_on_the_evening_can_be_stuck_until_the_open(bars):
    tm, ok = Terms(), np.ones(900, bool)
    s, cost = next(s for s in STRATEGIES if s.style == "day"), np.full(900, tm.cost)
    low = np.append(bars.o[0], bars.c[:-1])
    full = after(s, LONG_BOOK, bars, tm, 250, low, ok, cost)[0]
    assert np.allclose(full, simulate(s, LONG_BOOK, bars, tm, 250)[0])          # the evening at the closing price changes nothing
    ok[500] = False                                                            # the evening after session 499 has no buyer
    hit = after(s, LONG_BOOK, bars, tm, 250, low, ok, cost)[0]
    assert np.allclose(hit[:499], full[:499])
    day = [after(x, LONG_BOOK, bars, tm, 250, low, ok, cost)[0][499] - after(x, LONG_BOOK, bars, tm, 250, low, np.ones(900, bool), cost)[0][499] for x in STRATEGIES if x.style == "day"]
    assert any(abs(x) > 1e-6 for x in day)


def test_thin_evenings_are_never_counted_on(bars):
    tm, ok = Terms(), np.arange(900) % 10 != 0
    s = next(s for s in STRATEGIES if s.style == "day")
    a = after(s, LONG_BOOK, bars, tm, 250, bars.c * 2, ok, np.full(900, tm.cost))
    assert a[2] == 0 and np.allclose(a[0], simulate(s, LONG_BOOK, bars, tm, 250)[0])


def test_dollars_fall_in_the_right_group():
    from tradebots.lab.evening_daily import bucket
    assert [bucket(x) for x in (2e4, 4.9e4, 5e4, 3e5, 9e6)] == [0, 0, 1, 2, 3]
