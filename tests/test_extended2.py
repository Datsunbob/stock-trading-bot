"""The minute-by-minute test: when orders fill, and that nothing acts on a price before it is known."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from tradebots import fast
from tradebots.config import NY
from tradebots.lab import extended as ex, extended2 as e2

from test_extended import TABLE, world  # noqa: F401

D = datetime(2026, 6, 2, 9, 30, tzinfo=NY).timestamp()
DAY = int(fast.session_seconds(np.array([D]))[0][0])


def minutes(first, last, price=100.0, volume=1000.0):
    t = D + 60.0 * np.arange(first, last)
    x = np.full(len(t), price)
    return {"t": t, "o": x.copy(), "h": x.copy(), "l": x.copy(), "c": x.copy(), "v": np.full(len(t), volume)}


def play(raw, at, enter, leave=False, hold=True, stop=2.0, target=0.0, close=100.0, longer=True, atr=1.0, cost=0.0):
    """One long signal at minute `at`; equity at the end, trades, and the simulator's inputs."""
    m = e2.prepare(raw, longer)
    n = len(at)
    b = lambda x: np.broadcast_to(np.asarray(x, bool), n).copy()
    return e2.simulate(m["t"], m["day"], m["o"], m["h"], m["l"], m["c"], m["regular"], m["known"], np.full(len(m["t"]), cost), m["money"], m["final_call"], D + 60.0 * np.array(at, float), np.full(n, close), np.full(n, atr), b(False), b(False),
                       b(enter), b(leave), b(False), b(False), stop, target, 0, 1.0, 0.0, 0.0, .25, .3, hold, 0.0, DAY, np.zeros(len(m["t"]), bool))[:2]


def test_when_a_minute_is_known():
    sec = np.array([-91, -90, -89, 0, 389, 450, 451]) * 60.0
    assert (e2.known_at(sec, sec, 23400.0) - sec).tolist() == [900, 900, 0, 0, 0, 0, 900]
    assert e2.known_at(0.0, 16300.0, 12600.0) == 900 and e2.known_at(0.0, 16200.0, 12600.0) == 0  # half day: live to 14:00


def test_regular_entry_and_stop():
    raw = minutes(0, 60)
    raw["l"][20:], raw["c"][20:], raw["o"][21:] = 97.0, 97.0, 97.0
    out, eq = play(raw, [10], True)
    assert eq[-1] == pytest.approx(.98) and out[1, 0] == 1       # at its level of 98, in the minute it is touched
    raw["o"][20] = 96.0
    assert play(raw, [10], True)[1][-1] == pytest.approx(.96)    # opened below it


def test_late_stop_sells_when_known():
    raw = minutes(-330, 0)                                       # 4:00 to 9:30
    raw["l"][30:], raw["c"][30:], raw["o"][31:] = 97.0, 97.0, 97.0
    raw["o"][46:] = 95.0                                         # 15 minutes after the minute that touched it
    out, eq = play(raw, [-320], True)
    assert out[1, 0] == 1 and eq[-1] == pytest.approx(.95)
    raw["l"][30] = 97.0; raw["l"][31:] = 99.0; raw["o"][31:] = raw["c"][31:] = 101.0
    assert play(raw, [-320], True)[1][-1] == pytest.approx(1.01)  # recovered before it could be sold


def test_money_must_trade_first():
    thin = minutes(-330, 0, volume=10.0)
    assert play(thin, [-320], True)[0].sum() == 0
    raw = minutes(-330, 0)
    raw["o"][11:] = raw["c"][11:] = raw["h"][11:] = raw["l"][11:] = 101.0
    out, eq = play(raw, [-320], True, close=100.0)               # $100,000 a minute: fills at the second minute, 1% dearer than the limit
    assert eq[-1] == 1.0
    out, eq = play(raw, [-320], True, close=101.0)
    assert eq[-1] == pytest.approx(1.0) and out.sum() == 0       # bought at 101, still held


def test_day_bots_leave_before_the_end():
    raw = minutes(-330, 630)
    raw["o"][630 + 330 - 14] = 103.0                             # 19:46, one minute after the order
    out, eq = play(raw, [560], True, hold=False)
    assert out[1, 0] == 1 and eq[-1] == pytest.approx(1.03)
    reg = minutes(0, 390)
    reg["o"][389] = 102.0
    assert play(reg, [10], True, hold=False, longer=False)[1][-1] == pytest.approx(1.02)


def test_signal_times():
    raw = {k: np.append(x, x) for k, x in minutes(-330, 630).items()}
    raw["t"][960:] += 86400
    m = e2.prepare(raw, True)
    b = fast.resample(raw, 7200)
    at, over, last = e2.signals_at(b, 7200, m, True)
    got = ((at - D) / 60)[:9].tolist()
    ends = np.minimum((b["t"] - D) / 60 + 120, 630)[:9]
    want = [e + (0 if -90 < e <= 450 else 15) for e in ends]
    want = [w if w < 630 else 1440 - 330 for w in want]
    assert got[:8] == want[:8] and over[:8].tolist() == [e >= 630 for e in [w if w < 1000 else 630 for w in want[:8]]]


def test_missing_quotes_are_dear():
    g = pd.DataFrame({"minute": [1, 1, 1, 541, 541], "half_bp": [4, np.nan, np.nan, 40, 40]})
    at, cost = e2.table(g)
    assert ((cost - ex.IMPACT) * 1e4).round(6).tolist() == [28, 40]


def test_symbol(world):  # noqa: F811
    rows = pd.DataFrame(e2.test_symbol(("NVDA", world, TABLE, False)), columns=e2.COLUMNS)
    old = pd.DataFrame(ex.test_symbol(("NVDA", world, TABLE)), columns=ex.COLUMNS)
    assert len(rows) == 1000 and rows.pnl.between(-1000, 3000).all()
    k = ["ticker", "minutes", "book", "strategy"]
    x = rows[rows.hours == "regular"].merge(old[old.hours == "regular"], on=k)
    print(x[["pnl_x", "pnl_y"]].describe(), np.corrcoef(x.pnl_x, x.pnl_y))
    assert np.corrcoef(x.pnl_x, x.pnl_y)[0, 1] > .8              # regular hours: the same bots as the candle version


def test_no_hindsight(world, tmp_path):  # noqa: F811
    """Prices after a day change nothing before it."""
    for s in ("SPY", "NVDA"):
        with np.load(world / f"{s}.npz") as z:
            raw = {k: z[k].copy() for k in z.files}
        half = len(raw["t"]) * 3 // 4
        for k in "ohlc":
            raw[k][half:] *= np.exp(np.random.default_rng(2).normal(0, .01, len(raw["t"]) - half))
        raw["h"], raw["l"] = np.maximum(raw["h"], np.maximum(raw["o"], raw["c"])), np.minimum(raw["l"], np.minimum(raw["o"], raw["c"]))
        np.savez(tmp_path / f"{s}.npz", **raw)
    a, b = (pd.DataFrame(e2.test_symbol(("NVDA", f, TABLE, False)), columns=e2.COLUMNS) for f in (world, tmp_path))
    assert np.allclose(a.prior_ret, b.prior_ret) and not np.allclose(a.recent_ret, b.recent_ret)


def test_mandatory_exit_does_not_wait_for_a_late_stop():
    raw = minutes(-330, 630)
    k = 610 + 330                                                # 19:40 touches the stop, known at 19:56
    raw["l"][k] = 97.0
    raw["o"][630 + 330 - 14] = 103.0                             # the exit of 19:45 fills at 19:46
    assert play(raw, [560], True, hold=False)[1][-1] == pytest.approx(1.03)


def test_live_touch_beats_an_older_late_one():
    raw = minutes(-330, 0)
    raw["l"][239:241] = 97.0                                     # 7:59, known at 8:15, and 8:00, known at 8:01
    raw["o"][242] = 96.0
    assert play(raw, [-320], True)[1][-1] == pytest.approx(.96)


def reverse(at, rise):
    """Long at the first signal, a reversal at the second. The price rises by 1 at minute `rise`. Trades, then equity."""
    raw = minutes(-330, 0)
    for k in "ohlc":
        raw[k][rise + 330:] = 101.0
    m, f, yes = e2.prepare(raw, True), np.zeros(2, bool), np.array([True, False])
    return e2.simulate(m["t"], m["day"], m["o"], m["h"], m["l"], m["c"], m["regular"], m["known"], np.zeros(len(m["t"])), m["money"], m["final_call"], D + 60.0 * np.array([-320., at]), np.full(2, 100.), np.full(2, 1.), f, f,
                       yes, ~yes, ~yes, f, 9.0, 0.0, 0, 1.0, 1.0, 0.0, .25, .3, True, 0.0, DAY, np.zeros(len(m["t"]), bool))[:2]


def test_reversal_waits_until_the_exit_is_known():
    assert reverse(-200., -150)[1][-1] == pytest.approx(1.0)     # 6:10: the exit is known 15 minutes later, too late for the short
    assert reverse(-60., -50)[1][-1] == pytest.approx(.99)       # 8:30: known a minute later, so the short follows


def test_exit_survives_a_silent_evening():
    raw = {k: np.append(x, y) for (k, x), y in zip(minutes(-330, 610).items(), minutes(-330, 0).values())}
    raw["t"][940:] += 86400
    raw["o"][941:] = 102.0
    out, eq = play(raw, [560], True, hold=False)
    assert out[1, 0] == 1 and eq[-1] == pytest.approx(1.02, abs=1e-3)


def test_opening_beyond_the_target_wins():
    raw = minutes(0, 60)
    raw["o"][20], raw["h"][20], raw["l"][20] = 105.0, 106.0, 97.0
    assert play(raw, [10], True, target=4.0)[1][-1] == pytest.approx(1.04)


def test_no_exit_before_the_entry_is_known():
    raw = minutes(-330, 0)
    raw["l"][241:] = 97.0                                        # bought 7:57, known 8:13. Live prices touch the stop from 8:01
    raw["o"][250:] = 95.0
    raw["o"][255:] = 94.0                                        # 8:15
    eq = play(raw, [-94], True)[1][-1]
    assert eq == pytest.approx(.95) and play(raw, [-320], True)[1][-1] == pytest.approx(1.0, abs=.001)


def test_limit_order_rests():
    raw = minutes(-330, 0)
    raw["o"][11:13] = 101.0                                      # too dear for two minutes, then back at 100
    raw["o"][14:] = raw["c"][14:] = raw["h"][14:] = 102.0
    assert play(raw, [-320], True)[1][-1] == pytest.approx(1.02)
