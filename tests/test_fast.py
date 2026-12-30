from datetime import datetime

import numpy as np
import pytest

from tradebots import fast
from tradebots.config import NY
from tradebots.engine import LEVERAGED_BOOK, LONG_BOOK
from tradebots.strategies import Bars
from tradebots.trader import Store

START = datetime(2026, 12, 28, 9, 30, tzinfo=NY).timestamp()


def test_five_second_bars_and_quiet_time():
    b = fast.five_second_bars(START + np.array([-5, 0.2, 1, 12, 24000]), np.array([9, 10, 11, 12, 13.0]), np.ones(5), 23400)
    assert b["o"].tolist() == [10, 12]
    f = fast.fill_quiet(b, 5)
    assert len(f["t"]) == 4680 and f["o"][:4].tolist() == [10, 11, 12, 12] and f["h"][:3].tolist() == [11, 11, 12] and f["v"][:4].tolist() == [2, 0, 1, 0]
    assert np.allclose(np.diff(f["t"]), 5)


def test_nothing_fills_without_a_trade():
    o, v = np.array([10, 10, 11, 12, 13.0]), np.array([1, 1, 0, 0, 1.0])
    on, off = np.ones(5, bool), np.zeros(5, bool)
    r = fast.run_intraday(np.zeros(5, int), o, o, o, o, v, np.ones(5), off, off, off, off, 1.0, 0.0, 0, 1.0, 0.0, 0.0, 0.0, .25, .3, 1)
    assert r[0, 3] == 0


def test_resample_is_anchored_at_the_open():
    t = START + 60 * np.arange(390)
    b = {"t": t} | {k: np.arange(390.0) for k in "ohlc"} | {"v": np.ones(390)}
    g = fast.resample(b, 14400)
    assert (g["t"] - START).tolist() == [0, 14400] and g["c"].tolist() == [239, 389]
    assert len(fast.resample(b, 2700)["t"]) == 9


def bars(prices, days=1):
    p = np.array(prices, float)
    return Bars(p, p, p, p, np.ones(len(p)))


def test_never_holds_overnight_and_fills_next_open():
    o = np.array([10, 10, 11, 12, 20, 20.0])
    day = np.array([0, 0, 0, 0, 1, 1])
    on, off = np.ones(6, bool), np.zeros(6, bool)
    r = fast.run_intraday(day, o, o, o, o, np.ones(6), np.ones(6), on, off, off, off, 100.0, 0.0, 0, 1.0, 0.0, 0.0, 0.0, .25, .3, 1, False, 0)
    assert r[0, 0] == pytest.approx(0.2) and r[0, 3] == 1 and r[1, 0] == pytest.approx(0)


def test_holding_overnight_pays_financing():
    o = np.array([10, 10, 10, 10, 10, 10.0])
    day = np.array([0, 0, 0, 3, 3, 3])
    on, off = np.ones(6, bool), np.zeros(6, bool)
    r = fast.run_intraday(day, o, o, o, o, np.ones(6), np.ones(6), on, off, off, off, 4.0, 0.0, 0, 2.0, 0.0, 0.0, 0.0, .25, .3, 3, True, 0)
    assert r[0, 0] == pytest.approx(0) and r[1, 0] == pytest.approx(-fast.MARGIN_RATE * 3 / 365)


def test_no_edge_in_a_fair_market():
    g = np.random.default_rng(4)
    n = 60000
    c = 100 * np.exp(np.cumsum(g.normal(-0.5 * 4e-4 ** 2, 4e-4, n)))
    o = np.r_[100, c[:-1]]
    b = Bars(o, np.maximum(o, c), np.minimum(o, c), c, np.ones(n))
    day = np.arange(n) // 390
    atr, got = b.atr(), []
    for s in fast.RULES:
        with np.errstate(all="ignore"):
            sig = s.rule(b)
        r = fast.run_intraday(day, b.o, b.h, b.l, b.c, b.v, atr, *sig, s.stop_atr, s.target_atr, s.max_hold, 1.0, 1.0, 0.0, 2e-4, .25, .3, 10**9)
        got.append(r[0, 0])
    assert abs(np.mean(got)) < 0.03


def test_live_stream_matches_backtest(tmp_path, monkeypatch):
    """Feed one session of trades, a trade every second, through the live path and the backtest."""
    g = np.random.default_rng(11)
    monkeypatch.setattr(fast, "SYMBOLS", ["SPY"])
    monkeypatch.setattr(fast, "SIZES", [15])
    n = 15 * 300
    old = 100 * np.exp(np.cumsum(g.normal(0, 2e-4, n)))
    new = old[-1] * np.exp(np.cumsum(g.normal(0, 2e-4, 15 * 200)))
    t0 = START - 86400 * 3
    hist = fast.resample({"t": t0 + np.arange(n) * 1.0, **{k: old for k in "ohlc"}, "v": np.ones(n)}, 15)
    desk = fast.FastDesk(Store(tmp_path / "x.db"), tmp_path)
    import pandas as pd
    zero = dict.fromkeys(("prior_ret", "recent_ret", "prior_sharpe", "recent_sharpe", "recent_mdd", "prior_mdd", "prior_trades", "recent_trades", "days"), 0)
    rules = fast.RULES
    desk.hire(pd.DataFrame([{"ticker": "SPY", "size": 15, "book": b, "strategy": s.id} | zero for s in rules for b in (LONG_BOOK, LEVERAGED_BOOK)]))
    desk.bars["SPY", 15] = {k: x.copy() for k, x in hist.items()}
    for i, p in enumerate(new):
        desk.on_trade("SPY", START + i + 0.1, p, 1.0)
        desk.second(START + i + 0.6)
    day2 = fast.resample({"t": START + np.arange(len(new)) + 0.1, **{k: new for k in "ohlc"}, "v": np.ones(len(new))}, 15)
    b = Bars(*(np.r_[hist[k], day2[k]] for k in "ohlcv"))
    day = np.r_[np.zeros(len(hist["t"]), int), np.ones(len(day2["t"]), int)]
    traded = 0
    for bot in desk.bots:
        with np.errstate(all="ignore"):
            sig = [x.copy() for x in bot.rule.rule(b)]
        for x in (sig[0], sig[2]):
            x[:len(hist["t"])] = False
        r = fast.run_intraday(day, b.o, b.h, b.l, b.c, b.v, b.atr(), *sig, bot.rule.stop_atr, bot.rule.target_atr, bot.rule.max_hold, bot.lev[1], bot.lev[-1], bot.terms.cost, bot.terms.slip, .25, .3, 1, True)
        n = r[1, 3]
        assert n - bot.s["trades"] == (bot.s["side"] != 0), (bot.rule.name, bot.book)
        # live stops fill at the first price past the stop, a touch worse than the backtest's exact level
        assert -0.0015 - 0.0006 * n < bot.equity(new[-1]) / 1000 - (1 + r[1, 0]) < 0.0015, (bot.rule.name, bot.book, n, bot.equity(new[-1]), r[1, 0])
        traded += n
    assert traded > 300


def test_scramble_keeps_drift_and_daily_rhythm():
    g = np.random.default_rng(1)
    days, slots = np.repeat(np.arange(200), 8), np.tile(np.arange(8), 200)
    c = 100 * np.exp(np.cumsum(g.normal(0, .01 * (1 + slots))))
    o = np.r_[100, c[:-1]] * 1.0001
    b = {"t": np.arange(1600.0), "o": o, "h": np.maximum(o, c) * 1.001, "l": np.minimum(o, c) * .999, "c": c, "v": slots + 1.0}
    x = fast.scramble(b, days, slots, (days >= 150).astype(int), np.random.default_rng(2))
    assert x["c"][-1] == pytest.approx(c[-1]) and x["c"][1199] == pytest.approx(c[1199]) and not np.allclose(x["c"], c)
    assert (x["v"] == b["v"]).all() and (x["h"] >= np.maximum(x["o"], x["c"])).all() and (x["l"] <= np.minimum(x["o"], x["c"])).all()
