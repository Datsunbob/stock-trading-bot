"""The live bots must act like the backtest when they are fed the same prices."""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from tradebots import config
from tradebots.engine import LEVERAGED_BOOK, LONG_BOOK, Terms, simulate
from tradebots.market import as_int, group_bars, hours, is_session, next_open, read_candles
from tradebots.data import NY
from tradebots.strategies import STRATEGIES, Bars
from tradebots.trader import Desk, Store

from test_engine import fair_market

FREE = Terms(cost=0.0005, slip=0.0)


def sessions(n):
    out, d = [], datetime(2026, 1, 2).date()
    while len(out) < n:
        if is_session(d):
            out.append(d)
        d += timedelta(days=1)
    return out


def picks(book, ids):
    zero = dict.fromkeys(("full_ret", "recent_ret", "full_sharpe", "full_mdd", "risk", "prospects", "score", "hold_full", "full_trades", "full_win", "five_ret"), 0)
    return pd.DataFrame([{"ticker": "X", "book": book, "strategy": i} | zero for i in ids])


@pytest.mark.parametrize("book", [LONG_BOOK, LEVERAGED_BOOK])
def test_live_matches_backtest(tmp_path, book):
    """Replay 40 sessions through the live path. Each session's prices visit open, the adverse extreme,
    the other extreme, then the close, which is the order the backtest assumes."""
    o, h, l, c, v = fair_market(days=340, steps=60, seed=3)
    keep, days = 300, sessions(40)
    dates = np.concatenate([np.arange(keep), [as_int(d) for d in days]])
    data = {"date": dates, "o": o, "h": h, "l": l, "c": c, "v": v}
    # Breakout rules see the extremes in an order the daily bar cannot fix, so compare the rest exactly.
    rules = [s for s in STRATEGIES if s.family != "Intraday breakout"]
    desk = Desk(Store(tmp_path / "x.db"))
    desk.hire(picks(book, [s.id for s in rules]), {"X": FREE})
    for t, d in enumerate(days, keep):
        hist = {k: x[:t] for k, x in data.items()}
        start, end = hours(d)
        for b in desk.bots:
            q = lambda p, at: ({"X": {"price": p, "time": at.timestamp(), "open": o[t]}}, {"X": hist}, at)
            desk.bots, everyone = [b], desk.bots
            desk.step(*q(o[t], start + timedelta(minutes=1)))
            path = (l[t], h[t]) if b.s["side"] > 0 else (h[t], l[t])
            for k, p in enumerate(path):
                s = b.s  # the market trades through the exact stop or target on its way
                if s["side"]:
                    first = max(s["stop"], b.liquidation()) if s["side"] > 0 else min(s["stop"], b.liquidation())
                    for level in (first, s["target"]):
                        if level and l[t] <= level <= h[t] and s["side"] and (level == first) == (k == 0):
                            desk.step(*q(level, start + timedelta(minutes=5 + 10 * k)))
                desk.step(*q(p, start + timedelta(minutes=10 + 10 * k)))
            desk.step(*q(c[t], end - timedelta(minutes=1)))
            desk.bots = everyone
    bars = Bars(o, h, l, c, v)
    for b in desk.bots:
        want = simulate(b.rule, book, bars, FREE, keep)[0][-1] * config.BOT_CASH
        assert b.equity() == pytest.approx(want, rel=1e-6), b.rule.name


def test_no_fills_on_stale_or_closed_market(tmp_path):
    o, h, l, c, v = fair_market(days=300, steps=30)
    hist = {"X": {"date": np.arange(300), "o": o, "h": h, "l": l, "c": c, "v": v}}
    desk = Desk(Store(tmp_path / "x.db"))
    desk.hire(picks(LEVERAGED_BOOK, [s.id for s in STRATEGIES]), {"X": FREE})
    monday = datetime(2026, 12, 28, 10, 0, tzinfo=NY)
    old = {"X": {"price": 100.0, "time": monday.timestamp() - 900}}
    desk.step(old, hist, monday)
    desk.step({"X": {"price": 100.0, "time": monday.timestamp() - 86400}}, hist, monday - timedelta(days=1))
    assert all(b.s["side"] == 0 and b.s["planned"] == 0 for b in desk.bots)


def test_late_start_skips_the_open(tmp_path):
    o, h, l, c, v = fair_market(days=300, steps=30)
    hist = {"X": {"date": np.arange(300), "o": o, "h": h, "l": l, "c": c, "v": v}}
    desk = Desk(Store(tmp_path / "x.db"))
    desk.hire(picks(LEVERAGED_BOOK, [s.id for s in STRATEGIES]), {"X": FREE})
    noon = datetime(2026, 12, 28, 12, 0, tzinfo=NY)
    desk.step({"X": {"price": float(c[-1]), "time": noon.timestamp(), "open": float(c[-1])}}, hist, noon)
    assert all(b.s["side"] == 0 for b in desk.bots) and any(b.s["orders"] for b in desk.bots)


def one(tmp_path, rule, book=LONG_BOOK):
    o, h, l, c, v = fair_market(days=300, steps=30)
    dates = np.array([as_int(d) for d in sessions(260)][-300:])
    hist = {k: x[-len(dates):] for k, x in zip("ohlcv", (o, h, l, c, v))} | {"date": dates}
    desk = Desk(Store(tmp_path / "x.db"))
    desk.hire(picks(book, [rule]), {"X": FREE})
    return desk, desk.bots[0], hist


def quote(p, at, **more):
    return {"X": {"price": float(p), "time": at.timestamp()} | more}


def test_split_and_dividend_adjustment(tmp_path):
    """Last trade 100, official close 102, then 2-for-1. The $20 gain on 10 shares must survive."""
    _, b, hist = one(tmp_path, "S01")
    hist["c"][-1] = 102.0
    b.s.update(side=1, qty=10.0, entry=100.0, last=100.0, cash=1000.0, ref=[float(hist["date"][-1]), 102.0])
    b._readjust(hist | {"c": hist["c"] / 2})
    assert b.s["qty"] == 20 and b.s["entry"] == 50 and b.equity(51) == pytest.approx(1020)


def held(b, planned, **more):
    b.s.update(side=1, qty=10.0, entry=100.0, stop=95.0, last=101.0, cash=1000.0, base=1000.0, planned=planned, held=1, **more)


def test_swing_stop_works_in_the_last_two_minutes_and_without_history(tmp_path):
    desk, b, _ = one(tmp_path, "S01")
    at = datetime(2026, 12, 28, 15, 59, tzinfo=NY)
    held(b, 20261228)
    desk.step(quote(94, at), {}, at)
    assert b.s["side"] == 0 and b.s["cash"] == pytest.approx(940 - 0.47)


def test_day_trade_never_survives_a_missed_close(tmp_path):
    desk, b, hist = one(tmp_path, "D41")
    held(b, 20261228)
    at = datetime(2026, 12, 29, 8, 0, tzinfo=NY)
    desk.step({}, {"X": hist}, at)
    assert b.s["side"] == 0 and b.s["cash"] == pytest.approx(1010 - 0.505)


def test_future_and_backward_prices_are_ignored(tmp_path):
    desk, b, _ = one(tmp_path, "S01")
    at = datetime(2026, 12, 28, 11, 0, tzinfo=NY)
    held(b, 20261228, last_time=at.timestamp() - 60)
    desk.step(quote(90, at + timedelta(minutes=5)), {}, at)
    desk.step(quote(90, at - timedelta(minutes=2)), {}, at)
    assert b.s["side"] == 1


def test_signals_use_the_open_not_the_first_price_seen(tmp_path):
    desk, b, hist = one(tmp_path, "D01")
    at = datetime(2026, 12, 28, 9, 35, tzinfo=NY)
    r, p = hist["h"][-1] - hist["l"][-1], hist["c"][-1]
    b.start_session(hist, quote(p + 0.2 * r, at, open=float(p))["X"], at)
    assert b.s["orders"]["1"][0] == pytest.approx(p + 0.3 * r)


def test_breakout_crossed_during_an_outage_is_not_revived(tmp_path):
    for gap, side in ((15, 1), (3600, 0)):
        desk, b, _ = one(tmp_path / str(gap), "D01")
        at = datetime(2026, 12, 28, 12, 0, tzinfo=NY)
        b.s.update(planned=20261228, seen=at.timestamp() - gap, orders={"1": [101.0, 2.0]})
        desk.step(quote(100, at, high=103.0, low=99.0), {}, at)
        assert b.s["side"] == side and not b.s["orders"]
        assert not side or b.s["entry"] == 101


def test_carried_position_is_protected_when_history_is_missing(tmp_path):
    desk, b, _ = one(tmp_path, "S01")
    held(b, 20261224)
    at = datetime(2026, 12, 28, 10, 0, tzinfo=NY)
    desk.step(quote(90, at), {}, at)
    assert b.s["side"] == 0


def test_missed_sessions_are_financed(tmp_path):
    desk, b, hist = one(tmp_path, "S27", LEVERAGED_BOOK)
    p = float(hist["c"][-1])
    b.s.update(side=1, qty=2000 / p, entry=p, stop=p * .5, last=p, cash=1000.0, base=1000.0, planned=int(hist["date"][-3]), held=1)
    hist["c"][-3:] = p
    at = datetime(2026, 12, 28, 9, 31, tzinfo=NY)
    b.rule = type("R", (), {"id": "R", "style": "swing", "max_hold": 0, "rule": staticmethod(lambda x: (np.zeros(len(x), bool),) * 4)})
    b.start_session(hist, quote(p, at)["X"], at)
    assert 1000 - b.s["cash"] == pytest.approx(3 * 1000 * 0.075 / 252, rel=1e-3) and b.s["held"] == 4


def test_state_survives_restart(tmp_path):
    desk = Desk(Store(tmp_path / "x.db"))
    desk.hire(picks(LONG_BOOK, ["S01"]), {"X": FREE})
    desk.bots[0].enter(1, 50.0, 1.0, datetime.now(NY))
    desk.save(datetime.now(NY))
    again = Desk(Store(tmp_path / "x.db")).bots[0]
    assert again.s == desk.bots[0].s and again.s["side"] == 1


def test_clock_and_candles():
    assert next_open(datetime(2026, 12, 27, 1, 0, tzinfo=NY)) == datetime(2026, 12, 28, 9, 30, tzinfo=NY)
    assert next_open(datetime(2026, 12, 31, 17, 0, tzinfo=NY)) == datetime(2027, 1, 4, 9, 30, tzinfo=NY)
    t0 = datetime(2026, 12, 28, 9, 30, tzinfo=NY).timestamp()
    b = {"date": t0 + 60 * np.arange(120)} | {k: 100 + np.arange(120.0) for k in "ohlc"} | {"v": np.ones(120)}
    g = group_bars(b, "1h")
    assert len(g["c"]) == 2 and g["o"].tolist() == [100, 160] and g["c"].tolist() == [159, 219] and g["v"].tolist() == [60, 60]
    late = {k: x[2:] for k, x in b.items()}
    assert group_bars(late, "5m")["date"][0] == t0
    assert not is_session(datetime(2026, 1, 19).date()) and hours(datetime(2026, 12, 24).date())[1].hour == 13
    flat = {k: np.full(30, 100.0) for k in "ohlc"} | {"v": np.ones(30)}
    assert read_candles(flat)["bias"] == 0
    assert read_candles(group_bars(b, "1m"))["bias"] > 0.5
