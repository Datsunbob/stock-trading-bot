from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tradebots import catalyst, fast, stops
from tradebots.catalyst_desk import SCHEMA as CATALYST_TABLES
from tradebots.engine import LONG_BOOK
from tradebots.market import as_int, hours
from tradebots.strategies import STRATEGIES
from tradebots.trader import Desk, Store

from test_trader import FREE, picks, sessions


@pytest.fixture
def service(tmp_path):
    store = Store(tmp_path / "x.db")
    with store.write() as db:
        db.executescript(CATALYST_TABLES)
    desk, quick = Desk(store), fast.FastDesk(store, tmp_path)
    desk.hire(picks(LONG_BOOK, [next(s.id for s in STRATEGIES if s.style == "swing")] * 2), {"X": FREE})
    zero = dict.fromkeys(("prior_ret", "recent_ret", "prior_sharpe", "recent_sharpe", "recent_mdd", "prior_mdd", "prior_trades", "recent_trades", "days"), 0)
    quick.hire(pd.DataFrame([{"ticker": "SPY", "size": z, "book": LONG_BOOK, "strategy": fast.RULES[0].id} | zero for z in (15, 300, 1800, 2700)]))
    plans = catalyst.PLANS[:3]
    (tmp_path / "c").mkdir()
    pd.DataFrame({"plan": [p.id for p in plans], "full_pnl": [-5.0, 0.0, 9.0], "full_trades": [9, 0, 9]}).to_pickle(tmp_path / "c" / "results.pkl")
    return SimpleNamespace(store=store, desk=desk, fast=quick, catalyst=SimpleNamespace(folder=tmp_path / "c", prices={}, bots={p.id: catalyst.Account(p) for p in plans}))


def test_right_bots_stop_and_can_restart(service):
    service.desk.bots[0].s["cash"] = 850.0
    assert stops.apply(service, lambda t: None) == 3 + 1 + 2
    assert [bool(b.stopped) for b in service.fast.bots] == [True, True, True, False]
    assert [bool(b.stopped) for b in service.desk.bots] == [True, False]
    assert [bool(b.stopped) for b in service.catalyst.bots.values()] == [True, True, False]
    assert stops.apply(service, lambda t: None) == 0
    r = stops.report(service, lambda t: None)
    assert r["stopped"] == 6 and r["bots"] == 9 and sum(g["bots"] for g in r["groups"]) == 9
    assert stops.undo(service, stops.REASONS["loss"]) == 1 and not service.desk.bots[0].stopped
    with pytest.raises(ValueError):
        stops.undo(service)


def test_stopped_daily_bot_sells_once_and_never_buys(service):
    b, d = service.desk.bots[0], sessions(3)[2]
    b.s.update(side=1, qty=10.0, entry=80.0, cash=850.0, base=850.0, stop=1.0, last=80.0, planned=as_int(sessions(3)[1]), held=1)
    stops.apply(service, lambda t: 80.0)
    assert b.stopped
    n = 260
    hist = {"date": np.arange(n), **{k: np.linspace(50, 80, n) for k in "ohlc"}, "v": np.ones(n)}
    at = hours(d)[0] + timedelta(minutes=1)
    for k in range(5):
        now = at + timedelta(seconds=15 * k)
        service.desk.step({"X": {"price": 80.0, "time": now.timestamp(), "open": 80.0}}, {"X": hist}, now)
    t = service.store.rows("select * from trades where bot=?", b.id)
    assert b.s["side"] == 0 and len(t) == 1 and not b.s["orders"]
    again = Desk(service.store)
    service.desk = again
    stops.mark(service)
    assert again.bots[0].stopped  # survives a restart


def test_stopped_fast_bot_ignores_signals(service):
    stops.apply(service, lambda t: None)
    b = service.fast.bots[0]
    b.s["todo"] = [False, [1], 1.0]
    b.price(100.0, 1.0)
    assert b.s["side"] == 0 and b.s["cash"] == 1000.0
    b.s.update(side=1, qty=1.0, entry=100.0, mark=100.0, stop=1.0, base=1000.0)
    b.price(101.0, 2.0)
    assert b.s["side"] == 0 and b.done[0][-1] == "bot stopped"


def test_stopped_catalyst_bot_wants_nothing():
    a = catalyst.Account(catalyst.PLANS[0])
    x = SimpleNamespace(entry=a.plan.entry, kinds=["earnings"], aplus=True, symbol="X")
    assert a.wants(x)
    a.stopped = "why"
    assert not a.wants(x)


def test_one_bot_can_be_held_back_and_let_go(service):
    from tradebots import stops
    bot = str(service.fast.bots[0].id)
    assert stops.hold(service, "fast", bot, "test") == 1 and service.fast.bots[0].stopped == "test"
    assert stops.hold(service, "stock", "M126-25-bills", "fails the 50% rule") == 1
    assert stops.current(service.store)["stock", "M126-25-bills"] == "fails the 50% rule"
    assert stops.undo(service, kind="fast", bot=bot) == 1 and not service.fast.bots[0].stopped
    with pytest.raises(ValueError):
        stops.hold(service, "other", "1", "x")
