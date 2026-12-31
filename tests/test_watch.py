import json
from types import SimpleNamespace

import pandas as pd
import pytest

from tradebots import stops, watch

from test_stops import service  # noqa: F401


@pytest.fixture
def watched(service):  # noqa: F811
    with service.store.write() as db:
        db.executescript(watch.SCHEMA)
    service.index = service.stocks = SimpleNamespace(page=lambda: {"rows": []})
    pd.DataFrame({"plan": list(service.catalyst.bots), "full_mdd": [.1, 0, .2], "full_pnl": [5.0, 0, 9.0]}).to_pickle(service.catalyst.folder / "results.pkl")
    service.results, service.daily = None, {}
    for b in service.desk.bots:
        b.info["full_mdd"] = .2
    return service


def rows(s):
    return s.store.rows("select * from alerts")


def test_a_bot_past_its_worst_drop_is_flagged_once_and_keeps_trading(watched):
    b = watched.desk.bots[0]
    assert watch.check(watched, lambda t: None) == 0
    b.s["cash"] = 1300.0
    watch.check(watched, lambda t: None)
    b.s["cash"] = 1100.0  # 15% under its best
    assert watch.check(watched, lambda t: None) == 0
    b.s["cash"] = 1000.0  # 23% under its best, though not under its start
    assert watch.check(watched, lambda t: None) == 1 and watch.check(watched, lambda t: None) == 0
    r, = rows(watched)
    assert r["why"] == "drop" and r["tested"] == .2 and abs(r["fell"] - 3 / 13) < 1e-9 and not b.stopped


def test_best_values_survive_a_restart(watched):
    b = watched.desk.bots[0]
    b.s["cash"] = 1500.0
    watch.check(watched, lambda t: None)
    del watched._peaks
    b.s["cash"] = 1100.0
    assert watch.check(watched, lambda t: None) == 1


def test_a_bot_is_paused_at_67_percent_and_can_restart(watched):
    b = watched.desk.bots[0]
    b.info["full_mdd"] = .99
    b.s["cash"] = 340.0
    watch.check(watched, lambda t: None)
    assert not b.stopped
    b.s["cash"] = 329.0
    watch.check(watched, lambda t: None)
    assert b.stopped == watch.PAUSED and [r["why"] for r in rows(watched)] == ["limit"]
    assert stops.undo(watched, kind="daily", bot=str(b.id)) == 1 and not b.stopped


def test_catalyst_floor_is_left_alone(watched):
    b = list(watched.catalyst.bots.values())[0]
    b.s["halted"] = True
    b.s["settled"] = 700.0
    assert watch.check(watched, lambda t: None) == 0


def test_evening_tests_are_noted(watched):
    b = list(watched.catalyst.bots.values())[0]
    b.s["settled"] = 850.0
    assert watch.check(watched, lambda t: None) == 1
    watched.store.set("cat_tested", [2, 84, "2000-01-01"])
    watch.retest(watched)
    assert rows(watched)[0]["again"] is None
    watched.store.set("cat_tested", [2, 84, "2099-01-01"])
    watch.retest(watched)
    assert json.loads(rows(watched)[0]["again"])["pnl"] == 5.0
    assert watch.page(watched)["still_profitable"] == 1
