import json
from types import SimpleNamespace

import pytest

from tradebots import config, feed, server
from test_login import web  # noqa: F401
from test_stops import service  # noqa: F401


@pytest.fixture
def whole(service):  # noqa: F811
    fund = {"id": "a", "name": "A fund", "group": "main", "stopped": "", "live_pnl": -3.0, "live_trades": 1, "holding": ["SPY"], "seven": {"ret": .5, "mdd": .2}}
    service.index = SimpleNamespace(s={"a": {"start": "2026-12-29T09:31"}}, page=lambda: {"rows": [fund, fund | {"id": "hold-SPY", "group": "control", "seven": {"ret": 1.4, "mdd": .3}}]})
    service.evening = SimpleNamespace(page=lambda: {"rows": [{"id": "evening:a", "name": "A fund", "test": {"pnl": 500.0, "spy": 900.0, "worst": 20.0}, "live_pnl": 0.0, "stopped": "", "live_trades": 0, "holding": [], "next": None, "started": None}]})
    service.evening_stocks = SimpleNamespace(page=lambda: {"rows": [{"id": "evening-stock:a", "name": "A portfolio", "test": {"pnl": 500.0, "spy": 900.0, "worst": 20.0}, "live_pnl": 0.0, "stopped": "", "live_trades": 0, "holding": [], "next": None, "started": None}]})
    service.catalyst_late = SimpleNamespace(page=lambda: {"rows": []})
    service.longer = SimpleNamespace(page=lambda: {"rows": [{"id": "longer:SPY:60:long:S03", "name": "SPY 60m A rule", "ticker": "SPY", "minutes": 60, "book": "long", "test": {"pnl": 500.0, "spy": 900.0, "worst": .2}, "equity": 1001.0, "trades": 1, "side": 0, "stopped": "", "started": 1798750000.0, "last_trade": 1798750000.0}]})
    service.signals = SimpleNamespace(s={}, page=lambda: {"bots": [{"id": "matrix", "pnl": 0.0, "closed": 0, "holds": [], "rule": {}}]})
    service.stocks = SimpleNamespace(s={}, page=lambda: {"rows": []})
    with service.store.write() as db:
        db.executescript("create table if not exists news_trades(bot text, closed text)")
    b = service.desk.bots[0]
    service.store.set("falls", {f"daily:{b.id}": {"hold": False, "early": False, "worst": .1, "pnl": 250.0, "spy_pnl": 900.0, "years": {str(y): 1.0 for y in range(2019, 2027)}}})
    b.s.update(side=1, qty=10.0, entry=80.0, cash=900.0, base=900.0, opened="2026-12-29T10:00")
    return service


def test_feed(whole):
    d = feed.build(whole, lambda t: {"SPY": 99.0, "X": 90.0}.get(t))
    json.dumps(d, allow_nan=False)
    by = {g["name"]: g for g in d["groups"]}
    daily = by[feed.DAILY]
    assert daily["running"] == 2 and daily["traded_live"] == 1 and daily["passed"] == 1
    assert by[feed.NEWS]["passed"] is None and by[feed.SECONDS]["passed"] is None and by[feed.FUNDS]["running"] == 1
    me = next(b for b in d["bots"] if b["test"] and b["test"]["end_per_1000"] == 1250)
    assert me["test"]["benchmark_per_1000"] == 1900 and me["test"]["years"] == 7 and me["last_trade_at"] == feed.unix("2026-12-29T10:00-05:00") and me["started_at"]
    assert daily["ahead_live"] == int(me["equity"] > 1000)
    assert not any(k.startswith("_") for b in d["bots"] for k in b)


def test_key_opens_the_feed_only(web, whole, monkeypatch):  # noqa: F811
    monkeypatch.setattr(server, "service", whole)
    monkeypatch.setattr(server, "_price", lambda t: 90.0)
    assert web.get("/feed.json?key=").status_code == 401  # no key set: closed
    monkeypatch.setattr(config, "FEED_KEY", "k" * 40)
    good = "?key=" + "k" * 40
    assert web.get("/feed.json").status_code == web.get("/feed.json?key=é").status_code == web.post("/feed.json" + good).status_code == 401
    assert web.get("/feed.json" + good).json()["groups"]
    assert web.get("/api/state" + good).status_code == web.get("/charts.js" + good).status_code == 401
