from datetime import date, datetime, timedelta

import numpy as np
import pytest

from tradebots import data, market, stock_desk as sd
from tradebots.config import NY
from tradebots.lab import run
from tradebots.lab.portfolio import prepare
from tradebots.trader import Store

from test_lab import world  # noqa: F401


@pytest.fixture
def raw(world):  # noqa: F811
    d = dict(world[0])
    keep = np.array([x < 20260101 or market.is_session(date(x // 10000, x // 100 % 100, x % 100)) for x in map(int, d["dates"])])
    d = {k: x[keep] if k in ("dates", "c", "o", "v", "dollars", "raw") else x for k, x in d.items()}
    return d | {"names": d["ids"], "active": np.ones(len(d["ids"]), bool)}


def test_decisions_equal_the_backtests(raw):
    whole, first = run.load(raw, {})
    day = 20260930
    t = int(np.searchsorted(raw["dates"], day))
    d = prepare(sd.cut(raw, day))
    for i in ("V-M126-10-bills", "M252-25-always", "Q1-25", "V-MB-10-bills"):
        v = sd.VARIANTS[i]
        when, idx, w = run.held(v, whole, first)
        k = list(when).index(t)
        want = {}
        for j, p in zip(idx[k], w[k]):
            if j >= 0 and p > 1e-9:
                want[str(whole["ids"][j])] = want.get(str(whole["ids"][j]), 0) + p
        got = sd.weights(d, v)[0]
        assert set(got) == set(want) and all(got[s] == pytest.approx(want[s]) for s in got), i


def test_a_month_from_decision_to_trade(raw, tmp_path, monkeypatch):
    import asyncio
    monkeypatch.setattr(sd, "FIRST_DAY", 20260930)
    monkeypatch.setattr(sd, "RANDOM", 20)
    desk = sd.StockDesk(Store(tmp_path / "x.db"), tmp_path)
    assert desk.due(date(2026, 9, 29)) == (None, None)
    a, b = date(2026, 9, 30), date(2026, 10, 30)
    month, week = desk.due(a)
    assert month == a and week is None
    desk.decide(raw, a, month, week)
    order = desk.store.get("stocks_decision")                 # what the evening copies follow
    assert order["seen"] == order["day"] == 20260930 and order["want"][sd.CANDIDATE] == desk.s[sd.CANDIDATE]["want"] and len(order["want"]) == len(sd.VARIANTS)
    assert desk.due(a) == (None, None) and desk.due(date(2026, 10, 2)) == (None, date(2026, 10, 2)) and desk.due(date(2026, 11, 4)) == (b, b)
    one = desk.s[sd.CANDIDATE]
    assert sum(one["want"].values()) == pytest.approx(1) and len([i for i in desk.s if i.startswith("random-")]) == 20
    now, off = [datetime(2026, 10, 1, 9, 35, tzinfo=NY)], set()

    async def quotes(client, names):
        return {f: {"price": 50.0, "time": now[0].timestamp()} for f in names if f not in off}
    monkeypatch.setattr(data, "fetch_quotes", quotes)

    async def nothing(client, names, now):
        return {}
    monkeypatch.setattr(data, "late_quotes", nothing)  # no trade on any exchange
    skip = next(f for f in one["want"] if f.startswith("S") and f != "SPY")
    off.add(skip)
    asyncio.run(desk.step(None, now[0]))
    assert not one["shares"] and desk.s[sd.MARK]["shares"]
    now[0] += timedelta(minutes=30)
    asyncio.run(desk.step(None, now[0]))
    assert skip not in one["shares"] and one["shares"]["SPY"] > 0 and 998 < desk.value(one) < 1000
    assert desk.page()["random"]["bots"] >= 1
    again = sd.StockDesk(desk.store, tmp_path)
    for x in again.s.values():
        x["adjusted"] = "2026-11-02" if x["shares"] else None
    had = {i: set(x["picks"]) for i, x in again.s.items() if "picks" in x}
    again.decide(raw, b, b, b)
    stay = len(had[sd.CANDIDATE] & set(again.s[sd.CANDIDATE]["picks"]))
    for n in range(20):
        now_ = set(again.s[f"random-{n}"]["picks"])
        assert len(now_) == 10 and len(now_ & had[f"random-{n}"]) == stay
    held = next(f for f in again.s[sd.CANDIDATE]["shares"] if f not in again.s[sd.CANDIDATE]["want"])
    off.clear(); off.add(held)
    now[0] = datetime(2026, 11, 2, 10, 5, tzinfo=NY)
    asyncio.run(again.step(None, now[0]))
    assert held in again.s[sd.CANDIDATE]["shares"] and 990 < again.value(again.s[sd.CANDIDATE]) < 1000  # halted: still held
    again.s[sd.CANDIDATE]["want"] = {"SPY": 1.0}
    again.alive.discard(held)
    asyncio.run(again.step(None, now[0]))
    assert set(again.s[sd.CANDIDATE]["shares"]) == {"SPY"}  # gone for good: closed at its last price


def test_only_strategies_that_beat_the_index_are_watched():
    assert sd.CANDIDATE in sd.VARIANTS and all(sd.RESULTS[i]["choose"]["edge"] > 0 for i in sd.VARIANTS)
