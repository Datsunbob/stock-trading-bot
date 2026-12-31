import numpy as np
import pandas as pd
import pytest

from tradebots import index_bots as ib


def prices(seed=1, drift=0.0003):
    g = np.random.default_rng(seed)
    dates = np.array([int(d.strftime("%Y%m%d")) for d in pd.bdate_range("2016-01-04", "2026-12-24")], float)
    out = {}
    for f in ib.FUNDS:
        s = 0.0002 if f == ib.CASH else 0.01
        c = 100 * np.exp(np.cumsum(g.normal(drift, s, len(dates))))
        o = np.r_[100, c[:-1]] * np.exp(g.normal(0, s / 3, len(dates)))
        out[f] = {"date": dates, "o": o, "h": np.maximum(o, c), "l": np.minimum(o, c), "c": c, "v": np.ones(len(dates))}
    return out


@pytest.fixture(scope="module")
def world():
    px = prices()
    return px, ib.period_ends(px["SPY"]["date"], 20261228), int(np.searchsorted(px["SPY"]["date"], ib.START)) - 1


def test_frozen_list():
    n = [r.group for r in ib.RULES]
    assert (n.count("main"), n.count("leveraged"), n.count("control")) == (24, 4, 3) and n.count("later") == 2 and len(ib.BY_ID) == 33


def test_holding_matches_the_fund(world):
    px, ends, first = world
    e = ib.simulate(ib.BY_ID["hold-SPY"], px, ends, first, cost=0)["equity"]
    assert e[-1] == pytest.approx(px["SPY"]["c"][-1] / px["SPY"]["o"][first + 1])


def test_rebalancing_keeps_wealth_and_costs_reduce_it(world):
    px, ends, first = world
    flat = {f: {k: np.full_like(x, 50.0) if k in "ohlc" else x for k, x in b.items()} for f, b in px.items()}
    for r in ib.RULES:
        if r.kind != "inverse" and r.kind != "vol":
            assert ib.simulate(r, flat, ends, first, cost=0)["equity"][-1] == pytest.approx(1)
        a, b = ib.simulate(r, px, ends, first, cost=0)["equity"][-1], ib.simulate(r, px, ends, first)["equity"][-1]
        assert b < a


def test_the_future_changes_nothing(world):
    px, ends, first = world
    cut = 2000
    other = {f: {k: np.where(np.arange(len(x)) > cut, x * 3, x) if k in "ohlc" else x for k, x in b.items()} for f, b in px.items()}
    for r in ib.RULES:
        a, b = ib.simulate(r, px, ends, first), ib.simulate(r, other, ends, first)
        assert np.allclose(a["equity"][:cut + 1], b["equity"][:cut + 1]), r.id


def test_new_holdings_do_not_earn_the_night_before(world):
    px, ends, first = world
    r = ib.BY_ID["trend-SPY-200-bil"]
    want = ib.targets(r, px, ends, first)
    t = next(i for i in range(first + 5, len(want)) if want[i] == {"SPY": 1.0})
    e = ib.simulate(r, px, ends, first, cost=0)["equity"]
    s, b = px["SPY"], px[ib.CASH]
    assert e[t + 1] / e[t] == pytest.approx(b["o"][t + 1] / b["c"][t] * s["c"][t + 1] / s["o"][t + 1])


def test_luck_test_is_calibrated():
    g = np.random.default_rng(3)
    p = [ib.spa(g.normal(0, .01, (600, 10)), 5, 300, s) for s in range(40)]
    assert 0.3 < np.mean(p) < 0.75
    x = g.normal(0, .01, (600, 10)); x[:, 2] += .002
    assert ib.spa(x, 5, 500) < 0.02


def test_study_runs(world):
    s = ib.study(world[0], 20261228)
    spy = next(r for r in s["rows"] if r["id"] == "hold-SPY")
    assert spy["grade"]["seven"] == 0 and spy["seven"]["beta"] == pytest.approx(1) and not spy["beats_spy"] and s["missing"] == 0


def test_live_desk_follows_the_rules(world, tmp_path, monkeypatch):
    import asyncio
    from datetime import datetime, timedelta

    from tradebots import data
    from tradebots.trader import Store
    px, clock = world[0], [datetime(2026, 12, 27, 12, tzinfo=ib.NY)]

    class Now(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock[0]
    monkeypatch.setattr(ib, "datetime", Now)
    price = {f: float(b["c"][-1]) for f, b in px.items()}

    async def daily(*a):
        return px

    async def quotes(client, names):
        return {f: {"price": price[f], "time": clock[0].timestamp()} for f in names}
    monkeypatch.setattr(data, "fetch_daily", daily)
    monkeypatch.setattr(data, "fetch_quotes", quotes)
    monkeypatch.setattr(ib, "spa", lambda *a: 0.5)

    class Client:
        async def get(self, url, params, headers):
            k = 1 if params["adjustment"] == "raw" else 0.5
            return type("R", (), {"raise_for_status": lambda s: None, "json": lambda s: {"bars": {f: [{"c": 10.0 * k}] for f in params["symbols"].split(",")}}})()
    desk = ib.IndexDesk(Store(tmp_path / "x.db"))
    asyncio.run(desk.refresh(None))
    clock[0] = datetime(2026, 12, 28, 9, 32, tzinfo=ib.NY)
    asyncio.run(desk.step(Client(), clock[0]))
    assert all(990 < desk.value(b) <= 1000 and b["trades"] == 1 and not b["want"] for b in desk.s.values())
    again = ib.IndexDesk(desk.store)
    assert again.value(again.s["hold-QQQ"]) == pytest.approx(desk.value(desk.s["hold-QQQ"]))
    before = again.s["hold-SPY"]["shares"]["SPY"]
    clock[0] += timedelta(days=1)
    asyncio.run(again.step(Client(), clock[0]))  # a 2-for-1 split overnight
    assert again.s["hold-SPY"]["shares"]["SPY"] == pytest.approx(2 * before) and len(again.page()["rows"]) == 33 and "later-ladder" not in again.s
    asyncio.run(again.step(Client(), clock[0]))
    assert again.s["hold-SPY"]["shares"]["SPY"] == pytest.approx(2 * before)
    from tradebots import stops
    again.store.db.executescript(stops.SCHEMA)
    with again.store.write() as db:
        db.execute("insert into stops values('fund','hold-QQQ','test','now',0)")
    was = again.value(again.s["hold-QQQ"])
    for _ in range(2):  # a paused fund bot sells once, keeps the cash, and ignores new instructions
        asyncio.run(again.step(Client(), clock[0]))
        again.s["hold-QQQ"]["want"] = {"QQQ": 1.0}
    b = again.s["hold-QQQ"]
    assert not b["shares"] and b["trades"] == 2 and was * .998 < b["cash"] < was
    row = next(r for r in again.page()["rows"] if r["id"] == "hold-QQQ")
    assert row["stopped"] == "test" and row["live_pnl"] == pytest.approx(b["cash"] - 1000, abs=.01)


def test_crash_exit_and_ladder_match_a_plain_retelling(world):
    """Written out again, day by day, from the rule sheet rather than from the module."""
    _, ends, first = world
    px = prices(5)
    for f in ("o", "h", "l", "c"):
        px["QQQ"][f] = px["QQQ"][f] ** 2 / 100  # wild enough for the crash exit to act
    q, n = px["QQQ"]["c"], len(px["QQQ"]["c"])
    on, want, hold = {}, {"later-crash-exit": {}, "later-ladder": {}}, {}
    for t in range(199, n):
        for f in ("QQQ", "SPY", "IEF"):
            c = px[f]["c"]
            ma = c[t - 199:t + 1].mean()
            if f not in on:
                on[f] = c[t] > ma
            elif c[t] > ma * 1.01:
                on[f] = True
            elif c[t] < ma * 0.99:
                on[f] = False
        vol = pd.Series(q[t - 20:t + 1]).pct_change().std() * 252 ** .5
        new = {"later-ladder": next((f for f in ("QQQ", "SPY", "IEF") if on[f]), "BIL")}
        if ends["week"][t] or t == first:
            new["later-crash-exit"] = "BIL" if not on["QQQ"] and vol > .25 else "QQQ"
        for k, f in new.items():
            if t >= first:
                want[k][t] = f if hold.get(k) != f or t == first else None
            hold[k] = f
    for k, w in want.items():
        got = ib.targets(ib.BY_ID[k], px, ends, first)
        assert all((got[t] and next(iter(got[t]))) == w.get(t) for t in range(first, n)), k
        assert sum(x is not None for x in w.values()) > 3


def test_a_quiet_fund_is_bought_at_the_late_price(world, tmp_path, monkeypatch):
    import asyncio
    from datetime import datetime

    from tradebots import data
    from tradebots.trader import Store
    now = datetime(2026, 12, 28, 9, 35, tzinfo=ib.NY)

    async def quotes(client, names):
        return {"SPY": {"price": 700.0, "time": now.timestamp()}, "BIL": {"price": 80.0, "time": now.timestamp() - 9e4}}

    async def late(client, names, at):
        assert names == ["BIL"]
        return {"BIL": {"price": 91.5, "time": at.timestamp() - 1000}}
    monkeypatch.setattr(data, "fetch_quotes", quotes)
    monkeypatch.setattr(data, "late_quotes", late)
    desk = ib.IndexDesk(Store(tmp_path / "x.db"))
    desk.s = {"later-crash-exit": {"cash": 1000.0, "shares": {}, "trades": 0, "start": None, "want": {"BIL": 1.0}}, "hold-SPY": {"cash": 1000.0, "shares": {}, "trades": 0, "start": None}}
    asyncio.run(desk.step(None, now))
    assert not desk.s["later-crash-exit"]["shares"]
    now = now.replace(hour=9, minute=50)
    asyncio.run(desk.step(None, now))
    b = desk.s["later-crash-exit"]
    assert b["shares"]["BIL"] == pytest.approx(1000 / 91.5, rel=1e-3) and b["start"]
