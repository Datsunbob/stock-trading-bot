"""The live early and evening catalyst bots against one run of the long test over the same days."""
import asyncio
from copy import deepcopy
from dataclasses import replace
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from tradebots import catalyst as cat, catalyst_late as late, market, stops
from tradebots.config import NY
from tradebots.lab import catalyst_hours as ch
from tradebots.trader import Store
from tests.test_catalyst import setup

DAYS = [date(2027, 1, d) for d in (4, 5, 6, 7, 8, 11, 12, 13)]
PLANS = ["both-any-vwap-1.5R-day-100", "both-any-vwap-1.5R-hold-100"]


@pytest.fixture
def world():
    """Eight sessions of three stocks with setups in all three parts of the day, as the long test's collector would give them."""
    g, regular, extra, tables = np.random.default_rng(4), [], [], {}
    size, price = ch.PRE + 78 + ch.POST, dict.fromkeys("ABC", 100.0)
    for d in DAYS:
        for s in "ABC":
            c = price[s] * np.exp(np.cumsum(g.normal(.0002, .004, size)))
            o = np.append(price[s], c[:-1])
            tables[d, s] = {"o": o, "c": c, "h": np.maximum(o, c) * 1.001, "l": np.minimum(o, c) * .999, "w": c, "v": np.full(size, 1e5), "first": 0}
            price[s] = c[-1]
    cut = lambda b: {k: x if k == "first" else x[ch.PRE:ch.PRE + 78] for k, x in b.items()}
    make = lambda s, i, b: replace(setup(s, i, close=b["c"][i], stops={k: b["c"][i] * .99 for k in ("vwap", "range", "pullback")}), floor=0.0, ceiling=b["c"][i] * 1.003)
    for n, d in enumerate(DAYS):
        whole = {s: tables[d, s] for s in "ABC"}
        inside = sorted((make(s, int(g.integers(4, 50)), cut(whole[s])) for s in "ABC"), key=lambda x: x.bar)
        outside = sorted(((make(s, i, whole[s]), w, {1: .001, 1 + ch.LATE: .001}) for s in "ABC" for i, w in ((int(g.integers(4, 14)), "early"), (int(g.integers(ch.PRE + 81, ch.PRE + 105)), "evening"))), key=lambda x: x[0].bar)
        after = {(late.number(e), s): tables[e, s] for e in DAYS[n + 1:n + 5] for s in "ABC"}
        regular.append({"day": late.number(d), "n": 78, "bars": {s: cut(whole[s]) for s in "ABC"}, "setups": inside, "follow_out": {k: cut(b) for k, b in after.items()}, "follow": {}, "candidates": 3})
        extra.append({"day": late.number(d), "bars": whole, "setups": outside, "random": [], "follow_out": after, "follow": {}, "candidates": 3})
    return regular, extra, tables


def rows_of(tables, symbols, frame, start, end):
    out = {}
    for (d, s), b in tables.items():
        if s in symbols:
            if frame == "1Day":
                if start.date() <= d <= end.date():
                    out.setdefault(s, []).append({"t": datetime(d.year, d.month, d.day, tzinfo=NY).isoformat(), "c": 50.0})
            else:
                for i in range(len(b["c"])):
                    t = datetime(d.year, d.month, d.day, 8, tzinfo=NY) + timedelta(minutes=5 * i)
                    if start <= t <= end:
                        out.setdefault(s, []).append({"t": t.isoformat()} | {k: float(b[f][i]) for k, f in zip(("o", "h", "l", "c", "vw", "v"), "ohlcwv")})
    return out


def desk(tmp_path, monkeypatch, world):
    regular, extra, tables = world
    monkeypatch.setattr(late, "KNOWN", [{"plan": p, "size": z, "test": {}} for p in PLANS for z in (.5, 1.0)])
    now = {}

    async def month(self, client, y, m):
        self.desk = self.desk or type("D", (), {"slow": None})()
        upto = late.number(now["d"])
        done = lambda days: [deepcopy(x) | {"follow_out": {k: b for k, b in x["follow_out"].items() if k[0] <= upto}} for x in days if x["day"] <= upto]
        return [done(regular), done(extra)]

    async def bars(pace, client, symbols, frame, start, end, adjustment="raw", feed="sip"):
        return rows_of(tables, symbols, frame, start, end)
    monkeypatch.setattr(late.CatalystLate, "_month", month)
    monkeypatch.setattr(late, "fetch_bars", bars)

    def make(apart=False):
        store = Store(tmp_path / "x.db")
        store.db.executescript(stops.SCHEMA)
        x = late.CatalystLate(store, tmp_path / "late")
        x.apart = apart
        return x
    return now, make


def whole_run(world, b, off=()):
    days = [{d["day"]: d for d in x} for x in world[:2]]
    return ch.run(cat.BY_ID[b["plan"]], late.joined(days[0]), {d["day"]: d for d in late.joined(days[1])}, b["size"], "free", off)


def evening(d):
    return datetime(d.year, d.month, d.day, 20, 30, tzinfo=NY)


def test_day_by_day_equals_one_long_test(tmp_path, monkeypatch, world):
    now, make = desk(tmp_path, monkeypatch, world)
    x = make()
    for d in DAYS:
        if d == date(2027, 1, 7):                     # an outage of one evening, then a restart
            continue
        if d == date(2027, 1, 8):
            x = make()
        now["d"] = d
        asyncio.run(x.step(None, evening(d)))
    overnight = 0
    for b in late.KNOWN:
        r, row = whole_run(world, b), x.rows[late.bot_id(b)]
        assert row["equity"] == pytest.approx(r["curve"][-1]) and row["trades"] == len(r["log"]) > 5
        assert {q[8].split("|")[0] for q in r["log"]} >= {"early"}
        overnight += sum(q[4][0] != q[5][0] for q in r["log"])
    assert overnight and x.page()["rows"][0]["live_pnl"] == round(x.rows[late.bot_id(late.KNOWN[0])]["equity"] - 1000, 2)


def test_a_booked_day_never_changes_and_keeps_its_prices_when_news_is_revised(tmp_path, monkeypatch, world):
    now, make = desk(tmp_path, monkeypatch, world)
    x = make()
    for d in DAYS[:3]:
        now["d"] = d
        asyncio.run(x.step(None, evening(d)))
    booked = {k: list(r["log"]) for k, r in x.rows.items()}
    kept = deepcopy(world)
    for days in world[:2]:                            # every old headline is revised away
        for q in days[:3]:
            q.update(setups=[], follow_out={})
    now["d"] = DAYS[3]
    asyncio.run(x.step(None, evening(DAYS[3])))
    for b in late.KNOWN:
        k = late.bot_id(b)
        assert x.rows[k]["log"][:len(booked[k])] == booked[k]
        short = [[q for q in days if q["day"] <= late.number(DAYS[3])] for days in kept[:2]]
        assert x.rows[k]["equity"] == pytest.approx(whole_run(short, b)["curve"][-1])


def test_a_paused_bot_sells_and_stops_also_after_an_outage(tmp_path, monkeypatch, world):
    now, make = desk(tmp_path, monkeypatch, world)
    x, b = make(), {"plan": PLANS[1], "size": 1.0, "test": {}}
    k = late.bot_id(b)
    for n, d in enumerate(DAYS):
        if n == 3:
            with x.store.write() as db:
                db.execute("insert into stops values(?,?,?,?,?)", ("catalyst_late", k, "test", f"{d}T07:00:00-05:00", 0.0))
            continue                                  # no collection on the day of the pause
        now["d"] = d
        asyncio.run(x.step(None, evening(d)))
    limit = datetime(2027, 1, 7, 9, 35, tzinfo=NY).timestamp()
    closed = x.rows[k]["log"]
    assert closed and not x.rows[k]["holding"] and all(q["opened"] < limit for q in closed)
    assert x.rows[k]["equity"] == pytest.approx(whole_run(world, b, [late.number(d) for d in DAYS[3:]])["curve"][-1])


def test_a_pause_lifted_before_the_day_is_collected_still_counts(tmp_path, monkeypatch, world):
    now, make = desk(tmp_path, monkeypatch, world)
    x, k = make(), late.bot_id(late.KNOWN[0])
    now["d"] = DAYS[0]
    with x.store.write() as db:
        db.execute("insert into stops values(?,?,?,?,?)", ("catalyst_late", k, "test", "2027-01-04T07:00:00-05:00", 0.0))
    monkeypatch.setattr(late.CatalystLate, "prepare", lambda *a: asyncio.sleep(0))
    asyncio.run(x.step(None, datetime(2027, 1, 4, 7, 10, tzinfo=NY)))
    with x.store.write() as db:
        db.execute("delete from stops")
    asyncio.run(x.step(None, evening(DAYS[0])))
    assert x.rows[k]["trades"] == 0 and x.rows[late.bot_id(late.KNOWN[1])]["trades"]


def test_a_failed_save_or_replay_is_tried_again(tmp_path, monkeypatch, world):
    now, make = desk(tmp_path, monkeypatch, world)
    x = make()
    now["d"] = DAYS[0]
    dumps = late.pickle.dumps
    monkeypatch.setattr(late.pickle, "dumps", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        asyncio.run(x.step(None, evening(DAYS[0])))
    assert not x.days["extra"]
    monkeypatch.setattr(late.pickle, "dumps", dumps)
    good = late.simulate
    monkeypatch.setattr(late, "simulate", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        asyncio.run(x.step(None, evening(DAYS[0])))
    monkeypatch.setattr(late, "simulate", good)
    asyncio.run(x.step(None, evening(DAYS[0])))
    assert x.rows and x.shown == late.number(DAYS[0])


def test_prices_of_an_unfinished_day_are_not_kept_and_the_replay_runs_apart(tmp_path, monkeypatch, world):
    now, make = desk(tmp_path, monkeypatch, world)
    x = make(apart=True)
    now["d"] = DAYS[1]                                # the collector already sees some of Tuesday
    asyncio.run(x.step(None, datetime(2027, 1, 5, 12, 0, tzinfo=NY)))
    assert list(x.days["extra"]) == [20270104] and not x.days["extra"][20270104]["follow_out"]
    assert x.rows[late.bot_id(late.KNOWN[0])]["trades"]


def test_a_day_the_market_was_shut_does_not_block_the_next(tmp_path, monkeypatch, world):
    now, make = desk(tmp_path, monkeypatch, world)
    for days in world[:2]:
        del days[2]                                   # January 6: the calendar says open, but there were no prices
    for s in "ABC":
        del world[2][DAYS[2], s]
    for days in world[:2]:
        for q in days:
            for k in [k for k in q["follow_out"] if k[0] == 20270106]:
                del q["follow_out"][k]
    x = make()
    for d in DAYS[:5]:
        now["d"] = d
        try:
            asyncio.run(x.step(None, evening(d)))
        except RuntimeError:
            assert d == DAYS[2]
    assert sorted(x.days["extra"]) == [20270104, 20270105, 20270107, 20270108]
    short = [[q for q in days if q["day"] <= 20270108] for days in world[:2]]
    for b in late.KNOWN:
        assert x.rows[late.bot_id(b)]["equity"] == pytest.approx(whole_run(short, b)["curve"][-1])


def test_a_close_that_is_missing_for_a_moment_is_waited_for(tmp_path, monkeypatch, world):
    now, make = desk(tmp_path, monkeypatch, world)
    x, real = make(), late.fetch_bars
    now["d"] = DAYS[0]
    asyncio.run(x.step(None, evening(DAYS[0])))

    async def gap(pace, client, symbols, frame, *a):
        got = await real(pace, client, symbols, frame, *a)
        return {s: r for s, r in got.items() if s != "A"} if frame == "1Day" else got
    monkeypatch.setattr(late, "fetch_bars", gap)
    now["d"] = DAYS[1]
    with pytest.raises(RuntimeError):
        asyncio.run(x.step(None, evening(DAYS[1])))
    assert list(x.days["extra"]) == [20270104]
    monkeypatch.setattr(late, "fetch_bars", real)
    asyncio.run(x.step(None, evening(DAYS[1])))
    assert (20270105, "A") in x.days["extra"][20270104]["follow_out"]


def test_nothing_is_collected_before_the_evening_is_over():
    at = lambda d, h, m: datetime(2027, 1, d, h, m, tzinfo=NY)
    assert late.CatalystLate.newest(at(4, 20, 24)) == date(2026, 12, 31)
    assert late.CatalystLate.newest(at(4, 20, 25)) == date(2027, 1, 4)
    assert late.CatalystLate.newest(at(9, 12, 0)) == date(2027, 1, 8)
    assert market.is_session(late.START)
