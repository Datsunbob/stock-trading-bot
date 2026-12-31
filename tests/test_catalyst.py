"""Each rule of the catalyst sheet, checked on hand-made prices."""
from dataclasses import replace

import numpy as np
import pytest

from tradebots import catalyst as cat

STOPS = {"vwap": 98.0, "range": 97.0, "pullback": 98.5}
NEWS = [[0.0, {"earnings": False, "report": False}]]


def setup(symbol="AAA", bar=5, entry="breakout", kinds=None, aplus=False, close=100.0, stops=STOPS, can_hold=True):
    return cat.Setup(symbol, bar, entry, kinds or {"earnings": False}, aplus, close, 3.0, stops, 95.0, np.inf, can_hold)


def bot(state=None, **k):
    return cat.Account(replace(cat.Plan("both", "any", "vwap", 1.5, True, 1.0), **k), state)


@pytest.mark.parametrize("text,kinds", [
    ("Micron Q1 Adj. EPS $4.78 Beats $3.94 Estimate, Raises Outlook", {"earnings": True}), ("Nvidia Raises FY26 Guidance", {"earnings": False}),
    ("Goldman Sachs Upgrades Ford to Buy, Raises Price Target to $15", {"upgrade": False}), ("FDA Approves Lilly's New Drug", {"fda": True}),
    ("Palantir Wins $178 Million Army Contract", {"deal": True}), ("Acme Q2 EPS $0.10 Misses $0.20 Estimate", {}), ("Why Tesla Shares Are Trading Higher", {}),
    ("Citi Downgrades X to Sell", {}), ("Acme Phase 3 Trial Did Not Meet Primary Endpoint", {}), ("FDA Approval Pending For Acme Drug", {}), ("FDA Issues Complete Response Letter To Z", {}), ("Acme Wins $5M Contract", {"deal": False})])
def test_headlines(text, kinds):
    assert cat.catalysts([[0, cat.read_headline(text)]], 1) == kinds


def test_later_or_mixed_news_does_not_count():
    good, bad = cat.read_headline("Acme Q2 EPS $1 Beats $0.9 Estimate"), cat.read_headline("Acme Cuts FY26 Guidance")
    assert cat.catalysts([[10, good]], 9) == {} and cat.catalysts([[1, good], [2, bad]], 9) == {}


def test_risk_sizing_whole_shares_and_cash_only():
    b = bot(); assert b.enter(setup(), 100.0, 0)
    assert b.s["open"]["AAA"]["qty"] == 7  # $15 over $2 a share
    b = bot(); b.enter(setup(aplus=True), 100.0, 0)
    assert b.s["open"]["AAA"]["qty"] == 9  # $22.50 allows 11, cash allows 9
    b = bot(size=0.5); b.enter(setup(), 100.0, 0)
    assert b.s["open"]["AAA"]["qty"] == 4 and b.s["settled"] > 0


def test_sale_money_waits_a_day():
    b = bot(); b.enter(setup(), 100.0, 0); b.touch("AAA", 97, 97, 97, 1)
    assert not b.s["open"] and b.s["unsettled"][0][0] > 600 and b.s["settled"] < 310
    b.new_day(); assert not b.s["unsettled"] and 975 < b.s["settled"] < 1000 and b.s["day_start"] == b.s["settled"]
    b = bot(); b.new_day(2); b.enter(setup(), 100.0, 0); b.touch("AAA", 97, 97, 97, 1); b.new_day(2); assert b.s["settled"] < 310; b.new_day(2); assert b.s["settled"] > 975


def test_two_positions_four_trades_no_reentry():
    b = bot({"settled": 1e6}, size=1e-3)
    assert b.enter(setup("A"), 100, 0) and b.enter(setup("B"), 100, 0) and not b.enter(setup("C"), 100, 0)
    b.touch("A", 97, 97, 97, 1)
    assert not b.enter(setup("A"), 100, 0) and b.enter(setup("C"), 100, 0)
    b.touch("B", 97, 97, 97, 1); assert b.enter(setup("D"), 100, 0)
    b.touch("C", 97, 97, 97, 1); assert not b.enter(setup("E"), 100, 0)
    b.new_day(); assert b.enter(setup("A"), 100, 0)


def test_daily_loss_and_floor():
    b = bot(); b.enter(setup(), 100, 0); b.check_limits({"AAA": 92}); assert b.s["halted_day"] and not b.wants(setup("B"))
    b.new_day(); assert b.s["day_start"] and not b.s["halted_day"]
    b = bot({"settled": 799.0}); b.check_limits(); assert not b.s["halted"]
    b.s["best"] = 2000.0; b.s["settled"] = 661.0; b.check_limits(); assert not b.s["halted"]
    b.s["settled"] = 659.0; b.check_limits(); b.new_day(); assert b.s["halted"] and not b.wants(setup())


def test_breakeven_half_and_trail():
    b = bot(); b.enter(setup(), 100, 0); p = b.s["open"]["AAA"]
    b.touch("AAA", 101, 102.1, 101, 1); b.manage("AAA", np.array([101.0]), 102); assert p["stop"] == 100 and p["qty"] == 7
    b.touch("AAA", 102, 104, 102, 2); assert p["half"] and p["qty"] == 4
    b.manage("AAA", np.array([102.5, 102.6]), 103); b.manage("AAA", np.array([103, 102.5, 103.2]), 103.5); assert p["stop"] == pytest.approx(102.48)
    b.manage("AAA", np.array([103, 101.0, 103.2]), 103.5); assert p["stop"] == pytest.approx(102.48)  # never lower
    b.touch("AAA", 101, 101, 101, 3); assert not b.s["open"] and b.s["won"] == 1 and b.log[0][7] == "trailing stop"


def test_stop_first_and_gap_through():
    b = bot(); b.enter(setup(), 100, 0); b.touch("AAA", 100, 110, 97.9, 1); assert b.log[0][7] == "stop" and b.log[0][9] < -1
    b = bot(); b.enter(setup(), 100, 0); b.touch("AAA", 90, 91, 90, 1); assert b.log[0][3] < 90


def test_overnight_only_for_winners_without_a_report_due():
    for kw, x, price, stays in (({}, {}, 103, True), ({}, {}, 101, False), ({"hold": False}, {}, 103, False), ({}, {"can_hold": False}, 103, False)):
        b = bot(**kw); b.enter(setup(**x), 100, 0); b.close_day("AAA", price, 1); assert bool(b.s["open"]) == stays
    b = bot(); b.enter(setup(), 100, 0)
    for _ in range(3):
        b.close_day("AAA", 103, 1); assert b.s["open"]["AAA"]["stop"] >= 100; b.new_day()
    b.close_day("AAA", 103, 1); assert not b.s["open"]


def test_take_profit_before_round_number():
    assert cat.take_profit(100, 2, 1.5) == 103 and cat.take_profit(96.5, 2, 2.0) == pytest.approx(99.93)


def test_refuses_chasing_and_widened_stops():
    assert not bot().enter(setup(), 101.5, 0) and not bot().enter(replace(setup(), ceiling=99.0), 100, 0) and not bot().enter(replace(setup(), floor=100.5), 100, 0) and not bot().enter(setup(), 97.9, 0) and not bot().enter(setup(stops=STOPS | {"vwap": 90.0}), 100, 0)


def day(n=78, **k):
    c = np.full(n, 100.0); c[10:] = 102
    v = np.full(n, 1e6); v[10] = 3e6
    return {"o": np.r_[100, c[:-1]], "h": np.maximum(np.r_[100, c[:-1]], c) + .1, "l": np.minimum(np.r_[100, c[:-1]], c) - .1, "c": c, "w": c.copy(), "v": v, "prev": 99.0, "sma20": 95.0, "adv": 5e6} | k


def find(b, news=NEWS, weak=None, **k):
    return cat.find_setups("AAA", b, news, np.zeros(78, bool) if weak is None else weak, 1000.0, **k)


def test_breakout_needs_every_condition():
    x = find(day()); assert [s.bar for s in x if s.entry == "breakout"] == [10] and x[0].can_hold
    late = [[1000 + 300 * 11 + 1, NEWS[0][1]]]
    for bad in (find(day(sma20=103.0)), find(day(adv=1e6)), find(day(prev=4.0)), find(day(adv=6e7)), find(day(), news=late), find(day(), weak=np.ones(78, bool)), find(day(prev=94.0)), find(day(), last_entry=10)):
        assert not [s for s in bad if s.bar == 10 and s.entry == "breakout"]
    v = day()["v"]; v[10] = 9e5; assert not [s for s in find(day(v=v)) if s.bar == 10 and s.entry == "breakout"]


def test_entry_window():
    b = day(); b["c"] = 100 + np.arange(78) % 5 * 0.7; b["h"], b["l"] = b["c"] + .1, b["c"] - .1
    bars = [s.bar + 1 for s in find(b)]
    assert bars and min(bars) >= 3 and max(bars) <= 59


def test_live_and_backtest_see_the_same_setups():
    g = np.random.default_rng(2); seen = 0
    for _ in range(40):
        c = 100 * np.exp(np.cumsum(g.normal(.0004, .004, 78))); o = np.r_[100, c[:-1]]
        b = day(o=o, c=c, h=np.maximum(o, c) * 1.001, l=np.minimum(o, c) * .999, w=(o + c) / 2, v=g.lognormal(13, .6, 78), adv=3e6, prev=98.0)
        whole = find(b); live = []
        for i in range(2, 78):
            live += cat.find_setups("AAA", {k: x[:i + 1] if isinstance(x, np.ndarray) else x for k, x in b.items()}, NEWS, np.zeros(i + 1, bool), 1000.0, only=i)
        assert whole == live; seen += len(whole)
    assert seen > 20


def test_backtest_day():
    b = day(); x = find(b)
    d = {"day": 20260105, "n": 78, "bars": {"AAA": b}, "follow": {}}
    r = cat.run(cat.Plan("breakout", "any", "range", 1.5, False, 1.0), [d], {20260105: x})
    assert len(r["log"]) == 1 and r["log"][0][4] == (20260105, 11) and r["log"][0][7] == "close" and r["curve"][0] == pytest.approx(1000 - 7 * 102 * 2 * cat.COST, abs=.01) 


def test_live_breakeven_and_no_reentry_after_any_stop():
    b = bot(); b.enter(setup(), 100, 0); b.touch("AAA", 102, 102, 102, 1); b.touch("AAA", 100, 100, 100, 2)
    assert b.log[0][7] == "breakeven stop" and b.s["banned"] == ["AAA"]


def test_later_prices_cannot_free_a_slot_for_an_earlier_entry():
    a, b, c = day(), day(), day()
    for x in (a, b):
        x["l"] = x["l"].copy(); x["l"][12] = 90  # both stopped inside bar 12
    s = [setup(t, bar) for t, bar in (("A", 9), ("B", 9), ("C", 11))]
    s = [replace(x, close=102.0) for x in s]
    d = {"day": 20260105, "n": 78, "bars": {"A": a, "B": b, "C": c}, "follow": {}}
    for x in (a, b, c):
        x["o"] = np.full(78, 102.0)
    r = cat.run(cat.Plan("breakout", "any", "vwap", 1.5, False, 0.5), [d], {20260105: s})
    assert {x[0] for x in r["log"]} == {"A", "B"}


def test_estimate_changes_are_not_reports():
    assert "report" not in cat.read_headline("XYZ Q2 EPS Estimates Revised") and "report" in cat.read_headline("XYZ Q2 EPS $1.00 Misses $1.10 Estimate")


@pytest.mark.parametrize("text,symbol,name,kinds", [
    ("Raymond James Upgrades Humana to Outperform", "RJF", "Raymond James Financial, Inc. Common Stock", {}),
    ("Raymond James Upgrades Humana to Outperform", "HUM", "Humana Inc. Common Stock", {"upgrade": False}),
    ("Morgan Stanley Upgraded to Buy at Citi", "MS", "Morgan Stanley Common Stock", {"upgrade": False}),
    ("Airbus Secures Order for 110 Aircraft from Avolon", "AIR", "AAR Corp. Common Stock", {}),
    ("Boeing Awarded $930.77 Million US Navy Contract for Super Hornet Upgrades", "BA", "The Boeing Company Common Stock", {"deal": True}),
    ("AMD Raises FY26 Guidance", "AMD", "Advanced Micro Devices, Inc. Common Stock", {"earnings": False}),
    ("Delta Air Lines Reports Q3 2026 Financial Results", "DAL", "Delta Air Lines, Inc. Common Stock", {"earnings": False}),
    ("Rocket Companies to Announce Third Quarter 2026 Results on October 29, 2026", "RKT", "Rocket Companies, Inc. Class A Common Stock", {}),
    ("Goldman Sachs Raises Brent Crude Forecast for December", "GS", "Goldman Sachs Group, Inc. (The) Common Stock", {}),
    ("President Trump Signs Executive Order Targeting Mortgage and Housing Costs", "FNMA", "Federal National Mortgage Association", {}),
    ("McDonald's Reports Third Quarter 2026 Results", "MCD", "McDonald's Corporation Common Stock", {"earnings": False}),
    ("Eli Lilly Announces Pricing of Public Offering", "LLY", "Eli Lilly and Company Common Stock", {}),
    ("CVS Health Raises 2026 Guidance and Expands Medicare Offerings", "CVS", "CVS Health Corporation Common Stock", {"earnings": False})])
def test_headline_must_be_about_the_company(text, symbol, name, kinds):
    assert cat.catalysts([[0, cat.read_headline(text, symbol, name)]], 1) == kinds


def test_refill_counts_trades_after_the_floor():
    b = day(); x = find(b)
    crash = {**b, "l": b["l"].copy(), "c": b["c"].copy(), "o": b["o"].copy()}
    for k in "loc":
        crash[k][x[0].bar + 2:] = 50.0  # gaps far through the stop
    days = [{"day": 20260105 + i, "n": 78, "bars": {"AAA": crash}, "follow": {}} for i in range(4)]
    plan = cat.Plan("breakout", "any", "range", 1.5, False, 1.0)
    setups = {d["day"]: x[:1] for d in days}
    once, every = cat.run(plan, days, setups), cat.run(plan, days, setups, refill=True)
    assert once["halted"] and len(once["log"]) < 4 and len(every["log"]) == 4
    assert len({round(t[9], 6) for t in every["log"]}) == 1  # the same money at risk every day


def test_trade_quality():
    import pandas as pd

    from tradebots.catalyst_desk import trade_quality
    few = [p.id for p in cat.PLANS if p.catalyst == "any"][:2]
    real = pd.DataFrame([[p, y, y * 10000 + 105 + d, 0.5 if d % 2 else -0.1] for p in few for y in (2025, 2026) for d in range(10)], columns=["plan", "year", "day", "r"])
    out = trade_quality(real, [real.assign(r=0.0), real.assign(r=0.1)])
    assert [r["label"] for r in out] == ["All years", "2025", "2026"] and abs(out[0]["r"] - 0.2) < 1e-9 and out[0]["trades"] == 20
    assert out[0]["days"] == 20 and out[0]["random_range"] == [0.0, 0.1] and 0.05 < out[0]["error"] < 0.09


def test_anatomy_adds_up():
    from tradebots.anatomy import dissect
    b = day(); x = find(b)
    out = dissect([{"day": 20260105 + i, "n": 78, "bars": {"AAA": b}, "follow": {}, "setups": x} for i in range(3)])
    t = {(r["by"], r["value"], r["side"]): r for r in out["trades"]}
    assert t["all", "all", "net"]["n"] == sum(r["n"] for r in out["trades"] if r["by"] == "exit" and r["side"] == "net")
    assert t["all", "all", "gross"]["mean"] > t["all", "all", "net"]["mean"] and 0 < out["share_of_money_at_work"] < 1
    assert {r["value"] for r in out["after_basis_points"] if r["by"] == "after"} == {"15 min", "30 min", "1 hour", "2 hours", "close"}


def test_breakeven_inside_one_bar():
    """Up by the risk and back at the entry within the same 5 minutes: live, the stop has moved, so the test must sell too."""
    n = 78
    flat = np.full(n, 100.0)
    h, l, c = flat + .1, flat - .1, flat.copy()
    h[20], c[20], l[20] = 102.5, 99.9, 99.5
    b = {"o": flat, "h": h, "l": l, "c": c, "v": np.full(n, 1000.0), "w": flat}
    x = setup("AAA")
    r = cat.run(cat.BY_ID["both-any-vwap-2R-day-100"], [{"day": 20260105, "start": 0, "n": n, "bars": {"AAA": b}, "follow": {}}], {20260105: [x]})
    assert [(q[5], q[7]) for q in r["log"]] == [((20260105, 20), "breakeven stop")]


def test_history_test_applies_the_fifty_percent_rule(tmp_path):
    import gzip
    import pickle

    from tradebots import catalyst_desk as desk
    n = 78
    flat = np.full(n, 100.0)
    b = {"o": flat, "h": flat + .1, "l": flat - .1, "c": flat, "v": np.full(n, 1000.0), "w": flat}
    f = tmp_path / "days_2026-01.pkl.gz"
    with gzip.open(f, "wb") as z:
        pickle.dump([{"day": 20260105, "start": 0, "n": n, "bars": {"AAA": b}, "follow": {}, "follow_out": {}, "setups": [setup("AAA")]}], z)
    spy = np.array([739000, 740000]), np.array([1.0, 1.1])
    a, = desk._test(([f], ["both-any-vwap-2R-day-100"], 20260000, None, spy))
    assert a["rule"] == "passes" and a["full_trades"] == 1 and a["slowest"] is None
