"""Early and evening trades of the catalyst bots, on hand-made prices."""
from dataclasses import replace

import numpy as np

from tradebots import catalyst as cat
from tradebots.lab import catalyst_hours as ch
from tests.test_catalyst import bot, setup

PLAN = cat.Plan("both", "any", "vwap", 1.5, False, 1.0)
CLOSE = ch.PRE + 78


def flat(n, price=100.0):
    return {k: np.full(n, price) for k in "ohlcw"} | {"v": np.full(n, 1e5), "first": 0}


def days(bars=None, setups=(), number=20260105):
    return {"day": number, "n": 78, "bars": bars or {}, "setups": list(setups), "follow": {}}


def evening(path, bar=CLOSE + 5, window="evening", gap=.001, **k):
    """One stock whose closes follow `path` ({slot: price}) from that slot on."""
    b = flat(CLOSE + ch.POST)
    for i, p in path.items():
        for f in "ohlcw":
            b[f][i:] = p
    x = replace(setup(bar=bar, **k), ceiling=100.3)
    return {20260105: {"bars": {"AAA": b}, "setups": [(x, window, {1: gap, 1 + ch.LATE: gap})], "follow": {}}}


def test_regular_hours_match_the_original_test():
    g = np.random.default_rng(1)
    many, sets = [], {}
    for d in range(20260105, 20260125):
        bars, x = {}, []
        for s in "ABC":
            c = 100 * np.exp(np.cumsum(g.normal(0, .004, 78)))
            o = np.append(100, c[:-1])
            bars[s] = {"o": o, "c": c, "h": np.maximum(o, c) * 1.001, "l": np.minimum(o, c) * .999, "w": c, "v": np.full(78, 1e4), "first": 0}
            i = int(g.integers(4, 50))
            x.append(replace(setup(s, i, close=c[i], stops={k: c[i] * .99 for k in ("vwap", "range", "pullback")}), floor=0.0))
        many.append(days(bars, sorted(x, key=lambda q: q.bar), d) | {"follow": {(d - 1, s): bars[s] for s in "ABC"}})
        sets[d] = many[-1]["setups"]
    for plan in [p for p in cat.PLANS if p.catalyst in ("any", "earnings") and p.entry != "pullback"][::9]:
        a, b = cat.run(plan, many, sets), ch.run(plan, many, {})
        assert np.allclose(a["curve"], b["curve"]) and len(a["log"]) == len(b["log"]) and a["log"]


def test_an_evening_trade_ends_at_1945_and_pays_the_quoted_gap():
    r = ch.run(PLAN, [days()], evening({}))["log"][0]
    assert r[4][1] == CLOSE + 6 and r[5][1] == CLOSE + ch.OUT and r[7] == "19:45" and r[8].startswith("to 17:00|")
    assert np.isclose(r[6], -7 * 200 * .0012) and ch.run(PLAN, [days()], evening({}), .5)["log"][0][1] == 3


def test_a_wide_gap_or_a_price_that_ran_away_does_not_fill():
    assert not ch.run(PLAN, [days()], evening({}, gap=.003))["log"] and not ch.run(PLAN, [days()], evening({}, gap=np.nan))["log"]
    assert not ch.run(PLAN, [days()], evening({CLOSE + 6: 101.0}))["log"]


def test_late_prices_delay_the_entry_and_the_stop():
    path = {CLOSE + 30: 97.0, CLOSE + 33: 96.0}
    fast, slow = (ch.run(PLAN, [days()], evening(path, bar=CLOSE + 20), 1.0, f)["log"][0] for f in ("paid", "free"))
    assert fast[4][1] == CLOSE + 21 and slow[4][1] == CLOSE + 25
    assert fast[5][1] == CLOSE + 30 and np.isclose(fast[3], 97 * .9995 * (1 - .0012))
    assert slow[5][1] == CLOSE + 34 and np.isclose(slow[3], 96 * (1 - .0012)) and fast[7] == slow[7] == "stop"


def test_an_early_trade_runs_into_the_regular_session():
    r = ch.run(PLAN, [days()], evening({40: 104.0}, bar=5, window="early"))["log"]
    assert [x[7] for x in r] == ["close"] and r[0][4][1] == 6 and r[0][8].startswith("early|") and r[0][6] > 20


def test_all_hours_share_the_two_positions():
    b = flat(78)
    d = days({"B": b, "C": b}, [setup("B", 50), setup("C", 50)])
    plan = replace(PLAN, size=.5)
    e = evening({}, bar=5, window="early")
    assert {x[0] for x in ch.run(plan, [d], e)["log"]} == {"AAA", "B"}
    assert cat.COST == .0005 and cat.RISK == 15


def test_session_setups_apply_the_draft_rules():
    b = flat(48)
    b["v"][:] = 2e4
    b["c"][10:] = 101.5; b["h"][10:] = 101.6; b["w"][10:] = 101; b["v"][10] = 9e4
    st = {"prev": 100.0, "sma20": 95.0, "adv": 3e6, "last_report": 5}
    go = lambda b, st=st: ch.session_setups("AAA", b, st, [[0.0, {"earnings": False, "report": False}]], np.zeros(48, bool), 0.0, ch.LAST_POST, np.linspace(.001, .03, 48))
    x = go(b)
    assert x and x[0].bar == 10 and np.isclose(x[0].ceiling, 101.5 * 1.003)
    assert not go(b, st | {"prev": 93.9}) and not go(b | {"v": b["v"] / 10}, st | {"adv": 3e5 * 7})


def test_random_times_stay_in_their_session_and_under_the_days_rise():
    e = evening({})[20260105]
    for seed in range(30):
        go = lambda prev: list(ch.random_times(e["setups"], e["bars"], [{}, {"AAA": prev}], np.random.default_rng(seed)))
        x, w, _ = go(100.0)[0]
        assert CLOSE + 5 <= x.bar < CLOSE + ch.LATE_FROM - 1 and w == "evening" and np.isclose(x.ceiling, 100.3)
        assert not go(92.0)                          # up over 8% on the day


def test_a_fill_inside_a_candle_never_earns_from_that_candles_high():
    e = evening({})
    b = e[20260105]["bars"]["AAA"]
    b["o"][CLOSE + 6] = b["h"][CLOSE + 6] = 110.0    # opens far above the limit, then falls to it
    r = ch.run(PLAN, [days()], e)["log"][0]
    assert r[4][1] == CLOSE + 6 and r[7] == "19:45"
