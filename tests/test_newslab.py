"""Made-up markets with a known answer: the study must find a planted signal and nothing in noise."""
from datetime import date, datetime

import numpy as np
import pytest

from tradebots.config import NY
from tradebots.newslab import portfolio, sec, study


def market(days=1700, stocks=12, seed=0):
    g = np.random.default_rng(seed)
    dates, d = [], date(2019, 9, 2).toordinal()
    while len(dates) < days:
        if date.fromordinal(d).weekday() < 5:
            dates.append(d)
        d += 1
    clock = study.Clock.build(np.array(dates))
    slots = np.concatenate([np.arange(o, c) for o, c in zip(clock.open, clock.close)])
    m = g.normal(0, 0.0007, len(slots))
    return clock, slots, m, [m + g.normal(0, 0.0015, len(slots)) for _ in range(stocks)], g


def bars(slots, r, clock):
    c = 50 * np.exp(np.cumsum(r))
    end = np.searchsorted(slots, clock.close) - 1
    x = {"day": clock.day, "raw": np.full(len(end), 50.0), "dollars": np.full(len(end), 1e8), "c": c[end], "o": c[end], "h": c[end], "l": c[end]}
    return {"t": slots, "c": c, "w": c, "v": np.ones(len(c))}, x


@pytest.fixture(scope="module")
def world():
    clock, slots, m, rs, g = market()
    events = []
    for s, r in enumerate(rs):
        for n in range(150):
            i = int(g.integers(40_000, len(slots) - 5000)) if n % 5 else int(g.integers(3000, 40_000))
            r[i + 2:i + 80] += 0.0004  # +3% over the session after the news
            events.append((slots[i] * 300 + 10, s, 0))
            j = int(g.integers(3000, len(slots) - 5000))
            events.append((slots[j] * 300 + 10, s, 1))
    spy5, spy = bars(slots, m, clock)
    spy = study.prepare(spy, spy)
    parts, day = [], {}
    for s, r in enumerate(rs):
        b, x = bars(slots, r, clock)
        x = study.prepare(x, spy)
        day[s] = x["c"]
        e = [v for v in events if v[1] == s]
        for fake in (0, 1):
            t = np.array([v[0] for v in e], float) + fake * 21 * 86400
            out = study.measure(t, b, spy5, clock, x, spy)
            keep = out.pop("good")
            parts.append({k: v[keep] for k, v in out.items()} | {"sig": np.array([v[2] for v in e])[keep], "sym": np.full(keep.sum(), s), "t": t[keep], "fake": np.full(keep.sum(), fake)})
    x = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} | {"names": ["planted", "noise"], "symbols": list(range(len(rs))), "clock": clock}
    return x, spy5, lambda s, k: day[s][k]


def test_finds_planted_signal_not_noise(world):
    x, spy5, closes = world
    out = portfolio.evaluate(x, spy5, closes, lambda c: c, lambda i: i, least=2)
    a, b = out["signals"]
    assert a["sign"] == 1 and a["mode"] == "fixed" and a["select"]["net"] > 0.01 and a["select"]["money"] > a["select"]["spy"] and a["qualifies"]
    # the planted rises lift random days too, so the noise signal is judged against random times
    assert not b["beats_random"] and not b["qualifies"]
    assert a["weight"] > 0.8
    pace = study.speed(x, np.flatnonzero((x["sig"] == 0) & (x["fake"] == 0)), "fixed", 1)
    assert 60 < pace["half_minutes"] < 330 and pace["early_share"] < 0.2


def test_every_worthy_signal_is_chosen_and_near_misses_only_fill_up(world):
    x, spy5, closes = world
    pick = lambda least: portfolio.evaluate(x, spy5, closes, lambda c: c, lambda i: i, least=least)["chosen"]
    assert pick(0) == ["planted"] and pick(2) == ["planted", "noise"]


def test_entry_is_never_before_the_news_or_in_the_first_five_minutes(world):
    x, *_ = world
    clock = x["clock"]
    assert (x["entry"] * 300 >= x["t"]).all() and (x["entry"] > clock.open[x["k"]]).all() and (x["entry"] < clock.close[x["k"]]).all()


def test_account_without_trades_is_the_index(world):
    x, spy5, closes = world
    curve, index, done = portfolio.account([], x["clock"], spy5, closes, 100, 300)
    assert np.allclose(curve, index) and not done


def test_short_earns_when_the_stock_falls():
    clock, slots, m, _, _ = market(60, 1)
    spy5, _ = bars(slots, m * 0, clock)
    fall = lambda s, k: 100.0 if k < 20 else 90.0
    curve, index, done = portfolio.account([(int(clock.open[15]) + 3, 15, "A", -1, 10, 100.0)], clock, spy5, fall, 10, 40)
    assert done[0][3] == -1 and 1018 < curve[-1] < 1020 and abs(index[-1] - 1000) < 1e-6


def test_matrix_needs_two_independent_voices():
    x = {"fake": np.zeros(3, int), "sig": np.array([0, 1, 0]), "sym": np.array([5, 5, 6]), "t": np.array([0.0, 3600, 0]), "react": np.ones(3), "k": np.array([3, 3, 3]), "stale": np.zeros(3, bool), "entry": np.array([10, 20, 10]), "price": np.ones(3)}
    rule = {"sign": 1, "mode": "fixed", "hold": 3, "weight": 0.5}
    go = lambda rules, fam=lambda c: c, org=lambda i: i: portfolio.matrix_trades(x, rules, fam, org)
    assert go({0: rule, 1: rule}) == [(20, 3, 5, 1, portfolio.MATRIX_HOLD, 1.0)]
    assert not go({0: rule, 1: rule | {"sign": -1}})           # they disagree
    assert not go({0: rule, 1: rule}, fam=lambda c: "sec")      # one source speaking twice
    assert not go({0: rule, 1: rule}, org=lambda i: "story")    # one story told twice


def test_cluster_counts_from_the_second_buyer():
    day = 86400
    assert sec.clusters([[0, "A", "insider_buy"], [2 * day, "A", "insider_buy"], [2 * day, "B", "insider_buy"], [30 * day, "A", "insider_buy"]]) == [[2 * day, "A", "insider_cluster"]]
    assert sec.label("8-K", "2.02,9.01") == ["8k_results"] and sec.insider_labels([600_000, 0, True, False]) == ["insider_buy", "insider_buy_big"]


def test_yekutieli_keeps_only_strong_results():
    assert study.benjamini_yekutieli([0.0001, 0.04, 0.5, 0.9]).tolist() == [True, False, False, False]


def test_headlines_find_the_right_company_and_kind():
    from tradebots.newslab import press
    names = {"AAPL": "Apple Inc. Common Stock", "TGT": "Target Corporation", "PFE": "Pfizer Inc.", "BA": "Boeing Company (The)", "ACAD": "ACADIA Pharmaceuticals Inc. Common Stock", "ACHC": "Acadia Healthcare Company, Inc."}
    index = press.company_index(names)
    find = lambda t: press.companies(t, index, names)
    assert find("Pfizer's vaccine wins FDA approval") == ["PFE"] and find("Analysts raise their target on oil") == []
    assert find("Acadia Healthcare Reports Second Quarter Results") == ["ACHC"] and find("ACADIA Pharmaceuticals (NASDAQ: ACAD) slides") == ["ACAD"]
    assert press.kind("Boeing downgraded to Hold at Jefferies") == "downgrade" and press.kind("Acme Reports Third Quarter 2024 Results") == "results"
    assert find("Volatility before earnings at Pfizer - Boeing (NYSE:BA)") == ["BA"] and press.kind("Acme to Report Third Quarter Results on May 2") == "results_date"
    assert press._PAGE.search("GME Stock Price | GameStop Corp. Stock Quote") and not press._PAGE.search("GameStop stock jumps 40% on earnings")
    assert press.kind("Acme Prices $200 Million Public Offering") == "offering" and press.kind("XYZ Deadline Alert: class action") == "lawyer_ad"


def test_halts_are_read_at_the_resumption():
    from tradebots.newslab import halts
    x = "<rss><item><ndaq:IssueSymbol>ABC</ndaq:IssueSymbol><ndaq:ReasonCode>T3</ndaq:ReasonCode><ndaq:ResumptionDate>12/02/2026</ndaq:ResumptionDate><ndaq:ResumptionTradeTime>08:20:00 .000</ndaq:ResumptionTradeTime></item></rss>"
    (t, s, name, _), = halts.read(x)
    assert s == "ABC" and name == "exchange: news_halt" and datetime.fromtimestamp(t, NY).hour == 8


def test_votes_and_disagreement():
    e = lambda fam, side, w=0.1, org=None, stale=False: {"side": side, "stale": stale, "w": w, "family": fam, "origin": org or fam}
    assert portfolio.agree([e("company", 1), e("insiders", 1)]) > 0
    assert portfolio.agree([e("company", -1), e("insiders", -1)]) < 0
    assert not portfolio.agree([e("company", 1), e("company", 1, org="other")])             # one family is one voice
    assert not portfolio.agree([e("company", 1), e("press", 1, org="company")])             # one story told twice
    assert not portfolio.agree([e("company", 1), e("insiders", 1, stale=True)])
    assert portfolio.agree([e("company", 1), e("insiders", 1), e("press", -1)]) > 0         # twice the weight wins
    assert not portfolio.agree([e("company", 1), e("insiders", 1), e("press", -1, w=0.15)])
    assert abs(sum(portfolio.votes([0.8, 0.2, 0, 0])) - 1) < 1e-9


def test_a_ruined_short_account_stays_at_zero():
    clock, slots, m, _, _ = market(days=60, stocks=0)
    spy5, _ = bars(slots, m * 0, clock)
    trades = [(int(clock.open[10]) + 1, 10, s, -1, 5, 10.0) for s in range(5)]
    curve, index, done = portfolio.account(trades, clock, spy5, lambda s, k: 10.0 if k < 12 else 100.0, 5, 40)
    assert len(curve) == len(index) == 35 and curve[-1] == 0 and curve[6] > 990
    assert portfolio.excess_low(curve, index)[2] == 1.0


def test_every_signal_test_ranks_the_planted_one_first(world, monkeypatch):
    from tradebots.newslab import every
    x, spy5, closes = world
    x = x | {"react": np.where(x["react"] == 0, 1e-6, x["react"])}
    clock = x["clock"]
    a, z = portfolio.bounds(clock, "full")
    monkeypatch.setattr(every, "ROUNDS", 6)
    every.G.update(x=x, spy=spy5, closes=closes, clock=clock, a=a, z=z, first=study.once_a_day(x), flat=spy5 | {"c": np.ones(len(spy5["c"])), "w": np.ones(len(spy5["w"]))},
                   days=[date.fromordinal(int(d)) for d in clock.day[a:z]], late=int(np.searchsorted(clock.day, date(2023, 1, 1).toordinal())))
    rows = [every.one({"signal": n, "code": c, "mode": "fixed", "sign": 1, "hold": 1}) for c, n in enumerate(x["names"])]
    assert rows[0][1]["fails"] == [] and rows[0][1]["beats_random"] == 1
    # these made-up stocks all rise, so the empty signal can pass too: that is why random rounds are counted beside the real ones
    assert rows[0][1]["alone"] > 2 * rows[1][1]["alone"] and len(rows[1][2]) == 6
