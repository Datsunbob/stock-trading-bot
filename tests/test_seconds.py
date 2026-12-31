from datetime import date

import numpy as np

from tradebots import fast
from tradebots.lab import seconds


def rows(day, price):
    return [(f"{day}T{h:02d}:{m:02d}:{s:02d}.5Z", price + (h * 60 + m) / 1000, 10) for h in range(14, 20) for m in range(0, 60, 7) for s in (1, 2, 40)]


def test_months_cover_every_day_once():
    m = list(seconds.months(date(2021, 2, 10)))
    assert m[0] == (date(2020, 7, 1), date(2020, 7, 31)) and m[-1] == (date(2021, 2, 1), date(2021, 2, 10)) and len(m) == 8


def test_split_days_are_rescaled_before_they_are_joined(tmp_path):
    b = seconds.bars(sorted(rows("2020-08-28", 400.0) + rows("2020-08-31", 100.0) + [("2020-08-31T15:00:03Z", 900.0, 1)]))
    np.savez(tmp_path / "AAPL.202008.npz", **b)
    d = lambda x: date.fromisoformat(x).toordinal() - 719163
    path, days, dropped, jump = seconds.join(tmp_path, "AAPL", {d("2020-08-28"): .25, d("2020-08-31"): 1.0}, {d("2020-08-28"): 400.0, d("2020-08-31"): 100.0})
    with np.load(path) as z:
        assert days == 2 and dropped == 1 and jump < .05 and z["h"].max() < 102
    assert (np.diff(b["t"]) > 0).all()


def test_long_second_histories_split_by_year():
    assert "len(days) < 250" in open(fast.__file__).read()


def test_archived_headlines_get_the_reading_delay(tmp_path):
    import gzip

    from tradebots.lab import old_news
    with gzip.open(tmp_path / "h.gz", "wt") as f:
        f.write("first_seen_utc\tsymbol\tsource\tkind\theadline\n2021-03-02T12:00:00Z\tPFE\twire\tother\tFDA approves Pfizer drug\n")
    (ts, s, title), = old_news.parse(tmp_path / "h.gz")
    assert s == "PFE" and title.startswith("FDA") and ts == 1614686400 + old_news.LATENCY


def test_half_spread_weights_quotes_by_time():
    from tradebots.lab.costs import half_spread
    q = lambda t, b, a: {"t": f"2026-03-10T14:00:{t}Z", "bp": b, "ap": a, "bs": 1, "as": 1}
    x = half_spread([q("00.000000000", 99.99, 100.01), q("00.900000000", 99.9, 100.1), q("01.000000000", 0, 5)], 1773151200, 1773151260)
    assert 1 < x < 10


def test_extra_cost_lowers_every_result(tmp_path):
    r = np.random.default_rng(3)
    n = 390 * 60
    day = np.repeat(np.arange(60), 390)
    base = 1772461800  # 2026-03-02 9:30 New York
    t = base + day * 86400.0 + np.tile(np.arange(390), 60) * 60
    c = 100 * np.exp(np.cumsum(r.normal(0, .001, n)))
    o = np.r_[100, c[:-1]]
    for s in ("SPY", "NVDA"):
        np.savez(tmp_path / f"{s}.m.npz", t=t, o=o, h=np.maximum(o, c) * 1.0003, l=np.minimum(o, c) * .9997, c=c, v=np.full(n, 1e4))
    a, b = (fast.judge(fast.test_symbol(("NVDA", tmp_path / "NVDA.m.npz", [300], None, x))) for x in (None, .0002))
    busy = a.prior_trades > 20
    assert busy.any() and (b.prior_ret[busy] < a.prior_ret[busy]).mean() > .95


def test_a_harsher_payout_only_changes_stocks_that_stopped_trading():
    from tradebots.lab.portfolio import prepare
    c = np.array([[10., 10.], [11., 11.], [12., np.nan], [13., np.nan]])
    x = prepare({"o": c.copy(), "c": c.copy()}, failed=0.0, ended=.8)
    assert x["pc"][:, 0].tolist() == [10, 11, 12, 13] and np.allclose(x["pc"][2:, 1], 8.8) and np.allclose(x["po"][2:, 1], 8.8)
    assert np.allclose(prepare({"o": c.copy(), "c": c.copy()})["pc"][2:, 1], 11)


def test_quote_sessions_are_full_days_from_every_year():
    from datetime import date

    from tradebots.lab.costs import sessions
    days = [date(2020, 1, 2).toordinal() - 719163 + i for i in range(1000) if (date(2020, 1, 2).toordinal() + i) % 7 not in (0, 6)]
    x = sessions(np.repeat(days, 390))
    assert {d.year for d in x} == {2020, 2021, 2022} and x[0] == date(2020, 3, 10) and len(x) == 7
