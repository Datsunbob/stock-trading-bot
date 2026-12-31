import numpy as np

from tradebots.falls import judge


def run(eq, step=30):
    return judge(700000 + step * np.arange(len(eq)), np.array(eq, float))


def test_fifty_percent_rule():
    assert not run([1, 2, 1.01, 2.1])["hold"]                      # never reached 50%
    r = run([1, 2, 1, .9, 2, 3])
    assert not r["hold"] and r["falls"][0]["days"] == 60            # back at the high in time
    assert run([1, 2, 1] + [1.5] * 12 + [2.1])["hold"]             # 390 days
    assert not run([1, 2, 1] + [1.5] * 11 + [2.1])["hold"]         # 360 days
    r = run([1, 2, 1, 1.9])
    assert r["hold"] and r["early"]                                  # not back yet, still within the year
    assert run([1, 2, 1] + [1.5] * 20)["hold"] and not run([1, 2, 1] + [1.5] * 20)["early"]
    assert run([1, 0, 0])["hold"] and not run([1, 0, 0])["early"]

    assert run([1, 2, 1, 1.9])["early"] and not run([1, 2, 1] + [1.5] * 12 + [2.1, 1, 1.2])["early"]


def test_sp500_exception():
    day = 700000 + 30 * np.arange(20)
    eq = np.array([1, 2, .9] + [1.6] * 17, float)                   # 55% down, 20% under its high a year later
    spy = lambda low, year: (day, np.array([1, 1, low] + [year] * 17, float))
    r = judge(day, eq, spy(.7, .75))                                 # index 30% down, then 25% under
    assert not r["hold"] and r["excepted"] and r["falls"][0]["year"] == -.2 and r["falls"][0]["spy_year"] == -.25
    assert judge(day, eq, spy(.7, .85))["hold"]                      # behind the index after a year
    assert judge(day, eq, spy(.8, .75))["hold"] and not judge(day, eq, spy(.75, .75))["hold"]  # only the drop up to the low point counts
    assert judge(day, eq, spy(.76, .7))["hold"]                       # 31 points deeper
    r = judge(day[:8], eq[:8], spy(.7, .75))
    assert r["hold"] and r["early"]                                  # the year is not up
    assert judge(day, np.array([1, 2, .03] + [3.] * 17), spy(.1, .2))["hold"] and not judge(day, np.array([1, 2, .05] + [3.] * 17), spy(.1, .2))["hold"] and judge(day, np.array([1, 2, .03] + [.03] * 17), spy(.5, .01))["hold"]


def test_a_bot_is_judged_when_its_year_is_up(tmp_path):
    from types import SimpleNamespace

    from tradebots import falls
    from tradebots.trader import Store
    s = SimpleNamespace(store=Store(tmp_path / "x.db"))
    early, late, fine = run([1, 2, 1, 1.9]), run([1, 2, 1] + [1.5] * 20), run([1, 2, 3])
    assert falls.save(s, {"daily:1": early, "daily:2": late, "daily:3": early}) == []
    assert falls.save(s, {"daily:1": late, "daily:2": late, "daily:3": fine}) == ["daily:1"]


def test_by_year():
    from tradebots.falls import by_year
    from datetime import date
    day = [date(2024, 12, 30).toordinal(), date(2024, 12, 31).toordinal(), date(2025, 6, 1).toordinal(), date(2025, 12, 31).toordinal(), date(2026, 3, 1).toordinal()]
    assert by_year(day, np.array([1, 1.1, 5, 2.2, 1.1])) == {"2024": 10.0, "2025": 100.0, "2026": -50.0}
