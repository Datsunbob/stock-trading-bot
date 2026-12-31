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
    assert run([1, 0, 0])["hold"]

    assert run([1, 2, 1, 1.9])["early"] and not run([1, 2, 1] + [1.5] * 12 + [2.1, 1, 1.2])["early"]


def test_sp500_exception():
    day = 700000 + 30 * np.arange(20)
    eq = np.array([1, 2, .9] + [1.6] * 17, float)                   # 55% down, 20% under its high a year later
    spy = lambda low, year: (day, np.array([1, 1, low] + [year] * 17, float))
    r = judge(day, eq, spy(.7, .75))                                 # index 30% down, then 25% under
    assert not r["hold"] and r["excepted"] and r["falls"][0]["year"] == -.2 and r["falls"][0]["spy_year"] == -.25
    assert judge(day, eq, spy(.7, .85))["hold"]                      # behind the index after a year
    assert judge(day, eq, spy(.8, .75))["hold"] is False and judge(day, eq, spy(.8, .79))["hold"]
    assert judge(day, eq[:], (day, np.array([1, 1, .76] + [.76] * 17)))["hold"]  # 31 points deeper
    r = judge(day[:8], eq[:8], spy(.7, .75))
    assert r["hold"] and r["early"]                                  # the year is not up
    assert judge(day, np.array([1, 2, .03] + [3.] * 17) * 1.0, spy(.1, .2))["hold"] is False and judge(day, np.array([1, 2, .03] + [.03] * 17), spy(.5, .01))["hold"]
