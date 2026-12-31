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
    assert r["hold"] and r["open"]                                  # not back yet, still within the year
    assert run([1, 2, 1] + [1.5] * 20)["hold"] and not run([1, 2, 1] + [1.5] * 20)["open"]
    assert run([1, 0, 0])["hold"]
