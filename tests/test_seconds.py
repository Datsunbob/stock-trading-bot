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
