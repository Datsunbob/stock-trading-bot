import logging

import numpy as np

from tests.test_extended import TABLE  # noqa: F401  (same made-up market helpers)
from tradebots import fast
from tradebots.lab import costs


def test_sheet_reports_each_bot(tmp_path, monkeypatch, caplog):
    from datetime import date, datetime, timedelta

    from tradebots import market
    from tradebots.config import NY
    rng, t, d = np.random.default_rng(1), [], date(2026, 1, 5)
    while d < date(2026, 6, 1):
        if market.is_session(d):
            a = datetime(d.year, d.month, d.day, 9, 30, tzinfo=NY).timestamp()
            t += [a + 60 * k for k in range(390)]
        d += timedelta(days=1)
    c = 100 * np.exp(np.cumsum(rng.normal(0, .0005, len(t))))
    raw = dict(t=np.array(t), o=c, h=c * 1.0004, l=c * .9996, c=c, v=np.full(len(t), 1e5))
    for s in ("SPY", "NVDA"):
        np.savez(tmp_path / f"{s}.{fast.MINUTE_FILE}.npz", **raw)
    keep = [("NVDA", 1800, fast.LONG_BOOK, fast.RULES[0].id)]
    caplog.set_level(logging.INFO, "lab")
    costs.sheet(tmp_path, {s: 0.0 for s in fast.SYMBOLS}, keep)
    row = caplog.messages[-1].removeprefix("SHEET ").split("|")
    assert row[:2] == ["NVDA", "1800"] and row[-1].startswith("26:") and row[-2] in ("ok", "hold", "early")


def test_quick_when_the_first_day_has_one_candle(tmp_path):
    from datetime import datetime

    from tradebots import falls
    from tradebots.config import NY
    open_ = [datetime(2026, 1, d, 9, 30, tzinfo=NY).timestamp() for d in range(5, 10)]
    t = np.concatenate([[open_[0] + 60 * 380], *(a + 60 * np.arange(390) for a in open_[1:])])
    c = np.full(len(t), 100.0)
    np.savez(tmp_path / "NVDA.npz", t=t, o=c, h=c, l=c, c=c, v=c)
    (_, r), = falls.quick(("NVDA", tmp_path / "NVDA.npz", [(1, 14400, fast.RULES[0].id, fast.LONG_BOOK)], None))
    assert r["years"] == {"2026": 0.0} and not r["hold"]
