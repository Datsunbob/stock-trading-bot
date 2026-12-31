from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from tradebots import fast, market
from tradebots.config import NY
from tradebots.lab import extended as ex


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Sixty sessions of minute bars from 4:00 to 20:00. A stock that jumps 3% at 16:10 and keeps rising 1% by the open."""
    folder, g, days, d = tmp_path_factory.mktemp("x"), np.random.default_rng(1), [], datetime(2026, 1, 2).date()
    while len(days) < 120:
        if market.is_session(d) and d not in market.HALF_DAYS:
            days.append(d)
        d = market.next_open(market.hours(d)[1]).date() if market.is_session(d) else d + pd.Timedelta(days=1)
    for s in ("SPY", "NVDA"):
        t = np.concatenate([datetime(d.year, d.month, d.day, 4, tzinfo=NY).timestamp() + 60 * np.arange(960) for d in days])
        c = 100 * np.exp(np.cumsum(g.normal(0, 2e-4, len(t))))
        o = np.append(c[0], c[:-1])
        np.savez(folder / f"{s}.npz", t=t, o=o, h=np.maximum(o, c) * 1.0001, l=np.minimum(o, c) * .9999, c=c, v=np.full(len(t), 5000.0))
    return folder


TABLE = np.array(ex.TIMES[:8] + [1, 60, 380] + ex.TIMES[8:], float), np.array([.002] * 8 + [.0003, .0001, .0001] + [.001] * 8)


def test_cost_by_time():
    assert ex.cost_at(TABLE, np.array([-60, 0, 7200, 23399, 23400, 30000])).tolist() == [.002, .0003, .0001, .0001, .001, .001]


def test_orders(world):
    with np.load(world / "NVDA.npz") as z:
        raw = {k: z[k] for k in z.files}
    day = raw["t"][330]                                             # 9:30 of the first day
    start = day + 60 * np.array([-300, -60, 0, 400, 460, 625])
    price, ok, regular, when = ex.orders(raw, start)
    assert ok.tolist() == [True, True, True, True, True, False] and regular.tolist() == [False, False, True, False, False, False]
    at = lambda m: raw["o"][330 + m]
    assert price[:5].tolist() == [at(-283), at(-59), at(0), at(401), at(477)]  # after a minute with enough money in it, and 16 minutes later while no live price exists
    assert when[4] == 477 * 60
    raw["v"] = raw["v"] * 0 + 1
    assert ex.orders(raw, start)[1].tolist() == [False, False, True, False, False, False]  # too little money changes hands


def test_symbol(world):
    rows = pd.DataFrame(ex.test_symbol(("NVDA", world, TABLE)), columns=ex.COLUMNS)
    assert len(rows) == 2 * 5 * 50 * 2 and set(rows.hours) == {"regular", "extended"}
    assert (rows.prior_trades + rows.recent_trades).sum() > 1000 and rows.pnl.between(-1000, 3000).all()


def test_nights(world, monkeypatch, caplog):
    monkeypatch.setattr(fast, "SYMBOLS", ["SPY", "NVDA"])
    out, trades, held = ex.nights(world, {"SPY": TABLE, "NVDA": TABLE})
    x = out["premium", 390, 0.0]["NVDA"]
    with np.load(world / "NVDA.npz") as z:
        o = z["o"]
    want = o[960 + 330] * (1 - .0003) / (o[330 + 391] * (1 + .001))  # bought 16:01, sold 9:30
    assert x.iloc[0] == pytest.approx(want) and trades["premium", 390, 0.0].sum() == 2 * 119
    with caplog.at_level("INFO", "lab"):
        ex.show_nights(world, {"SPY": TABLE, "NVDA": TABLE})
    assert caplog.text.count("EXT night") == 10
