import asyncio
import json
import logging

import numpy as np

from tradebots import index_bots
from tradebots.lab import evening


def test_an_order_fills_in_the_evening_only_if_enough_traded():
    assert evening.moved(100, 105, [101, 5e4]) == (101, True)
    assert evening.moved(100, 105, [101, 1e4]) == (105, False)
    assert evening.moved(100, 105, None) == (105, False)
    assert evening.moved(100, 105, [150, 5e5]) == (105, False)


def test_funds_evening_price_replaces_the_next_open(tmp_path, monkeypatch, caplog):
    from datetime import date, timedelta
    d, days = date(2015, 12, 28), []
    while d < date(2026, 12, 31):
        if d.weekday() < 5:
            days.append(d.year * 10000 + d.month * 100 + d.day)
        d += timedelta(days=1)
    n, g = len(days), np.random.default_rng(1)
    raw = {}
    for f in index_bots.FUNDS:
        c = 100 * np.exp(np.cumsum(g.normal(.0003, .01, n)))
        raw[f] = {"date": np.array(days), "c": c, "h": c, "l": c, "o": np.append(100, c[:-1]) * np.exp(g.normal(0, .01, n))}

    async def daily(*a, **k): return raw
    async def prices(path, want): return {(day, f): [raw[f]["c"][days.index(day)], 1e6] for day, fs in want.items() for f in fs}
    async def spread(*a, **k): return {"mean": 1.0}
    monkeypatch.setattr(evening.data, "fetch_daily", daily)
    monkeypatch.setattr(evening, "prices", prices)
    monkeypatch.setattr(evening, "half_spreads", spread)
    caplog.set_level(logging.INFO, "lab")
    asyncio.run(evening.funds(tmp_path, 20261231))
    rows = {r["id"]: r for m in caplog.messages if m.startswith("EVENING {") for r in [json.loads(m[8:])]}
    assert len(rows) == len(index_bots.RULES)
    hold = rows["hold-SPY"]
    assert abs(hold["evening"] - hold["spy"]) < 40  # a held fund gains nothing from the evening
    assert sum(r["evening"] != r["morning"] for r in rows.values()) > 20
