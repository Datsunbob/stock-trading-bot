"""The 40 stock portfolios against BOBBY's 50% rule and its S&P 500 exception, over 2020 to now. Daily values after costs."""
import json
import logging
from datetime import date

import numpy as np

from .. import falls
from . import round1 as r1, run

log = logging.getLogger("lab")


def check(raw, filings, variants) -> dict:
    d, first = run.load(raw, filings)
    dates, spy, cache, out = np.asarray(d["dates"]), d["pc"][:, r1.SPY], {}, {}
    day = np.array([date(int(x) // 10000, int(x) // 100 % 100, int(x) % 100).toordinal() for x in dates])
    a = int(np.searchsorted(dates, 20200101)) - 1
    for v in variants:
        eq = run.curve(v, d, first, cache=cache)[0]
        out[v.id] = r = falls.judge(day[a:], eq[a:], (day, np.asarray(spy, float)))
        log.info("PFALL %s", json.dumps({"id": v.id, "name": v.name} | r))
    return out
