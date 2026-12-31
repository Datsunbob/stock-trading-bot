"""The full-length record of every stock portfolio that trades on paper, 2020 to now and 2017 to now, after costs.

BOBBY's rule since 2026-12-30: no bot without a 7-year test. The rounds chose on 2020 to 2023 only, so for all but the
candidate these are the first results on the other years. Nothing is picked or changed from them."""
import json
import logging

import numpy as np

from . import round1 as r1, run

log = logging.getLogger("lab")


def record(d, filings, variants) -> list:
    d, first = run.load(d, filings)
    dates, spy, n = np.asarray(d["dates"]), d["pc"][:, r1.SPY], len(d["dates"])
    spans = {"seven": (int(np.searchsorted(dates, 20200101)), n), "all": (first, n), "this_year": (int(np.searchsorted(dates, 20260101)), n)}
    out, cache = [], {}
    for v in variants:
        eq, hard = run.curve(v, d, first, cache=cache)[0], run.curve(v, d, first, double=2.0, cache=cache)[0]
        row = {"id": v.id, "name": v.name}
        for k, (a, z) in spans.items():
            p = eq[a - 1:z] / eq[a - 1]
            row[k] = {"pnl": round(1000 * float(p[-1] - 1), 1), "double_cost_pnl": round(1000 * float(hard[z - 1] / hard[a - 1] - 1), 1), "drop": round(float((1 - p / np.maximum.accumulate(p)).max()), 3), "spy_pnl": round(1000 * float(spy[z - 1] / spy[a - 1] - 1), 1), "years": round((z - a) / 252, 1)}
        out.append(row)
    for row in out:
        log.info("FULL %s", json.dumps(row))
    return out
