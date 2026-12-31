"""The full-length record of every stock portfolio that trades on paper, 2020 to now and 2017 to now, after costs.

BOBBY's rule since 2026-12-30: no bot without a 7-year test. The rounds chose on 2020 to 2023 only, so for all but the
candidate these are the first results on the other years. Nothing is picked or changed from them."""
import json
import logging

import numpy as np

from . import round1 as r1, run

log = logging.getLogger("lab")


def record(d, filings, variants, tag="FULL", **fate) -> list:
    d, first = run.load(d, filings, **fate)
    dates, spy, n = np.asarray(d["dates"]), d["pc"][:, r1.SPY], len(d["dates"])
    spans = {"seven": (int(np.searchsorted(dates, 20200101)), n), "all": (first, n), "this_year": (int(np.searchsorted(dates, 20260101)), n)} | {k: (int(np.searchsorted(dates, a)), int(np.searchsorted(dates, z))) for k, (a, z) in run.BLOCKS.items()}
    out, cache = [], {}
    for v in variants:
        eq, hard = run.curve(v, d, first, cache=cache)[0], run.curve(v, d, first, double=2.0, cache=cache)[0]
        row = {"id": v.id, "name": v.name}
        for k, (a, z) in spans.items():
            p = eq[a - 1:z] / eq[a - 1]
            row[k] = {"pnl": round(1000 * float(p[-1] - 1), 1), "double_cost_pnl": round(1000 * float(hard[z - 1] / hard[a - 1] - 1), 1), "drop": round(float((1 - p / np.maximum.accumulate(p)).max()), 3), "spy_pnl": round(1000 * float(spy[z - 1] / spy[a - 1] - 1), 1), "years": round((z - a) / 252, 1)}
        out.append(row)
    for row in out:
        log.info("%s %s", tag, json.dumps(row))
    return out


def exits(raw, filings, variants):
    """How much the results lean on what a holder got when a stock stopped trading, which our prices do not show.
    Harsh: a collapsed stock pays nothing and every other one 20% less than its last close."""
    normal, harsh = record(raw, filings, variants, "NORMAL"), record(raw, filings, variants, "HARSH", failed=1e-6, ended=.8)
    d, first = run.load(raw, filings)
    n, last = len(d["dates"]), d["last"]
    for v, a, b in zip(variants, normal, harsh):
        when, idx, w = run.held(v, d, first)
        ends = np.append(when[1:] + 1, n - 1)
        gone = {(int(j), int(k)): float(p) for k, (i, x, e) in enumerate(zip(idx, w, ends)) for j, p in zip(i, x) if j >= 0 and p > 0 and last[j] < e and last[j] < n - 1}
        size = sorted(((str(d["ids"][j]), round(p, 3)) for (j, _), p in gone.items()), key=lambda x: -x[1])
        log.info("EXITS %s", json.dumps({"id": v.id, "ended_while_held": len(gone), "of": int((w > 0).sum()), "weight": round(sum(gone.values()), 2), "largest": size[:6], **{k: [a[k]["pnl"], b[k]["pnl"], a[k]["spy_pnl"]] for k in ("seven", "all")}}))
