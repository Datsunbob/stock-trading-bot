"""BOBBY's rule: every bot is tested on seven years in one go before it trades. The chosen signals and the decision matrix,
with their fixed rules, from October 2019 to now. Two accounts each: idle money in SPY, as the bots run, and idle money in
plain cash, which shows what the trades alone earned after costs. Nothing is learned or chosen here."""
import json
from datetime import date

import numpy as np

from . import portfolio
from .run import clean, family, table
from .study import once_a_day, within


def report(orders, clock, spy5, closes) -> dict:
    first, last = portfolio.bounds(clock, "full")
    flat = spy5 | {"c": np.ones(len(spy5["c"])), "w": np.ones(len(spy5["w"]))}
    curve, index, done = portfolio.account(orders, clock, spy5, closes, first, last)
    alone, _, trades = portfolio.account(orders, clock, flat, closes, first, last)
    year = np.array([date.fromordinal(int(d)).year for d in clock.day[first:last]])
    ends = lambda c: {int(y): float(c[np.flatnonzero(year == y)[-1]]) for y in np.unique(year)}
    start = np.maximum.accumulate(np.insert(alone, 0, 1000.0))
    gains = np.array([t[4] for t in trades])
    d = lambda k: date.fromordinal(int(clock.day[k])).isoformat()
    # without its three best trades: they are taken out and both accounts run again, so another order may use the free place
    best = {(t[0], t[1]) for t in sorted(trades, key=lambda t: -t[4])[:3]}
    fewer = [o for o in orders if (o[2], o[1]) not in best]
    less, less_spy = (portfolio.account(fewer, clock, b, closes, first, last)[0] for b in (flat, spy5))
    drop = lambda c: float((np.insert(c, 0, 1000.0) / np.maximum.accumulate(np.insert(c, 0, 1000.0)) - 1).min())
    if trades:
        a, z = trades[0][1] - first, max(t[2] for t in trades) - first
        own = {"own_bot": float(curve[z] / (curve[a - 1] if a else 1000.0)), "own_spy": float(index[z] / (index[a - 1] if a else 1000.0)), "own_to": d(z + first)}
    else:
        own = {}
    return own | {"no_top3": float(less[-1]), "no_top3_money": float(less_spy[-1]), "top3": sorted((t[4] for t in trades), reverse=True)[:3], "money_drop": drop(curve), "spy_drop": drop(index), "from": d(first), "to": d(last - 1), "first_trade": d(trades[0][1]) if trades else None, "last_trade": d(max(t[1] for t in trades)) if trades else None, "trades": len(trades),
            "alone": float(alone[-1]), "alone_drop": float((np.insert(alone, 0, 1000.0) / start - 1).min()), "alone_years": ends(alone), "average": float(gains.mean()) if len(gains) else None, "won": float((gains > 0).mean()) if len(gains) else None,
            "money": float(curve[-1]), "spy": float(index[-1]), "years": ends(curve), "spy_years": ends(index)}


async def main(root):
    result = json.loads((root / "result.json").read_text())
    x, spy5, closes = table(root)
    clock, first, code = x["clock"], once_a_day(x), {n: c for c, n in enumerate(x["names"])}
    picks, out = {}, {}
    for r in result["signals"]:
        if r["signal"] in result["chosen"]:
            c = code[r["signal"]]
            picks[c] = r
            i = first[(x["fake"][first] == 0) & (x["sig"][first] == c)]
            out[r["signal"]] = report(portfolio.signal_trades(x, within(x, i, "full", r["hold"]), r), clock, spy5, closes)
    picks = {code[s]: picks[code[s]] for s in result["chosen"]}
    out["matrix"] = report(portfolio.matrix_trades(x, picks, lambda c: family(x["names"][c]), lambda i: int(x["origin"][i])), clock, spy5, closes)
    (root / "full.json").write_text(json.dumps(clean(out)))
    for k, v in clean(out).items():
        print("FULL " + json.dumps({k: v}), flush=True)
