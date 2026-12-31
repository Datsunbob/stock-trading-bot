"""BOBBY's test limit: a fall of half from the highest value puts a bot on hold, unless it is back at that value within a year."""
import json
from datetime import date

import numpy as np

from . import portfolio
from .run import family, table
from .study import once_a_day, within


def falls(curve, days, limit=0.5) -> list:
    """Every fall of `limit` or more: [high day, day it reached the limit, day it was back at that high or None, deepest fall]."""
    out, top, at, now = [], 1000.0, 0, None
    for i, v in enumerate(curve):
        if v >= top:
            if now:
                out.append([*now[:2], days[i], now[2]])
                now = None
            top, at = v, i
        elif v <= (1 - limit) * top:
            now = now or [days[at], days[i], 0.0]
        if now:
            now[2] = min(now[2], v / top - 1)
    return out + ([[*now[:2], None, now[2]]] if now else [])


async def main(root):
    new = root / "whole"
    result = json.loads((new / "result.json").read_text())
    x, spy5, closes = table(new)
    clock, first, code = x["clock"], once_a_day(x), {n: c for c, n in enumerate(x["names"])}
    a, z = portfolio.bounds(clock, "full")
    days = [date.fromordinal(int(d)) for d in clock.day[a:z]]
    flat = spy5 | {"c": np.ones(len(spy5["c"])), "w": np.ones(len(spy5["w"]))}
    rules, orders = {r["signal"]: r for r in result["signals"]}, {}
    for s in result["chosen"]:
        i = first[(x["fake"][first] == 0) & (x["sig"][first] == code[s])]
        orders[s] = portfolio.signal_trades(x, within(x, i, "full", rules[s]["hold"]), rules[s])
    orders["matrix"] = portfolio.matrix_trades(x, {code[s]: rules[s] for s in result["chosen"]}, lambda c: family(x["names"][c]), lambda i: int(x["origin"][i]))
    for s, o in orders.items():
        for name, base in (("as it runs", spy5), ("trades alone", flat)):
            curve = portfolio.account(o, clock, base, closes, a, z)[0]
            full = np.insert(curve, 0, 1000.0)
            tops = np.maximum.accumulate(full)
            low = int(np.argmin(full / tops - 1))
            back = np.flatnonzero(full[low:] >= tops[low])
            show = lambda n: days[max(n - 1, 0)].isoformat()
            print("FALL " + json.dumps({"bot": s, "run": name, "worst": float((full / tops - 1).min()), "high": show(int(np.argmax(full[:low + 1]))), "low": show(low), "back": show(low + int(back[0])) if len(back) else None, "end": float(curve[-1]),
                                        "half_lost": [[str(d) if d else None for d in f[:3]] + [round(f[3], 4), bool(f[2] and (f[2] - f[1]).days <= 365)] for f in falls(curve, days)]}), flush=True)
