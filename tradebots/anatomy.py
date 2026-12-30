"""Where the catalyst trades make and lose money: exits, time of day, stop size, costs, and what the price did next."""
from collections import defaultdict

import numpy as np

from . import catalyst as cat

PLANS = [p.id for p in cat.PLANS if p.entry == "both" and p.catalyst == "any" and p.size == 1.0]


def _mean(x) -> dict:
    x = np.array(x, float)
    return {"n": len(x), "mean": round(float(x.mean()), 4) if len(x) else None, "error": round(float(x.std(ddof=1) / len(x) ** .5), 4) if len(x) > 1 else None, "up": round(float((x > 0).mean()), 3) if len(x) else None}


def _slot(i):
    return "9:45 to 10:30" if i < 12 else "10:30 to 12:00" if i < 30 else "12:00 to 2:30"


def dissect(days: list, seeds=5) -> dict:
    """The real trades, beside the same exits, stops and stocks with random entry times."""
    setups = {d["day"]: d["setups"] for d in days}
    out, chance = _split(days, setups), defaultdict(list)
    for seed in range(seeds):
        for r in _split(days, cat.random_entries(days, setups, seed), after=False)["trades"]:
            chance[r["by"], r["value"], r["side"]].append((r["n"], r["mean"]))
    size = {s: sum(r["n"] for r in out["trades"] if r["by"] == "all" and r["side"] == s) for s in ("net", "gross")}
    luck = {s: sum(n for n, _ in chance["all", "all", s]) for s in size}
    for r in out["trades"]:
        x = chance.get((r["by"], r["value"], r["side"]), [])
        total = sum(n for n, _ in x)
        # an exit only says something together with how often it happens, hence each one's share of the average trade
        r |= {"adds": round(r["n"] * r["mean"] / size[r["side"]], 4), "random_adds": round(sum(n * m for n, m in x) / luck[r["side"]], 4) if luck[r["side"]] else None}
        if r["by"] == "time":  # random entries come later in the day than the signal, so this split would not be fair
            continue
        r |= {"random_n": round(total / seeds), "random_mean": round(sum(n * m for n, m in x) / total, 4) if total else None, "random_low": min((m for _, m in x), default=None), "random_high": max((m for _, m in x), default=None)}
    return out


def _split(days: list, setups: dict, after=True) -> dict:
    """R is the result in units of the amount risked. `gross` leaves out costs. Accounts are topped up daily, so all years count."""
    group, moves = defaultdict(list), after
    busy, total = 0.0, 0.0
    lengths = {d["day"]: d["n"] for d in days}
    for p in PLANS:
        for s, qty, entry, _, opened, closed, pnl, reason, why, r in cat.run(cat.BY_ID[p], days, setups, refill=True)["log"]:
            cost = 2 * cat.COST * entry * qty
            gross = r + (r * cost / pnl if abs(pnl) > 1e-9 else 0)
            plan = cat.BY_ID[p]
            for k in (("all", "all"), ("exit", reason), ("time", _slot(opened[1])), ("stop", plan.stop), ("half", f"{plan.target:g}R"), ("overnight", str(plan.hold)), ("held", "same day" if opened[0] == closed[0] else "overnight")):
                group[(*k, "net")].append(r)
                group[(*k, "gross")].append(gross)
            busy += (closed[1] - opened[1] if opened[0] == closed[0] else lengths[opened[0]] - opened[1]) * qty * entry / cat.CASH
        total += sum(lengths.values())
    after = defaultdict(list)
    for d in days if moves else []:
        seen = set()
        for x in d["setups"]:
            b, i = d["bars"][x.symbol], x.bar + 1
            if x.symbol in seen or i >= d["n"] - 1 or b["v"][i] <= 0:
                continue
            seen.add(x.symbol)
            price, risk = b["o"][i], (b["o"][i] - x.stops["vwap"]) / b["o"][i]
            for label, j in (("15 min", i + 2), ("30 min", i + 5), ("1 hour", i + 11), ("2 hours", i + 23), ("close", d["n"] - 1)):
                after["after", label].append(1e4 * (b["c"][min(j, d["n"] - 1)] / price - 1))
            to_close = 1e4 * (b["c"][-1] / price - 1)
            after["gap", "up 4% or more" if b["o"][0] / b["prev"] > 1.04 else "up under 4%" if b["o"][0] > b["prev"] else "down"].append(to_close) if "prev" in b else None
            after["volume", "5x or more" if x.rel_volume >= 5 else "3x to 5x" if x.rel_volume >= 3 else "2x to 3x"].append(to_close)
            after["entry", x.entry].append(to_close)
            after["VWAP stop distance", "under 1%" if risk < .01 else "1% to 2%" if risk < .02 else "over 2%"].append(to_close)
            after["best price before the close", "all"].append(1e4 * (b["h"][i:].max() / price - 1))
            after["worst price before the close", "all"].append(1e4 * (b["l"][i:].min() / price - 1))
    return {"trades": [{"by": k[0], "value": k[1], "side": k[2]} | _mean(x) for k, x in group.items()], "after_basis_points": [{"by": k[0], "value": k[1]} | _mean(x) for k, x in after.items()], "share_of_money_at_work": round(busy / total, 4)}
