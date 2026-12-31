"""The seven-year profit test on every signal with enough events, not only the ten chosen ones. Each keeps the rule it learned
on 2019-2022. The pass rules below were fixed with ChatGPT before any result was seen:
 1 ends above $1,000 after costs with idle money in cash
 2 no fall of half from its high that is not made good within a year (as the bot runs, with idle money in SPY)
 3 beats the middle one of 200 versions that trade the same kinds of stocks at random times, as many a year
 4 still above $1,000 when its three best trades earn nothing
 5 a fresh $1,000 from January 2023, after the learning years, makes money on at least 30 trades
 6 at least 100 trades
 7 one bot per group of signals that hold the same stocks on the same days; the one with the most events stands for the group,
   and a signal that shares half its stock-days with a running bot is left out
The random versions go through the same rules, in 200 rounds of all signals, which shows how many would pass by luck."""
import asyncio
import json
import multiprocessing
from datetime import date

import numpy as np

from . import portfolio
from .falls import falls
from .full import report
from .run import clean, table
from .study import once_a_day, within

ROUNDS = 200
G = {}


def recovered(curve):
    """True, False, or None when a fall of half is less than a year old and still open."""
    for _, hit, back, _ in falls(curve, G["days"]):
        if (back or G["days"][-1]).toordinal() - hit.toordinal() > 365:
            return False
        if back is None:
            return None
    return True


def score(orders):
    clock, closes, a, z = G["clock"], G["closes"], G["a"], G["z"]
    alone, _, t = portfolio.account(orders, clock, G["flat"], closes, a, z)
    money, _, _ = portfolio.account(orders, clock, G["spy"], closes, a, z)
    late, _, t2 = portfolio.account(orders, clock, G["flat"], closes, G["late"], z)
    best = sorted((v[4] for v in t), reverse=True)[:3]
    top = np.maximum.accumulate(np.insert(alone, 0, 1000.0))
    return {"alone": float(alone[-1]), "alone_drop": float((np.insert(alone, 0, 1000.0) / top - 1).min()), "money": float(money[-1]),
            "no_top3": float(alone[-1] / np.prod([1 + portfolio.SHARE * max(g, 0) for g in best])), "since_2023": float(late[-1]), "late_trades": len(t2),
            "trades": len(t), "recovered": recovered(money)}


def fails(v, middle):
    return [n for n, ok in ((1, v["alone"] > 1000), (2, v["recovered"] is True), (3, v["alone"] > middle), (4, v["no_top3"] > 1000), (5, v["since_2023"] > 1000 and v["late_trades"] >= 30), (6, v["trades"] >= 100)) if not ok]


def one(r):
    x, first = G["x"], G["first"]
    mine = x["sig"][first] == r["code"]
    i = within(x, first[(x["fake"][first] == 0) & mine], "full", r["hold"])
    pool = within(x, first[(x["fake"][first] > 0) & mine], "full", r["hold"])
    year = lambda j: np.array([date.fromordinal(int(d)).year for d in x["day_no"][j]])
    ours, theirs, sims = year(i), year(pool), []
    for n in range(ROUNDS):
        rng = np.random.default_rng([n, r["code"]])
        pick = [rng.choice(np.flatnonzero(theirs == y), min(int((ours == y).sum()), int((theirs == y).sum())), replace=False) for y in np.unique(ours)]
        sims.append(score(portfolio.signal_trades(x, pool[np.sort(np.concatenate(pick).astype(int))], r)))
    orders = portfolio.signal_trades(x, i, r)
    middle = float(np.median([s["alone"] for s in sims]))
    real = score(orders)
    full = report(orders, G["clock"], G["spy"], G["closes"])
    row = {"rule": [r["mode"], r["sign"], r["hold"]], "events": len(i)} | real | {"spy": full["spy"], "alone_years": full["alone_years"], "first_trade": full["first_trade"], "last_trade": full["last_trade"], "own_bot": full["own_bot"], "own_spy": full["own_spy"],
           "random_middle": middle, "beats_random": float(np.mean([real["alone"] > s["alone"] for s in sims])), "fails": fails(real, middle)}
    return r["signal"], row, [not fails(s, middle) for s in sims]


def work(root):
    new = root / "whole"
    result = json.loads((new / "result.json").read_text())
    x, spy, closes = table(new)
    clock = x["clock"]
    a, z = portfolio.bounds(clock, "full")
    first = once_a_day(x)
    G.update(x=x, spy=spy, closes=closes, clock=clock, a=a, z=z, first=first, flat=spy | {"c": np.ones(len(spy["c"])), "w": np.ones(len(spy["w"]))},
             days=[date.fromordinal(int(d)) for d in clock.day[a:z]], late=int(np.searchsorted(clock.day, date(2023, 1, 1).toordinal())))
    rules, held = [r for r in result["signals"] if "mode" in r], {}
    for r in rules:
        i = within(x, first[(x["fake"][first] == 0) & (x["sig"][first] == r["code"])], "full", r["hold"])
        held[r["signal"]] = np.unique(np.concatenate([x["sym"][i].astype(np.int64) * 100_000 + x["k"][i] + h for h in range(r["hold"] + 1)])) if len(i) else np.array([], int)
        r["n"] = len(i)
    same = lambda p, q: len(np.intersect1d(held[p], held[q], assume_unique=True)) / max(min(len(held[p]), len(held[q])), 1)
    stand, copy = list(result["chosen"]), {}
    for r in sorted(rules, key=lambda r: -r["n"]):
        s = r["signal"]
        if s not in result["chosen"]:
            twin = next((t for t in stand if same(s, t) > 0.5), None)
            if twin:
                copy[s] = twin
            else:
                stand.append(s)
    print(f"EVERY {len(rules)} signals, {len(result['chosen'])} already tested, {len(copy)} near copies, {len(stand) - len(result['chosen'])} left to judge", flush=True)
    out, luck = {}, []
    with multiprocessing.get_context("fork").Pool(4) as pool:
        for s, row, passed in pool.imap_unordered(one, [r for r in rules if r["n"]]):
            row |= {"chosen": s in result["chosen"], "copy_of": copy.get(s)}
            out[s] = clean(row)
            print("EVERY " + json.dumps({s: out[s]}), flush=True)
            if s in stand and not row["chosen"]:
                luck.append(passed)
    rounds = np.array(luck).sum(axis=0)
    real = [s for s, v in out.items() if not v["chosen"] and not v["copy_of"] and not v["fails"]]
    end = {"passed": real, "luck_middle": float(np.median(rounds)), "luck_95": float(np.percentile(rounds, 95)), "judged": len(luck)}
    (new / "every.json").write_text(json.dumps({"signals": out, "end": end}))
    print("EVERY RESULT " + json.dumps(end), flush=True)


async def main(root):
    await asyncio.to_thread(work, root)
