"""Run a round: every variant with its stress tests, random stock picks as the yardstick, and the luck test over everything tried."""
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from ..index_bots import spa, stats
from . import round1 as r1
from . import audit, round2
from .portfolio import prepare, rebalance, slots

log = logging.getLogger("lab")
FIRST, BLOCKS = 20170201, {"sealed": (20170201, 20200101), "choose": (20200101, 20240101), "confirm": (20240101, 20990101)}
WORLD = {}


def costs(d, double=1.0):
    x = np.full(d["pc"].shape[1], 0.0005)
    x[:5] = 0.0002
    return x * double


def load(d, filings, **fate):
    d = prepare(d, **fate)
    first = int(np.searchsorted(d["dates"], FIRST))
    d["reactions"] = r1.reactions(d, filings, first)
    WORLD.update(d=d, first=first)
    return d, first


def trend(d, first):
    """[close, fund] at every month end: QQQ above its 150-day average, otherwise T-bills."""
    q = d["c"][:, r1.QQQ]
    when = np.unique(np.r_[first - 1, [t for t in r1.month_ends(d["dates"]) if t >= first - 1]])
    return [(int(t), r1.QQQ if q[t] > q[t - 149:t + 1].mean() else r1.BIL) for t in when]


def blend(a, b, days, cost):
    """Half in each account, evened out at the close of the given days."""
    x = y = 0.5
    eq, turn = np.ones(len(a)), np.zeros(len(a))
    ra, rb = np.r_[1, a[1:] / a[:-1]], np.r_[1, b[1:] / b[:-1]]
    for t in range(len(a)):
        x, y = x * ra[t], y * rb[t]
        if t in days:
            move = abs(x - y) / 2
            total = x + y - 2 * move * cost
            turn[t], x, y = 2 * move / total, total / 2, total / 2
        eq[t] = x + y
    return eq, turn


def curve(v, d, first, double=1.0, delay=0, g=None, cache=None):
    """Account value and turnover of a variant. With a random generator, the same rule holding random stocks."""
    cache = {} if cache is None else cache
    if isinstance(v, round2.Variant):
        return rebalance(d["po"], d["pc"], d["live"], *held(v, d, first, g, cache), costs(d, double), delay, first)
    pay, ways = costs(d, double), cache.setdefault("trend", None) or trend(d, first)
    cache["trend"] = ways
    rule = next(x for x in r1.VARIANTS if x.id == v.of) if v.kind == "mix" else v
    if v.kind == "trend" or rule.kind == "earnings":
        t_idx = np.array([[f] for _, f in ways])
        fund = rebalance(d["po"], d["pc"], d["live"], np.array([t for t, _ in ways]), t_idx, np.ones(t_idx.shape), pay, delay, first)
        if v.kind == "trend":
            return fund
    if rule.kind == "rank":
        if rule.id not in cache:
            cache[rule.id] = r1.ranked(rule, d, first)
        x = cache[rule.id]
        when, idx, w = r1.to_arrays(r1.random_like(x, rule.top, g) if g is not None else x, rule.top)
        if v.kind == "mix":  # one account: half the stocks, half the trend fund, evened out whenever the stocks are
            funds = np.array([[f for t, f in ways if t <= k][-1] for k in when])
            idx, w = np.hstack([idx, funds[:, None]]), np.hstack([w / 2, np.full((len(w), 1), .5)])
        return rebalance(d["po"], d["pc"], d["live"], when, idx, w, pay, delay, first)
    hits, quota = [], []
    for x in d["reactions"]:
        good = sorted([e for e in x if e[1] >= rule.move and e[2] >= 2], key=lambda e: (-e[1], -e[2], e[0]))
        quota.append(len(good))
        hits.append([e[0] for e in good] if g is None else g.permutation([e[0] for e in x]).tolist() if good else [])
    eq, turn = slots(d["po"], d["pc"], d["live"], *r1.flat(hits), np.array(quota), rule.hold, rule.top, pay, delay, first, r1.SPY)
    if v.kind == "mix":
        both, swap = blend(fund[0], eq, {t + 1 + delay for t, _ in ways}, 0.0005 * double)
        return both, swap + (fund[1] + turn) / 2
    return eq, turn


def held(v, d, first, g=None, cache=None):
    """The decision dates, columns and weights of a ranking rule."""
    cache = {} if cache is None else cache
    new = isinstance(v, round2.Variant)
    if v.id not in cache:
        cache[v.id] = (round2 if new else r1).ranked(v, d, first)
    x = r1.random_like(cache[v.id], v.top, g) if g is not None else cache[v.id]
    return round2.to_arrays(v, d, x) if new else r1.to_arrays(x, v.top)


def spans(dates):
    return {k: (int(np.searchsorted(dates, a)), int(np.searchsorted(dates, z))) for k, (a, z) in BLOCKS.items()}


def edge(eq, spy, a, z):
    """Yearly log return beyond the S&P 500."""
    return float((np.log(eq[z - 1] / eq[a - 1]) - np.log(spy[z - 1] / spy[a - 1])) / (z - a) * 252)


def _chance(job):
    i, seeds, blocks = job
    d, first, v = WORLD["d"], WORLD["first"], WORLD["variants"][i]
    cache, out, s, spy = {}, [], spans(d["dates"]), d["pc"][:, r1.SPY]
    for seed in seeds:
        eq = curve(v, d, first, g=np.random.default_rng([i, seed]), cache=cache)[0]
        out.append([edge(eq, spy, *s[k]) for k in blocks])
    return i, out


def run(d, filings, folder, seeds=1000, workers=None, rnd=r1):
    d, first = load(d, filings)
    every, name = rnd.VARIANTS, getattr(rnd, "NAME", "round1")
    WORLD["variants"] = every
    s, spy, bil = spans(d["dates"]), d["pc"][:, r1.SPY], d["pc"][:, r1.BIL]
    log.info("sessions %s to %s, %d earnings reactions studied", d["dates"][0], d["dates"][-1], sum(map(len, d["reactions"])))
    folder.mkdir(parents=True, exist_ok=True)

    def measure(v, blocks):
        eq, turn = curve(v, d, first)
        hard, late = curve(v, d, first, double=2.0)[0], curve(v, d, first, delay=1)[0]
        return eq, {k: stats(eq, spy, bil, *s[k], turn, np.zeros(len(eq))) | {"edge": edge(eq, spy, *s[k]), "double": edge(hard, spy, *s[k]), "late": edge(late, spy, *s[k])} for k in blocks}

    def chance(which, blocks):
        jobs, got = [(i, list(range(k, seeds, 8)), blocks) for i in which if every[i].kind != "trend" for k in range(8)], {}
        with ProcessPoolExecutor(workers or min(8, os.cpu_count()), get_context("fork")) as pool:
            for i, out in pool.map(_chance, jobs):
                got.setdefault(i, []).extend(out)
        for i, x in got.items():
            for b, k in enumerate(blocks):
                y = np.array(x)[:, b]
                rows[i][k] |= {"random": float(np.median(y)), "random_top": float(np.quantile(y, .95)), "beats_random": float((y < rows[i][k]["edge"]).mean())}

    a, z = s["choose"]
    rows, daily = [], []
    for v in every:  # only the years used for choosing are measured, or even kept, for every variant
        eq, m = measure(v, ["choose"])
        rows.append({"id": v.id, "name": v.name, "kind": v.kind} | m)
        daily.append(np.diff(np.log(eq))[a - 1:z - 1] - np.diff(np.log(spy))[a - 1:z - 1])
    chance(range(len(every)), ["choose"])
    tried = [np.load(folder / f"{x}_edges.npz")["daily"] for x in ("round1", "round2") if x < name]  # luck counts everything tried so far
    tried = np.column_stack([x[:len(daily[0])] for x in tried] + daily)
    luck = {str(b): spa(tried, b) for b in (5, 20, 60)} | {"tried": tried.shape[1]}
    mark, able = stats(spy, spy, bil, *s["choose"]), range(len(rows))
    if hasattr(rnd, "eligible"):
        able = [i for i in able if rnd.eligible(rows[i]["choose"], mark)]
        for i in able:
            rows[i]["eligible"] = True
    if not able:
        log.info("no variant kept its risk near the index's, so no other years are opened")
        return {"rows": rows, "luck": luck, "champion": None, "spy": {"choose": mark}, "last": int(d["dates"][-1])}
    best = max(able, key=lambda i: (min(rows[i]["choose"][k] for k in ("edge", "double", "late")), -rows[i]["choose"]["turnover"]))
    log.info("champion fixed before the other years are opened: %s", rows[best]["id"])
    rows[best] |= measure(every[best], ["confirm", "sealed"])[1]
    chance([best], ["confirm", "sealed"])
    out = {"rows": rows, "luck": luck, "champion": rows[best]["id"], "spy": {k: stats(spy, spy, bil, *x) for k, x in s.items()}, "last": int(d["dates"][-1])}
    (folder / f"{name}.json").write_text(json.dumps(out))
    np.savez_compressed(folder / f"{name}_edges.npz", ids=[v.id for v in every], daily=np.column_stack(daily))
    return out


def show(out, block, only=None):
    m = out["spy"][block]
    log.info("%s | SPY cagr %.1f%% drop %.0f%% vol %.0f%%", block, 100 * m["cagr"], 100 * m["mdd"], 100 * m["vol"])
    for r in sorted([r for r in out["rows"] if block in r], key=lambda r: -r[block]["edge"]):
        x = r[block]
        if only is None or r["id"] in only:
            log.info("%s%s %-13s cagr %5.1f%% edge %+5.1f double %+5.1f late %+5.1f drop %3.0f%% vol %3.0f%% beta %.2f sharpe %.2f turnover %4.1f random %+5.1f beats %s", block, "*" if r.get("eligible") else "", r["id"], 100 * x["cagr"], 100 * x["edge"], 100 * x["double"], 100 * x["late"], 100 * x["mdd"], 100 * x["vol"], x["beta"], x["sharpe"], x["turnover"], 100 * x.get("random", 0), f"{x['beats_random']:.0%}" if "beats_random" in x else "-")


def look_inside(champion, rnd):
    """What the champion's result is made of, in every period, once its years have been opened."""
    d, first = WORLD["d"], WORLD["first"]
    v = next(x for x in rnd.VARIANTS if x.id == champion)
    if v.kind != "rank":
        return
    x, (eq, _) = held(v, d, first), curve(v, d, first)
    log.info("inside %s, yearly return and the S&P 500's: %s", champion, audit.years(eq, d["pc"][:, r1.SPY], d["dates"]))
    for k, (a, z) in spans(d["dates"]).items():
        log.info("inside %s %s: %s", champion, k, audit.explain(d, *x, eq, a, z))
    for k, (a, z) in spans(d["dates"]).items():  # take away its three best stocks of the period, which no one could have known
        best = [s for s, _ in audit.explain(d, *x, eq, a, z)["top"][:3]]
        less = d | {"skip": [int(np.flatnonzero(d["ids"] == s)[0]) for s in best]}
        log.info("inside %s %s: %.1f%% a year ahead of the S&P 500, %.1f%% without %s", champion, k, 100 * edge(eq, d["pc"][:, r1.SPY], a, z), 100 * edge(curve(v, less, first)[0], d["pc"][:, r1.SPY], a, z), ", ".join(best))
    ids, w = x[1][-1], x[2][-1]
    log.info("inside %s, holds now: %s", champion, ", ".join(f"{d['ids'][j]} {p:.0%}" for j, p in zip(ids, w) if j >= 0 and p > .001))
