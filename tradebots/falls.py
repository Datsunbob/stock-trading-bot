"""BOBBY's 50% rule for long tests (2026-12-31): a test that falls 50% from its highest value puts the bot on hold for
evaluation, unless it is back at that high within a year of reaching the 50% mark. A slower one still passes if it kept up with the S&P 500."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date
from multiprocessing import get_context

import numpy as np

from . import config, fast
from .engine import simulate
from .research import periods
from .strategies import BY_ID, Bars

LIMIT = .5
DEEPER = .30
WIPED = .98  # below 2% of its high a bot can no longer open a position


def judge(day, eq, spy=None, limit=LIMIT) -> dict:
    """day: ordinals. eq: the account's value at each close, starting value first (day[0] is the day before the test).
    spy: (ordinals, closes with dividends) of the S&P 500 fund, for BOBBY's exception.

    A fall ends when the account is back at its old high. It passes if that took at most 365 days from the 50% mark. If it took
    longer it still passes when (a) from the old high to the account's lowest point, it dropped at most 30 points more than the S&P 500's
    largest fall, and (b) 365 days after the 50% mark the account was ahead of the S&P 500, both counted from the old high.
    hold: some fall did not pass. early: only because the test ends less than a year after its last 50% mark."""
    day, eq = np.asarray(day), np.asarray(eq, float)
    peak, top, hit, low, bottom, falls, worst = eq[0], 0, None, eq[0], 0, [], 0.0
    def close(end, back):
        r = {"hit": int(day[hit]), "back": int(day[end]) if back else None, "days": int(day[end] - day[hit]), "fall": 1 - low / peak, "spy_fall": None, "year": None, "spy_year": None, "year_hit": None, "spy_year_hit": None, "briefly": False}
        wiped = r["fall"] >= WIPED  # fails, whatever came later
        r["early"] = not back and r["days"] < 365 and not wiped
        r["passes"] = back and r["days"] <= 365 and not wiped
        if spy is not None and not r["passes"]:
            a = np.searchsorted(spy[0], day[top], "right") - 1
            at = lambda d: np.searchsorted(spy[0], d, "right") - 1
            if a >= 0:
                p = spy[1][a:at(day[bottom]) + 1]
                r["spy_fall"] = float((1 - p / np.maximum.accumulate(p)).max())
                if not r["early"]:
                    mark = day[hit] + 365
                    then = eq[np.searchsorted(day, mark, "right") - 1]
                    r["year"], r["year_hit"] = float(then / peak - 1), float(then / eq[hit] - 1) if eq[hit] > 0 else -1.0
                    r["spy_year"] = float(spy[1][at(mark)] / spy[1][a] - 1)
                    r["spy_year_hit"] = float(spy[1][at(mark)] / spy[1][at(day[hit])] - 1)
                    span = np.arange(hit, np.searchsorted(day, mark, "right"))
                    r["briefly"] = bool(r["year"] <= r["spy_year"] and (eq[span] / peak > spy[1][at(day[span])] / spy[1][a]).any())
                    r["passes"] = bool(not wiped and r["fall"] <= r["spy_fall"] + DEEPER + 1e-9 and r["year"] > r["spy_year"])
        falls.append(r)
    for k, x in enumerate(eq):
        if x >= peak:
            if hit is not None:
                close(k, True)
                hit = None
            peak, top, low, bottom = x, k, x, k
        if x < low:
            low, bottom = x, k
        worst = max(worst, 1 - x / peak)
        if hit is None and x <= peak * (1 - limit) + 1e-12:
            hit = k
    if hit is not None:
        close(len(eq) - 1, False)
    bad = [f for f in falls if not f["passes"]]
    whole = None
    if spy is not None:
        a, b = np.searchsorted(spy[0], [day[0], day[-1]], "right") - 1
        whole = round(1000 * float(spy[1][b] / spy[1][a] - 1), 1) if a >= 0 else None
    iso = lambda d: date.fromordinal(d).isoformat() if d else None
    return {"hold": bool(bad), "early": bool(bad) and all(f["early"] for f in bad), "excepted": not bad and any(f["back"] is None or f["days"] > 365 for f in falls),
            "worst": round(float(worst), 4), "pnl": round(1000 * float(eq[-1] / eq[0] - 1), 1), "spy_pnl": whole,
            "falls": [{k: round(v, 4) if isinstance(v, float) else v for k, v in f.items()} | {"hit": iso(f["hit"]), "back": iso(f["back"])} for f in falls]}


def key(r: dict) -> dict:
    """The fall that decides a bot's result: a failed one first, then the slowest."""
    return max(r["falls"], key=lambda f: (not f["passes"], not f["early"], f["back"] is None, f["days"]), default=None)


def by_year(day, eq) -> dict:
    """Percent gained in each calendar year. day and eq as in judge."""
    year = np.array([date.fromordinal(int(d)).year for d in day[1:]])
    out, before = {}, eq[0]
    for y in np.unique(year):
        now = eq[1:][year == y][-1]
        out[str(y)] = round(100 * float(now / before - 1), 1) if before > 0 else 0.0
        before = now
    return out


def _ordinal(d):
    d = int(d)
    return date(d // 10000, d // 100 % 100, d % 100).toordinal()


def daily(job) -> list:
    """job: one stock's bars, its bots, [(id, rule, book, terms)], and the S&P 500."""
    b, bots, spy = job
    first, _ = periods(b["date"], config.YEARS)
    bars, day, out = Bars(*(b[k] for k in "ohlcv")), np.array([_ordinal(d) for d in b["date"][first - 1:]]), []
    for i, rule, book, terms in bots:
        eq = simulate(BY_ID[rule], book, bars, terms, first)[0][first - 1:]
        twice = simulate(BY_ID[rule], book, bars, replace(terms, cost=2 * terms.cost, slip=2 * terms.slip), first)[0]
        out.append((i, judge(day, eq, spy) | {"years": by_year(day, eq), "pnl_double_cost": round(1000 * float(twice[-1] / twice[first - 1] - 1), 1)}))
    return out


def quick(job) -> list:
    """job: a symbol, its candle file and its bots, [(id, size, rule, book)], and the S&P 500, and optionally more cost per side."""
    symbol, path, bots, spy, extra = (*job, 0.0)[:5]
    with np.load(path) as z:
        raw = {k: z[k].astype(np.float64) for k in z.files}
    out, tm = [], fast.terms(symbol)
    tm = replace(tm, cost=tm.cost + extra)
    for size in sorted({b[1] for b in bots}):
        b = fast.candles(raw, size)
        day, _ = fast.session_seconds(b["t"])
        bars, days = Bars(*(b[k] for k in "ohlcv")), np.unique(day)
        atr, signals = bars.atr(), {}
        for i, z, rule, book in bots:
            if z != size:
                continue
            s, lev = BY_ID[rule], fast.exposure(book, symbol, size)
            if rule not in signals:
                with np.errstate(all="ignore"):
                    signals[rule] = s.rule(bars)
            (stats, eq), (_, twice) = (fast.run_curve(day, bars.o, bars.h, bars.l, bars.c, bars.v, atr, *signals[rule], s.stop_atr, s.target_atr, s.max_hold, lev[1], lev[-1], k * tm.cost, k * tm.slip, tm.maint_long, tm.maint_short, 0, size >= fast.HOLD) for k in (1, 2))
            eq = np.concatenate([np.ones(1 + len(days) - len(eq)), eq])  # a first day with a single candle has no value of its own
            when = np.append(days[0] - 1, days) + 719163
            out.append((i, judge(when, eq, spy) | {"years": by_year(when, eq), "pnl_double_cost": round(1000 * float(twice[-1] - 1), 1), "trades": int(stats[:, 3].sum()), "won": int(stats[:, 4].sum())}))
    return out


def run(service, ids=None, workers=2) -> dict:
    """{"daily:7": result, ...} for the given bots, or for all of them."""
    s = service.daily["SPY"]
    spy = np.array([_ordinal(d) for d in s["date"]]), np.asarray(s["c"], float)
    want, jobs = (lambda kind, b: ids is None or f"{kind}:{b.id}" in ids), []
    for kind, bots in (("daily", service.desk.bots), ("fast", service.fast.bots)):
        by = {}
        for b in bots:
            if want(kind, b):
                by.setdefault(b.ticker, []).append(b)
        for t, x in by.items():
            if kind == "daily" and t in service.daily:
                jobs.append((kind, daily, (service.daily[t], [(b.id, b.rule.id, b.book, b.terms) for b in x], spy)))
            path = service.fast.folder / f"{t}.{fast.MINUTE_FILE}.npz"
            slow = [(b.id, b.size, b.rule.id, b.book) for b in x if kind == "fast" and b.size >= 60]
            if slow and path.exists():
                jobs.append((kind, quick, (t, path, slow, spy)))
    out = {}
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        for kind, f in [(k, pool.submit(fn, job)) for k, fn, job in jobs]:
            out |= {f"{kind}:{i}": r for i, r in f.result()}
    return out


def save(service, out) -> list:
    """Keep the results. Returns the bots whose year ran out since the last check without a pass."""
    st, new = service.store, {k: {x: v[x] for x in ("hold", "early", "excepted", "worst", "pnl", "spy_pnl", "years", "pnl_double_cost", "trades", "won") if x in v} | {"falls": len(v["falls"]), "slowest": key(v)} for k, v in out.items()}
    old = st.get("falls", {})
    due = [k for k, v in new.items() if v["hold"] and not v["early"] and old.get(k, {}).get("early")]
    st.set("falls", new)
    return due


def nightly(service):
    """Once per session, after the evening tests: check every bot again, so one that was too early to judge is judged when its year is up."""
    st, spy = service.store, service.daily.get("SPY")
    day = date.fromordinal(_ordinal(spy["date"][-1])).isoformat() if spy is not None else ""
    if not day or (st.get("falls_day") or "") >= day or (st.get("fast_day") or "") < day:
        return
    due = save(service, run(service))
    st.set("falls_day", day)
    if due:
        st.set("falls_due", sorted({*st.get("falls_due", []), *due}))
        st.event("Risk", f"{len(due):,} bots did not make good a 50% fall in their long test within the year. Nothing is paused")
