"""BOBBY's 50% rule for long tests (2026-12-31): a test that falls 50% from its highest value puts the bot on hold for
evaluation, unless it is back at that high within a year of reaching the 50% mark."""
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from multiprocessing import get_context

import numpy as np

from . import config, fast
from .engine import simulate
from .research import periods
from .strategies import BY_ID, Bars

LIMIT = .5


def judge(day, eq, limit=LIMIT) -> dict:
    """day: ordinals. eq: the account's value at each close, starting value first (day[0] is the day before the test).
    hold is True when a fall was not made good within 365 days, or the test ended before that happened."""
    peak, hit, falls, worst = eq[0], None, [], 0.0
    for d, x in zip(day, eq):
        if x >= peak:
            if hit is not None:
                falls.append((hit, int(d)))
                hit = None
            peak = x
        worst = max(worst, 1 - x / peak)
        if hit is None and x <= peak * (1 - limit) + 1e-12:
            hit = int(d)
    if hit is not None:
        falls.append((hit, None))
    out = [{"hit": date.fromordinal(a).isoformat(), "back": date.fromordinal(b).isoformat() if b else None, "days": (b or int(day[-1])) - a} for a, b in falls]
    return {"hold": any(b is None or b - a > 365 for a, b in falls), "open": bool(falls and falls[-1][1] is None and int(day[-1]) - falls[-1][0] <= 365),
            "worst": round(float(worst), 4), "pnl": round(1000 * float(eq[-1] / eq[0] - 1), 1), "falls": out}


def _ordinal(d):
    d = int(d)
    return date(d // 10000, d // 100 % 100, d % 100).toordinal()


def daily(job) -> list:
    """job: one stock's bars and its bots, [(id, rule, book, terms)]."""
    b, bots = job
    first, _ = periods(b["date"], config.YEARS)
    bars, day, out = Bars(*(b[k] for k in "ohlcv")), np.array([_ordinal(d) for d in b["date"][first - 1:]]), []
    for i, rule, book, terms in bots:
        eq = simulate(BY_ID[rule], book, bars, terms, first)[0]
        out.append((i, judge(day, eq[first - 1:])))
    return out


def quick(job) -> list:
    """job: a symbol, its candle file and its bots, [(id, size, rule, book)]."""
    symbol, path, bots = job
    with np.load(path) as z:
        raw = {k: z[k].astype(np.float64) for k in z.files}
    out, tm = [], fast.terms(symbol)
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
            eq = fast.run_curve(day, bars.o, bars.h, bars.l, bars.c, bars.v, atr, *signals[rule], s.stop_atr, s.target_atr, s.max_hold, lev[1], lev[-1], tm.cost, tm.slip, tm.maint_long, tm.maint_short, 0, size >= fast.HOLD)[1]
            out.append((i, judge(np.append(days[0] - 1, days) + 719163, np.append(1.0, eq))))
    return out


def run(service, ids=None, workers=2) -> dict:
    """{"daily:7": result, ...} for the given bots, or for all of them."""
    want, jobs = (lambda kind, b: ids is None or f"{kind}:{b.id}" in ids), []
    for kind, bots in (("daily", service.desk.bots), ("fast", service.fast.bots)):
        by = {}
        for b in bots:
            if want(kind, b):
                by.setdefault(b.ticker, []).append(b)
        for t, x in by.items():
            if kind == "daily" and t in service.daily:
                jobs.append((kind, daily, (service.daily[t], [(b.id, b.rule.id, b.book, b.terms) for b in x])))
            path = service.fast.folder / f"{t}.{fast.MINUTE_FILE}.npz"
            slow = [(b.id, b.size, b.rule.id, b.book) for b in x if kind == "fast" and b.size >= 60]
            if slow and path.exists():
                jobs.append((kind, quick, (t, path, slow)))
    out = {}
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        for kind, f in [(k, pool.submit(fn, job)) for k, fn, job in jobs]:
            out |= {f"{kind}:{i}": r for i, r in f.result()}
    return out
