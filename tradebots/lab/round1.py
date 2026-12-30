"""Round 1: 45 stock-picking portfolios, written down before any result was seen.

Lessons behind it: short trades lost to costs, single-stock timing rules did no better than shuffled prices, and bots waiting in
cash missed the market's rise. So these trade about once a month, stay invested, and rank stocks against each other."""
from dataclasses import dataclass

import numpy as np

SPY, QQQ, BIL = 0, 1, 2


@dataclass(frozen=True)
class Variant:
    id: str
    name: str
    kind: str       # rank, earnings, trend or mix
    score: str = ""
    top: int = 0
    gate: int = -1  # the fund held while SPY is under its 200-day average, or -1 for no gate
    hold: int = 0
    move: float = 0.05
    of: str = ""    # mix: the half that is not the QQQ trend


def variants() -> list:
    v = []
    for k, label in ((126, "6-month"), (252, "12-month")):
        for n in (10, 25, 50):
            for g, tag, text in ((-1, "always", ""), (SPY, "spy", ", S&P 500 fund in downtrends"), (BIL, "bills", ", T-bills in downtrends")):
                v.append(Variant(f"M{k}-{n}-{tag}", f"Top {n} by {label} momentum{text}", "rank", f"M{k}", n, g))
    for n in (25, 50):
        v += [Variant(f"H-{n}", f"Top {n} nearest their 52-week high", "rank", "H", n), Variant(f"Q1-{n}", f"Top {n} by momentum for the risk taken", "rank", "Q1", n), Variant(f"Q2-{n}", f"Top {n} by momentum beyond the market's own", "rank", "Q2", n)]
    v.append(Variant("L-50", "50 calmest of the stronger half", "rank", "L", 50))
    v += [Variant(f"E-{h}-{s}", f"Strong earnings reaction, held {h} days, {s} slots", "earnings", top=s, hold=h) for h in (20, 40, 60) for s in (10, 20)]
    v += [Variant(f"E2-{h}-{s}", f"Very strong earnings reaction, held {h} days, {s} slots", "earnings", top=s, hold=h, move=0.08) for h, s in ((40, 10), (40, 20), (60, 10))]
    v += [Variant(f"R-{n}", f"{n} worst weeks among 12-month winners, weekly", "rank", "R", n) for n in (10, 25, 50)]
    v.append(Variant("T", "QQQ above its 150-day average, otherwise T-bills", "trend"))
    v += [Variant(f"C-{i}", "Half QQQ trend, half: " + next(x.name for x in v if x.id == i), "mix", of=i) for i in ("M252-25-always", "H-25", "Q1-25", "Q2-25", "L-50", "E-40-10", "R-25")]
    return v


VARIANTS = variants()


def month_ends(dates) -> np.ndarray:
    m = dates // 100
    return np.flatnonzero(m[1:] != m[:-1])


def universe(d, t, size=500) -> np.ndarray:
    """The most traded stocks at close t, by the middle value of 60 days of dollar volume."""
    x = d["dollars"][t - 59:t + 1]
    ok = np.isfinite(x).all(0) & (d["raw"][t] >= 5)
    ok[:5] = False  # the funds
    ok[d.get("skip", [])] = False
    j = np.flatnonzero(ok)
    med = np.median(x[:, j], 0)
    return np.sort(j[np.argsort(-med, kind="stable")[:size]])


def scores(kind, d, t, j) -> np.ndarray:
    """Higher is better. Uses closes up to t only. NaN where a stock lacks the history."""
    c = d["c"]
    with np.errstate(all="ignore"):
        m252 = c[t - 21, j] / c[t - 252, j] - 1
        full = np.isfinite(c[t - 252:t + 1][:, j]).mean(0) > 0.98
        if kind[0] == "M":
            k = int(kind[1:])
            return np.where(np.isfinite(c[t - k:t + 1][:, j]).mean(0) > 0.98, c[t - 21, j] / c[t - k, j] - 1, np.nan)
        if kind == "H":
            x = c[t, j] / np.nanmax(c[t - 251:t + 1][:, j], 0)
        elif kind in ("Q1", "Q2"):
            p = d["pc"][t - 252:t - 20][:, [SPY, *j]]
            r = p[1:] / p[:-1] - 1
            if kind == "Q1":
                x = m252 / np.std(r[:, 1:], 0, ddof=1)
            else:
                s = r[:, 0] - r[:, 0].mean()
                beta = (s[:, None] * (r[:, 1:] - r[:, 1:].mean(0))).sum(0) / (s ** 2).sum()
                x = r[:, 1:].sum(0) - beta * r[:, 0].sum()
        else:
            strong = m252 >= np.nanmedian(np.where(full, m252, np.nan))
            if kind == "L":
                p = d["pc"][t - 126:t + 1][:, j]
                x = -np.std(p[1:] / p[:-1] - 1, 0, ddof=1)
            else:
                x = -(c[t, j] / c[t - 5, j] - 1)
            x = np.where(strong, x, np.nan)
        return np.where(full, x, np.nan)


def ranked(v, d, first) -> tuple:
    """Decisions of a ranking rule: the closes, the eligible stocks, the picks, and the fund used instead if the gate is shut."""
    n = len(d["dates"])
    ends = month_ends(d["dates"])
    ends = ends[(ends >= first - 1)]
    pool = {t: universe(d, t) for t in ends} | {first - 1: universe(d, first - 1)}
    when = np.arange(first - 1, n - 1, 5) if v.score == "R" else np.unique(np.r_[first - 1, ends])
    spy, out = d["c"][:, SPY], []
    for t in when:
        j = pool[max(k for k in pool if k <= t)]
        j = j[np.isfinite(d["c"][t, j])]
        x = scores(v.score, d, t, j)
        good = j[np.isfinite(x)]
        order = np.argsort(-x[np.isfinite(x)], kind="stable")
        shut = v.gate >= 0 and spy[t] < spy[t - 199:t + 1].mean()
        out.append((int(t), good, np.array([], int) if shut else good[order[:v.top]], v.gate if shut else SPY))
    return out


def to_arrays(decisions, top):
    """Equal weights, with anything unfilled in the fallback fund."""
    idx, w = np.full((len(decisions), top + 1), -1), np.zeros((len(decisions), top + 1))
    for a, (_, _, picks, spare) in enumerate(decisions):
        k = len(picks)
        idx[a, :k], w[a, :k] = picks, 1 / top
        if k < top:
            idx[a, k], w[a, k] = spare, 1 - k / top
    return np.array([x[0] for x in decisions]), idx, w


def random_like(decisions, top, g):
    """Random stocks from the same pool on the same dates, replacing as many each time as the real rule did."""
    out, have, before = [], np.array([], int), None
    for t, pool, picks, spare in decisions:
        k = len(picks)
        if k == 0:
            out.append((t, pool, picks, spare))
            have, before = np.array([], int), None  # the gate sold everything
            continue
        stay = k if before is None else len(np.intersect1d(picks, before))
        before = picks
        old = have[np.isin(have, pool)]
        old = g.permutation(old)[:min(stay, len(old), k)] if len(have) else old
        fresh = np.setdiff1d(pool, have)
        fresh = fresh if len(fresh) >= k - len(old) else np.setdiff1d(pool, old)
        new = g.choice(fresh, k - len(old), replace=False)
        have = np.r_[old, new]
        out.append((t, pool, have, spare))
    return out


def reactions(d, filings, first) -> list:
    """For each session: stocks that reported since the last close, as [column, return over SPY, volume against normal]."""
    from datetime import datetime

    from ..config import NY
    from ..market import HALF_DAYS
    dates, where = d["dates"], {}
    for j, s in enumerate(d["ids"]):
        where.setdefault(str(s).split("#")[0], []).append(j)
    n, out = len(dates), [[] for _ in dates]
    days = [datetime.strptime(str(x), "%Y%m%d").date() for x in dates]
    opens = np.array([datetime(x.year, x.month, x.day, 9, 30, tzinfo=NY).timestamp() for x in days])
    closes = np.array([datetime(x.year, x.month, x.day, 13 if x in HALF_DAYS else 16, tzinfo=NY).timestamp() for x in days])
    pool, ends = {}, month_ends(dates)
    for s, times in filings.items():
        for ts in times:
            t = int(np.searchsorted(opens, ts))
            if not first - 1 <= t < n or ts < closes[t - 1]:
                continue  # filed during a session: the reaction day is unclear
            for j in where.get(s, []):
                e = ends[ends < t]
                if not len(e):
                    continue
                if e[-1] not in pool:
                    pool[e[-1]] = set(universe(d, e[-1]).tolist())
                if j in pool[e[-1]] and np.isfinite(d["c"][t - 1:t + 1, j]).all():
                    move = d["c"][t, j] / d["c"][t - 1, j] - d["c"][t, SPY] / d["c"][t - 1, SPY]
                    out[t].append((j, move, d["v"][t, j] / np.nanmedian(d["v"][t - 20:t, j])))
    return [sorted(set(x)) for x in out]


def flat(per_day):
    start = np.r_[0, np.cumsum([len(x) for x in per_day])]
    return start, np.array([j for x in per_day for j in x] or [0])
