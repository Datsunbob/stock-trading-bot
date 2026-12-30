"""Round 2: the same idea as round 1's winner with less risk, written down before any of these results were seen.

What 2020 to 2023 showed: recent strength was the only thing that worked well, waiting in cash in downtrends cost more than it
saved, and the winner swung three times as much as the S&P 500. So every variant here keeps the strength ranking and changes how
much risk is taken with it. Only variants with a drop and swings close to the index's can be chosen."""
from dataclasses import dataclass

import numpy as np

from .round1 import BIL, QQQ, SPY, month_ends, scores, universe

NAME = "round2"
BASIS = 126  # sessions of history behind every risk estimate


@dataclass(frozen=True)
class Variant:
    id: str
    name: str
    score: str
    top: int
    kind: str = "rank"
    calm: bool = False    # leave out the wildest third of the pool first
    inverse: bool = False  # weight by calmness instead of equally
    target: float = 0.0   # yearly swing the whole account is held to, 0 for none
    spare: int = SPY      # what the rest of the money sits in
    crash: bool = False   # T-bills while QQQ is in a downtrend and swinging over 25% a year
    core: float = 0.0     # share kept in QQQ


# every score leaves out the latest month, as is usual for strength rankings
LABEL = {"M126": "6-month strength", "Q2": "strength beyond the market's own", "MB": "3, 6 and 12-month strength together"}


def variants() -> list:
    v = []
    for s in LABEL:
        for n in (10, 25):
            v += [Variant(f"V-{s}-{n}-{tag}", f"Top {n} by {LABEL[s]}, sized to 20% swings, rest in {text}", s, n, target=.20, spare=f) for f, tag, text in ((SPY, "spy", "the S&P 500"), (BIL, "bills", "T-bills"))]
            v.append(Variant(f"K-{s}-{n}", f"Top {n} by {LABEL[s]} without the wildest third", s, n, calm=True))
        v += [Variant(f"I-{s}-25", f"Top 25 by {LABEL[s]}, calmer ones weighted more", s, 25, inverse=True), Variant(f"KV-{s}-25", f"Top 25 by {LABEL[s]} without the wildest third, sized to 20% swings, rest in the S&P 500", s, 25, calm=True, target=.20)]
    v += [Variant(f"X-{s}-25", f"Top 25 by {LABEL[s]}, T-bills in crashes", s, 25, crash=True) for s in ("M126", "MB")]
    v += [Variant(f"HX-{s}-{n}", f"Half QQQ, half top {n} by {LABEL[s]}, T-bills in crashes", s, n, crash=True, core=.5) for s, n in (("M126", 10), ("Q2", 25))]
    return v


VARIANTS = variants()


def score(kind, d, t, j):
    if kind != "MB":
        return scores(kind, d, t, j)
    x = np.array([scores(k, d, t, j) for k in ("M63", "M126", "M252")])
    ok = np.isfinite(x).all(0)
    out = np.full(len(j), np.nan)
    if ok.any():
        out[ok] = np.mean([np.argsort(np.argsort(y[ok], kind="stable"), kind="stable") for y in x], 0)
    return out


def moves(d, t, j):
    p = d["pc"][t - BASIS:t + 1][:, j]
    return p[1:] / p[:-1] - 1


def crashing(d, first) -> np.ndarray:
    """At each close: QQQ in a downtrend (1% band around its 200-day average) and its last 20 days swinging over 25% a year."""
    q, on, out = d["pc"][:, QQQ], None, np.zeros(len(d["dates"]), bool)
    for t in range(199, len(q)):
        avg = q[t - 199:t + 1].mean()
        on = q[t] > avg if on is None else True if q[t] > 1.01 * avg else False if q[t] < .99 * avg else on
        p = q[t - 20:t + 1]
        out[t] = not on and np.std(p[1:] / p[:-1] - 1, ddof=1) * 252 ** .5 > .25
    return out


def ranked(v, d, first) -> list:
    """[close, eligible stocks, picks, fund held instead]. Crash rules are looked at weekly, everything else monthly."""
    ends = month_ends(d["dates"])
    ends = np.unique(np.r_[first - 1, ends[ends >= first - 1]])
    bad = crashing(d, first)
    week = np.array([np.datetime64(f"{x // 10000}-{x // 100 % 100:02d}-{x % 100:02d}").astype("datetime64[D]").astype(int) + 3 for x in map(int, d["dates"])]) // 7
    weekly = np.flatnonzero(week[1:] != week[:-1]) if v.crash else np.array([], int)
    out, last, shut = [], None, v.crash and bool(bad[first - 1])
    for t in np.unique(np.r_[ends, weekly[weekly >= first - 1]]):
        monthly = t in ends
        if monthly:
            j = universe(d, t)
            j = j[np.isfinite(d["c"][t, j]) & (np.isfinite(d["c"][t - BASIS:t + 1][:, j]).mean(0) > .98)]
            if v.calm:
                s = np.std(moves(d, t, j), 0, ddof=1)  # a stock listed days short of the full history has no number
                j = j[s <= np.nanquantile(s, 2 / 3)] if np.isfinite(s).any() else j[:0]
            x = score(v.score, d, t, j)
            good = j[np.isfinite(x)]
            last = good, good[np.argsort(-x[np.isfinite(x)], kind="stable")[:v.top]]
        if v.crash and t in weekly:
            shut = bool(bad[t])
        if not monthly and shut == (len(out[-1][2]) == 0):
            continue
        good, picks = last
        out.append((int(t), good, np.array([], int) if shut else picks, BIL if shut else v.spare))
    return out


def to_arrays(v, d, decisions):
    """Weights from what was known at each close: equal or by calmness, then as much as keeps the account's swing at the target."""
    idx, w = np.full((len(decisions), v.top + 2), -1), np.zeros((len(decisions), v.top + 2))
    for a, (t, _, picks, spare) in enumerate(decisions):
        k = len(picks)
        if not k:
            idx[a, 0], w[a, 0] = spare, 1
            continue
        r = moves(d, t, picks)
        x = 1 / np.std(r, 0, ddof=1) if v.inverse else np.ones(k)
        x, stocks = x / x.sum(), k / v.top * (1 - v.core)
        if v.target:
            mine, other = r @ x, moves(d, t, [spare])[:, 0]
            grid = np.linspace(stocks, 0, 101)
            fits = [e for e in grid if np.std(e * mine + (1 - e) * other, ddof=1) * 252 ** .5 <= v.target]
            stocks = fits[0] if fits else 0.0  # nothing fits when the index alone swings more
        idx[a, :k], w[a, :k] = picks, x * stocks
        idx[a, k], w[a, k] = QQQ, v.core
        idx[a, k + 1], w[a, k + 1] = spare, 1 - stocks - v.core
    return np.array([x[0] for x in decisions]), idx, w


def eligible(x, spy) -> bool:
    """Fixed in advance: about the index's own drop and swings."""
    return x["mdd"] <= 1.1 * spy["mdd"] and x["vol"] <= 1.25 * spy["vol"]
