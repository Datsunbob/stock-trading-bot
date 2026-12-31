"""Round 3: five unleveraged fund rules, frozen with ChatGPT on 2026-12-31 before any of these prices were looked at.

Pass 1 is 1999 to 2015, which no earlier round used. Pass 2 is 2016 to now and can only veto. Prices are split- and
dividend-adjusted daily opens and closes. A decision uses closes up to that day and trades at the next open."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
START = {"R31": 19990104, "R32": 19990104, "R33": 19990701, "R34": 20040102, "R35": 20020801}
NAMES = {"R31": "S&P 500 around payday, bills otherwise", "R32": "S&P 500 plus last week's weakest sectors", "R33": "Sectors at minimum variance", "R34": "Sectors that usually do well this month", "R35": "S&P 500 unless the yield curve is inverted"}


def load(folder) -> tuple:
    o, c = {}, {}
    for p in Path(folder).glob("*.json"):
        r = json.loads(p.read_text())["chart"]["result"][0]
        off, q = r["meta"]["gmtoffset"], r["indicators"]["quote"][0]
        day = [int(datetime.fromtimestamp(t + off, timezone.utc).strftime("%Y%m%d")) for t in r["timestamp"]]
        df = pd.DataFrame({"o": q["open"], "c": q["close"], "a": r["indicators"].get("adjclose", [{"adjclose": q["close"]}])[0]["adjclose"]}, index=day, dtype=float)
        df = df[~df.index.duplicated()]
        o[p.stem], c[p.stem] = df.o * df.a / df.c, df.a
    o, c = pd.DataFrame(o).sort_index(), pd.DataFrame(c).sort_index()
    days = c.index[c.SPY.notna()]
    return o.loc[days], c.loc[days]


def min_variance(x) -> np.ndarray:
    """Long only, at most a quarter each. Projected gradient is slow but exact enough, and needs no solver."""
    C = np.cov(x.T)
    C = .9 * C + .1 * np.diag(np.diag(C))
    w, step = np.full(len(C), 1 / len(C)), 1 / (2 * np.linalg.eigvalsh(C)[-1])

    def project(v):
        lo, hi = v.min() - 1, v.max()
        for _ in range(60):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if np.clip(v - m, 0, .25).sum() > 1 else (lo, m)
        return np.clip(v - (lo + hi) / 2, 0, .25)
    for _ in range(4000):
        w = project(w - step * 2 * C @ w)
    return w


def decisions(rule, o, c) -> dict:
    """{index of the deciding day: weights}, None where nothing changes. Cash is what the weights leave over."""
    d = pd.to_datetime(c.index.astype(str))
    month, n = np.asarray(d.year * 12 + d.month), len(d)
    ends = [i for i in range(n - 1) if month[i + 1] != month[i]]
    iso = d.isocalendar()
    week = np.asarray(iso.year * 100 + iso.week)
    out = {}
    if rule == "R31":
        nth = np.zeros(n, int)
        for i in range(1, n):
            nth[i] = 1 if month[i] != month[i - 1] else nth[i - 1] + 1
        hold = [(i + 1 < n and month[i + 1] != month[i]) or 1 <= nth[i] <= 3 for i in range(n)]
        for i in range(n - 1):
            out[i] = {"SPY": 1.0} if hold[i + 1] else {}
    s = c[SECTORS]
    if rule == "R32":
        r = (s / s.shift(5) - 1).to_numpy()
        for i in range(n - 1):
            if week[i + 1] != week[i] and np.isfinite(r[i]).all():
                a = np.maximum(0, r[i].mean() - r[i])
                out[i] = {"SPY": 1.0} if a.sum() == 0 else {"SPY": .5} | dict(zip(SECTORS, .5 * a / a.sum()))
    if rule == "R33":
        r = s.pct_change(fill_method=None).to_numpy()
        for i in ends:
            if i >= 126 and np.isfinite(r[i - 125:i + 1]).all():
                out[i] = dict(zip(SECTORS, min_variance(r[i - 125:i + 1])))
    if rule == "R34":
        at = {month[i]: i for i in ends} | {month[-1]: n - 1}
        for i in ends:
            then = [m for m in (month[i] + 1 - 12 * k for k in range(1, 6)) if m in at and m - 1 in at]
            x = np.array([(s.iloc[at[m]] / s.iloc[at[m - 1]] - 1).to_numpy() for m in then])
            if len(x) == 5 and np.isfinite(x).all():
                out[i] = {SECTORS[j]: .25 for j in np.argsort(-x.mean(0), kind="stable")[:4]}
    if rule == "R35":
        spread = (c["^TNX"] - c["^IRX"]).groupby(month).mean()
        for i in ends:
            x = spread.get(month[i] - 6, np.nan)
            if np.isfinite(x) and np.isfinite(c.SHY.iloc[i]):
                out[i] = {"SHY": 1.0} if x < 0 else {"SPY": 1.0}
    return out


def simulate(rule, o, c, a, z, cost=.0002, delay=0, want=None) -> np.ndarray:
    """Account at each close of days a..z-1, starting from 1 before the first open. Bills earn the 13-week rate."""
    want = decisions(rule, o, c) if want is None else want
    names = sorted({f for w in want.values() for f in w})
    O, C, bill = o[names].to_numpy(), c[names].to_numpy(), (c["^IRX"].ffill() / 100 / 252).to_numpy()
    first = max(i for i in want if i < a)
    due = {a: want[first]} | {i + 1 + delay: w for i, w in want.items() if a <= i and i + 1 + delay < z}
    q, cash, out = np.zeros(len(names)), 1.0, []
    for t in range(a, z):
        if t > a:
            cash *= 1 + bill[t - 1]
        if t in due:
            w = np.array([due[t].get(f, 0.0) for f in names])
            px = O[t]
            held = np.where(q > 0, q * np.nan_to_num(px), 0.0)
            total = cash + held.sum()
            fee = 0.0
            for _ in range(20):
                fee = cost * np.abs(w * (total - fee) - held).sum()
            q = np.where(w > 0, w * (total - fee) / px, 0.0)
            cash = (total - fee) * (1 - w.sum())
            cash = max(cash, 0.0)
        out.append(cash + (q * np.where(q > 0, C[t], 0.0)).sum())
    return np.array(out)


def figures(eq) -> dict:
    e = np.append(1.0, eq)
    r = e[1:] / e[:-1] - 1
    k = max(int(len(r) * .05), 1)
    return {"cagr": e[-1] ** (252 / len(r)) - 1, "vol": r.std() * 252 ** .5, "drop": float((1 - e / np.maximum.accumulate(e)).max()), "tail": np.sort(r)[:k].mean(), "end": e[-1]}


def luck(diff, reps=100000, block=20, seed=7) -> float:
    """Chance of a mean daily lead this large if there were none. Stationary bootstrap."""
    g, x, n, over = np.random.default_rng(seed), diff - diff.mean(), len(diff), 0
    csum = np.append(0, np.cumsum(np.concatenate([x, x])))
    for _ in range(reps // 1000):
        k = int(n / block * 2.2) + 20
        length = np.minimum(g.geometric(1 / block, (1000, k)), n)
        start = g.integers(0, n, (1000, k))
        before = np.cumsum(length, 1) - length
        use = np.clip(n - before, 0, length)
        over += int(((csum[start + use] - csum[start]).sum(1) / n >= diff.mean()).sum())
    return (1 + over) / (reps // 1000 * 1000 + 1)


def study(folder):
    o, c = load(folder)
    days = np.asarray(c.index)
    out = {}
    for rule in START:
        want = decisions(rule, o, c)
        for name, x, y in (("1999-2015", START[rule], 20151231), ("2016-now", 20160104, 99999999), ("7 years", 20200102, 99999999)):
            a, z = int(np.searchsorted(days, x)), int(np.searchsorted(days, y, "right"))
            spy = c.SPY.to_numpy()[a:z] / o.SPY.iloc[a] * (1 - .0002)
            S, row, ok = figures(spy), {}, True
            for cost, delay in ((.0002, 0), (.0004, 0), (.0002, 1), (.0004, 1)):
                eq = simulate(rule, o, c, a, z, cost, delay, want)
                F = figures(eq)
                re, rs = (np.diff(np.append(1.0, e)) / np.append(1.0, e)[:-1] for e in (eq, spy))
                beta = float(np.cov(re, rs)[0, 1] / rs.var(ddof=1))
                good = [F["cagr"] > S["cagr"], F["vol"] <= S["vol"], F["drop"] <= S["drop"], beta <= 1, F["tail"] >= S["tail"]]
                ok &= all(good)
                row[f"{round(cost * 1e4)}bp+{delay}d"] = {k: round(float(v), 4) for k, v in F.items()} | {"beta": round(beta, 2), "passes": good}
                if (cost, delay) == (.0002, 0):
                    row["p"] = luck(np.log1p(re) - np.log1p(rs))
            out[rule, name] = {"from": int(days[a]), "to": int(days[z - 1]), "spy": {k: round(float(v), 4) for k, v in S.items()}, "all_gates": bool(ok)} | row
    return out


if __name__ == "__main__":
    for (rule, name), r in study(sys.argv[1]).items():
        b, s = r["2bp+0d"], r["spy"]
        print(f"{rule} {NAMES[rule]:45s} {name:10s} {r['from']}-{r['to']} rule {b['cagr']:.1%} drop {b['drop']:.0%} vol {b['vol']:.0%} | SPY {s['cagr']:.1%} drop {s['drop']:.0%} vol {s['vol']:.0%} | gates {r['all_gates']} p {r['p']:.3f} | worst case {r['4bp+1d']['cagr']:.1%}")
