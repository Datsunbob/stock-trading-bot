"""Is a portfolio's result real? Which stocks made it, what is left without them, and whether it beat the index for its risk."""
import numpy as np

from .round1 import BIL, SPY


def explain(d, when, idx, w, eq, a, z) -> dict:
    """Between sessions a and z: a rough profit by stock, adding up each holding period's weight times return, before costs."""
    gain = {}
    for k in range(len(when)):
        s, e = max(when[k] + 1, a), min(when[k + 1] + 1 if k + 1 < len(when) else z - 1, z - 1)
        if s >= e:
            continue
        for j, x in zip(idx[k], w[k]):
            if j >= 5 and x > 0:
                gain[j] = gain.get(j, 0) + x * (d["po"][e, j] / d["po"][s, j] - 1)
    order = sorted(gain, key=lambda j: -gain[j])
    r, m, f = (np.diff(x[a - 1:z]) / x[a - 1:z - 1] for x in (eq, d["pc"][:, SPY], d["pc"][:, BIL]))
    X = np.column_stack([np.ones(len(r)), m - f])
    b, *_ = np.linalg.lstsq(X, r - f, rcond=None)
    u = r - f - X @ b
    lags = 10  # daily errors are related to each other
    g = X * u[:, None]
    S = g.T @ g + sum((1 - k / (lags + 1)) * (g[k:].T @ g[:-k] + g[:-k].T @ g[k:]) for k in range(1, lags + 1))
    V = np.linalg.inv(X.T @ X) @ S @ np.linalg.inv(X.T @ X)
    e = min(1, np.std(m, ddof=1) / np.std(r, ddof=1))  # share that swings as much as the index, the rest in T-bills
    same = np.prod(1 + e * r + (1 - e) * f) ** (252 / len(r)) - 1
    return {"stocks": len(gain), "top": [(str(d["ids"][j]), round(float(gain[j]), 2)) for j in order[:8]], "worst": [(str(d["ids"][j]), round(float(gain[j]), 2)) for j in order[-4:]], "sum": round(float(sum(gain.values())), 2),
            "alpha": float(b[0] * 252), "alpha_t": float(b[0] / V[0, 0] ** .5), "beta": float(b[1]), "same_swing_cagr": float(same)}


def years(eq, spy, dates) -> dict:
    out = {}
    for y in sorted({int(x) // 10000 for x in dates}):
        i = np.flatnonzero(dates // 10000 == y)
        if i[0] > 0 and eq[i[-1]] != 1.0:
            out[y] = (round(100 * float(eq[i[-1]] / eq[i[0] - 1] - 1), 1), round(100 * float(spy[i[-1]] / spy[i[0] - 1] - 1), 1))
    return out
