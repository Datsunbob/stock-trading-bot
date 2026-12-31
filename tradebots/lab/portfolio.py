"""Portfolio backtests: decide at a close, trade at the next open, pay costs on everything bought and sold."""
import numpy as np
from numba import njit


def prepare(d: dict, failed=0.7, ended=1.0) -> dict:
    """Fill holes so a held stock always has a price. After its last trade it stays at its last close, less 30% if it was
    already collapsing, because the final payout on a failed stock is unknown.
    failed, ended: what is left of a collapsed stock and of any other one."""
    c, o = d["c"].copy(), d["o"].copy()
    n = len(c)
    last = np.array([np.flatnonzero(np.isfinite(x))[-1] for x in c.T])
    for j in range(c.shape[1]):
        x, i = c[:, j], last[j]
        ok = np.isfinite(x)
        fill = np.maximum.accumulate(np.where(ok, np.arange(n), 0))
        before = np.flatnonzero(ok)[0]
        o[:, j] = np.where(np.isfinite(o[:, j]) & ok, o[:, j], x[np.maximum(fill - (fill == np.arange(n)), 0)])
        x[:] = x[fill]
        o[:before, j] = np.nan
        x[:before] = np.nan
        left = failed if x[i] < 0.5 * np.nanmax(x[max(0, i - 60):i + 1]) else ended
        if i < n - 1 and left != 1:
            x[i + 1:] *= left
            o[i + 1:, j] = x[i + 1:]
    return d | {"pc": c, "po": o, "last": last, "live": np.isfinite(d["o"]) & np.isfinite(d["c"])}


@njit(cache=True)
def rebalance(O, C, live, when, idx, w, cost, delay, first):
    """when: the close each decision is made on. idx, w: columns and weights of each decision, padded with -1."""
    n, m = C.shape
    qty, want, held = np.zeros(m), np.zeros(m), np.zeros(m, np.int64)
    eq, turn, count, cash, k = np.ones(n), np.zeros(n), 0, 1.0, 0
    for t in range(first, n):
        while k < len(when) and when[k] + 1 + delay < t:
            k += 1
        if k < len(when) and when[k] + 1 + delay == t:
            value = cash
            for a in range(count):
                value += qty[held[a]] * O[t, held[a]]
            ids = held[:count].copy()
            new = idx[k][idx[k] >= 0]
            for a in range(len(new)):
                j, x = new[a], w[k, a]
                if not live[t, j]:  # no trading today: keep what is held, put the rest in the S&P 500 fund
                    have = min(x, qty[j] * O[t, j] / value)
                    want[0] += x - have
                    x = have
                want[j] += x
            both = np.unique(np.concatenate((ids, new, np.zeros(1, np.int64))))
            fee = 0.0
            for _ in range(6):
                total = 0.0
                for j in both:
                    total += cost[j] * abs(want[j] * (value - fee) - qty[j] * O[t, j])
                fee = total
            count, cash = 0, value - fee
            for j in both:
                target = want[j] * (value - fee)
                turn[t] += abs(target - qty[j] * O[t, j]) / value
                qty[j] = target / O[t, j]
                cash -= target
                want[j] = 0.0
                if qty[j] > 0:
                    held[count] = j
                    count += 1
            k += 1
        v = cash
        for a in range(count):
            v += qty[held[a]] * C[t, held[a]]
        eq[t] = v
    return eq, turn


@njit(cache=True)
def slots(O, C, live, start, picks, quota, hold, size, cost, delay, first, idle):
    """Buy each picked stock at the next open for 1/size of the account, sell it `hold` sessions later, and keep the rest in
    `idle`. start[t]:start[t+1] are the picks made at close t, best first, and quota[t] is the most that may be bought."""
    n, m = C.shape
    eq, turn = np.ones(n), np.zeros(n)
    ids, due, qty = np.full(size, -1), np.zeros(size, np.int64), np.zeros(size)
    base = 0.0
    for t in range(first, n):
        free, s = 0.0, t - 1 - delay
        whole = 1.0 if t == first else base * O[t, idle]
        for a in range(size):
            if ids[a] >= 0:
                whole += qty[a] * O[t, ids[a]]
        if t == first:
            free = 1.0
        for a in range(size):
            if ids[a] >= 0 and due[a] <= t:
                x = qty[a] * O[t, ids[a]]
                free += x * (1 - cost[ids[a]])
                turn[t] += x
                ids[a] = -1
        if s >= first - 1 and s >= 0:
            nav = free + base * O[t, idle]
            for a in range(size):
                if ids[a] >= 0:
                    nav += qty[a] * O[t, ids[a]]
            bought = 0
            for p in range(start[s], start[s + 1]):
                j, spot = picks[p], -1
                if bought >= quota[s] or not live[t, j]:
                    continue
                for a in range(size):
                    if ids[a] == j:
                        spot = -2
                        break
                    if ids[a] < 0 and spot == -1:
                        spot = a
                if spot < 0:
                    continue
                spend = nav / size
                if spend > free + base * O[t, idle] * (1 - cost[idle]):
                    spend = free + base * O[t, idle] * (1 - cost[idle])
                if spend <= 1e-9:
                    break
                if spend > free:
                    sell = (spend - free) / (1 - cost[idle])
                    base -= sell / O[t, idle]
                    turn[t] += sell
                    free = spend
                free -= spend
                bought += 1
                turn[t] += spend / (1 + cost[j])
                ids[spot], due[spot], qty[spot] = j, t + hold, spend / (1 + cost[j]) / O[t, j]
        if free > 1e-12:
            base += free / (1 + cost[idle]) / O[t, idle]
            turn[t] += free / (1 + cost[idle])
        v = base * C[t, idle]
        for a in range(size):
            if ids[a] >= 0:
                v += qty[a] * C[t, ids[a]]
        eq[t] = v
        turn[t] /= whole
    return eq, turn
