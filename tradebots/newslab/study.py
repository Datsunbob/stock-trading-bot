"""Scores news signals: how prices moved before and after each one, what a trader could still have earned, and how much of
that is more than chance. Rules were fixed with ChatGPT before any result was seen.

Train 2019-10 to 2022 picks each signal's direction and holding time. Select 2023 to 2024 picks the ten. The exam, 2025 on,
is looked at once."""
import gzip
import json
import pickle
from dataclasses import dataclass
from datetime import date

import numpy as np

from ..config import NY
from ..market import HALF_DAYS
from .prices import liquid

HOLDS = (0, 1, 3, 5, 10, 20)              # sessions after the entry day; 0 sells at that day's close
GRID = np.array([1, 7, 13, 25, 37, 49, 61, 73])  # orders go in at 9:35, 10:05, 10:35, then hourly to 15:35, in 5-minute slots after 9:30
WALL = (5, 10, 15, 30, 60, 120, 240)      # minutes after the news
COST = 0.0006                             # per side: spread, slippage and fees in liquid stocks
BORROW = 0.03                             # a year, on shorts
SPLITS = {"train": (date(2019, 10, 1), date(2023, 1, 1)), "select": (date(2023, 1, 1), date(2025, 1, 1)), "exam": (date(2025, 1, 1), date(2027, 1, 1)), "full": (date(2019, 10, 1), date(2027, 1, 1))}
MODES = ("fixed", "follow")               # one direction for every event, or the direction of the first reaction
MIN_TRADES, MIN_DAYS = 100, 50


@dataclass
class Clock:
    """Regular sessions, taken from SPY's own candles, in 5-minute slots since 1970."""
    day: np.ndarray    # ordinal
    open: np.ndarray   # slot of 9:30
    close: np.ndarray  # slot that begins at the close

    @classmethod
    def build(cls, days):
        from datetime import datetime
        o = [int(datetime.fromordinal(int(d)).replace(hour=9, minute=30, tzinfo=NY).timestamp()) // 300 for d in days]
        return cls(np.array(days), np.array(o), np.array([a + (42 if date.fromordinal(int(d)) in HALF_DAYS else 78) for a, d in zip(o, days)]))


def last_price(b, slot):
    """Close of the newest candle that ended by the start of `slot`. NaN when nothing traded for ten days before."""
    i = np.searchsorted(b["t"], slot) - 1
    ok = (i >= 0) & (slot - b["t"][np.maximum(i, 0)] <= 10 * 288)
    return np.where(ok, b["c"][np.maximum(i, 0)].astype(float), np.nan)


def fill_price(b, slot, wait=3):
    """Average price of the first candle that traded from `slot` on, within `wait` candles, and which candle it was."""
    i = np.searchsorted(b["t"], slot)
    j = np.minimum(i, len(b["t"]) - 1)
    ok = (i < len(b["t"])) & (b["t"][j] - slot < wait)
    return np.where(ok, b["w"][j].astype(float), np.nan), np.where(ok, b["t"][j], -1)


def betas(stock: dict, spy: dict) -> np.ndarray:
    """Link to SPY for each of the stock's days, from up to 252 daily returns ending five sessions earlier."""
    at = np.searchsorted(spy["day"], stock["day"])
    at = np.minimum(at, len(spy["day"]) - 1)
    x, y = np.log(spy["c"][at]), np.log(stock["c"])
    x, y = np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])
    s = [np.insert(np.cumsum(v), 0, 0) for v in (x, y, x * y, x * x)]
    n = len(x)
    hi = np.maximum(np.arange(n) - 4, 0)
    lo = np.maximum(hi - 252, 0)
    m = hi - lo
    sx, sy, sxy, sxx = (v[hi] - v[lo] for v in s)
    with np.errstate(all="ignore"):
        b = (sxy - sx * sy / m) / (sxx - sx * sx / m)
    return np.where((m >= 126) & np.isfinite(b), np.clip(b, -1, 4), np.nan)


def measure(times, b, spy5, clock, stock, spy) -> dict | None:
    """Every number we need for one stock's events. times: seconds at which the news could be read."""
    times = np.asarray(times, float)
    slot = np.ceil(times / 300).astype(int)              # the first candle that starts after the news
    before = np.floor(times / 300).astype(int)           # candles that ended before the news
    k = np.searchsorted(clock.close - 1, slot)           # session in which the order can fill
    good = (k >= 2) & (k < len(clock.day))
    k = np.clip(k, 2, len(clock.day) - 1)
    offset = np.maximum(slot - clock.open[k], 1)         # not in the first five minutes
    g = np.searchsorted(GRID, offset)
    late = (g == len(GRID)) | (GRID[np.minimum(g, len(GRID) - 1)] > clock.close[k] - clock.open[k] - 5)
    k = np.minimum(k + late, len(clock.day) - 1)
    entry = clock.open[k] + np.where(late, 1, GRID[np.minimum(g, len(GRID) - 1)])
    d = np.searchsorted(stock["day"], clock.day[k])
    # what could be known the evening before: the stock traded that day and is big enough. Whether it opens next morning is not
    last = np.minimum(d, len(stock["day"]) - 1)
    known = good & np.isin(clock.day[k - 1], stock["day"]) & liquid(stock)[last] & np.isfinite(stock["beta"][last])
    good &= (d < len(stock["day"]))
    d = np.minimum(d, len(stock["day"]) - 1)
    good &= (stock["day"][d] == clock.day[k]) & liquid(stock)[d]
    beta = stock["beta"][d]
    good &= np.isfinite(beta)

    def ab(p1, p0, m1, m0):
        with np.errstate(all="ignore"):
            return np.log(p1 / p0) - beta * np.log(m1 / m0)

    p0, m0 = last_price(b, before), last_price(spy5, before)
    # one session earlier: the same moment on the previous session's clock
    into = np.clip(before - clock.open[k], 0, clock.close[k] - clock.open[k])
    past = np.where(before <= clock.open[k], clock.close[k - 2], np.minimum(clock.open[k - 1] + into, clock.close[k - 1]))
    out = {"pre": ab(p0, last_price(b, past), m0, last_price(spy5, past))}
    for w in WALL:
        at = np.floor((times + 60 * w) / 300).astype(int)
        out[f"w{w}"] = ab(last_price(b, at), p0, last_price(spy5, at), m0)
    # one full session of trading after the news
    end = np.where(slot <= clock.open[k], clock.close[k], np.minimum(clock.open[np.minimum(k + 1, len(clock.day) - 1)] + np.maximum(slot - clock.open[k], 0), clock.close[np.minimum(k + 1, len(clock.day) - 1)]))
    out["day"] = ab(last_price(b, end), p0, last_price(spy5, end), m0)
    pe, at = fill_price(b, entry, 1)
    me, _ = fill_price(spy5, np.where(at >= 0, at, entry))
    good &= (at >= 0) & (at < clock.close[k])
    out["gap"] = ab(pe, p0, me, m0)                       # gone before we can buy
    out["react"] = ab(last_price(b, entry), p0, last_price(spy5, entry), m0)  # known when the order is sent
    for h in HOLDS:
        x = np.minimum(k + h, len(clock.day) - 1)
        full = (k + h < len(clock.day)) & ((h > 0) | (clock.close[k] - at >= 6))
        # a stock that stopped trading is sold at its last price
        i = np.searchsorted(b["t"], clock.close[x]) - 1
        px = np.where((i >= 0) & full, b["c"][np.maximum(i, 0)].astype(float), np.nan)
        mx = last_price(spy5, clock.close[x])
        out[f"h{h}"] = (px / pe - 1) - beta * (mx / me - 1)  # plain returns: a log return turned round flatters every short
        out[f"x{h}"] = clock.close[x]
        out[f"r{h}"] = px / pe - 1
    vol = stock["vol"][d]
    out["stale"] = np.abs(out["pre"]) > 3 * vol
    return {n: v for n, v in out.items()} | {"good": good & np.isfinite(out["gap"]), "known": known, "k": k, "entry": np.where(at >= 0, at, entry), "price": pe, "day_no": clock.day[k], "vol": vol}


def prepare(stock, spy):
    at = np.minimum(np.searchsorted(spy["day"], stock["day"]), len(spy["day"]) - 1)
    stock["beta"] = betas(stock, spy)
    c = np.diff(np.log(stock["c"]), prepend=np.nan) - np.nan_to_num(stock["beta"], nan=1.0) * np.diff(np.log(spy["c"][at]), prepend=np.nan)
    c = np.nan_to_num(c)
    n = np.arange(len(c))
    s1, s2 = np.insert(np.cumsum(c), 0, 0), np.insert(np.cumsum(c * c), 0, 0)
    lo = np.maximum(n - 60, 0)
    m = np.maximum(n - lo, 1)
    stock["vol"] = np.sqrt(np.maximum((s2[n] - s2[lo]) / m - ((s1[n] - s1[lo]) / m) ** 2, 1e-8))
    return stock


def load_five(root, s):
    with np.load(root / "five" / f"{s}.npz") as z:
        return {k: z[k] for k in z.files}


def load_grid(root, clock, bars) -> dict:
    """{stock: candles}: the candle before each order time, the one at it, and the day's closing price as a last candle that
    cannot be bought."""
    found = {}
    for path in sorted((root / "grid").glob("*.pkl")):
        with open(path, "rb") as f:
            for s, rows in pickle.load(f).items():
                found.setdefault(s, []).append(rows)
    out = {}
    for s, parts in found.items():
        m, x = np.concatenate(parts), bars[s]
        k = np.searchsorted(clock.day, x["day"])
        ok = (k < len(clock.day)) & (clock.day[np.minimum(k, len(clock.day) - 1)] == x["day"])
        ends = np.stack([clock.close[k[ok]] - 1, x["c"][ok], np.full(ok.sum(), np.nan)], axis=1)
        m = np.concatenate([m, ends])
        _, at = np.unique(m[:, 0], return_index=True)
        out[s] = {"t": m[at, 0].astype(np.int64), "c": m[at, 1], "w": m[at, 2]}
    return out


def tabulate(root, events: list, placebo=5, seed=1, early=False) -> dict:
    """All measurements as columns, real events first, then the same stocks and clock times on other days (`fake`). With
    `early`, also the events whose usual order found no trade the next morning; column `ok` tells them apart."""
    with open(root / "daily.pkl", "rb") as f:
        bars = pickle.load(f)["bars"]
    spy = bars["SPY"]
    first = date(2019, 9, 1).toordinal()
    clock = Clock.build(spy["day"][spy["day"] >= first])
    by, once = {}, set()
    for n, e in enumerate(sorted(events, key=lambda e: e[0])):  # the first of the day is enough
        key = (e[1], e[2], int(e[0] - 4 * 3600) // 86400)
        if key not in once:
            once.add(key)
            by.setdefault(e[1], []).append((*e[:3], e[3] if len(e) > 3 else str(n)))
    g, parts = np.random.default_rng(seed), []
    names = sorted({e[2] for e in events})
    code, origins = {n: i for i, n in enumerate(names)}, {}
    grid = load_grid(root, clock, bars)
    spy5 = grid["SPY"]  # sampled at the same moments as the stocks, so the comparison is like for like
    symbols = sorted(s for s in by if s in grid)
    for si, s in enumerate(symbols):
        b = grid[s]
        if si % 200 == 0:
            print(f"Study: measuring stock {si:,} of {len(symbols):,}", flush=True)
        if len(b["t"]) < 500:
            continue
        stock = prepare(bars[s], spy)
        t = np.array([e[0] for e in by[s]], float)
        sig = np.array([code[e[2]] for e in by[s]])
        origin = np.array([origins.setdefault(e[3], len(origins)) for e in by[s]])
        sets = [(t, 0)]
        for r in range(placebo):  # same clock time, 10 to 120 days away, never within two days of the same signal
            move = g.integers(10, 121, len(t)) * g.choice((-1, 1), len(t))
            fake = t + 86400 * (move // 7 * 7)  # whole weeks keep the weekday
            mine = {c: t[sig == c] for c in np.unique(sig)}  # another real event of the same signal within two days spoils it
            near = np.array([np.abs(mine[c] - f).min() < 2 * 86400 for c, f in zip(sig, fake)])
            sets.append((np.where(near, np.nan, fake), r + 1))
        for times, r in sets:
            ok = np.isfinite(times)
            if not ok.any():
                continue
            m = measure(times[ok], b, spy5, clock, stock, spy)
            m["ok"], known = m.pop("good"), m.pop("known")
            keep = m["ok"] | known if early else m["ok"]
            parts.append({k: v[keep] for k, v in m.items()} | {"sig": sig[ok][keep], "origin": origin[ok][keep], "sym": np.full(keep.sum(), si), "t": times[ok][keep], "fake": np.full(keep.sum(), r)})
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return out | {"names": names, "symbols": symbols, "clock": clock, "spy5": spy5}


# ---------------------------------------------------------------- statistics

def once_a_day(x) -> np.ndarray:
    """Index of the first event per signal, stock and session: ten headlines on one story are one event."""
    order = np.lexsort((x["t"], x["day_no"], x["sym"], x["sig"], x["fake"]))
    key = np.stack([x[k][order] for k in ("fake", "sig", "sym", "day_no")])
    return np.sort(order[np.insert((np.diff(key) != 0).any(axis=0), 0, True)])


def clustered(y, day, block=40) -> tuple[float, float]:
    """Mean, and its error when blocks of sessions, not single trades, are the independent observations."""
    if len(y) < 2:
        return float("nan"), float("nan")
    _, at = np.unique(day // int(block * 7 / 5), return_inverse=True)
    m = y.mean()
    s = np.bincount(at, y - m)
    n = len(s)
    return float(m), float(np.sqrt((s ** 2).sum() * n / max(n - 1, 1)) / len(y))


def net(x, i, mode, sign, h):
    """Return above the market after costs, trading in the learned direction."""
    d = sign * (np.sign(x["react"][i]) if mode == "follow" else 1.0)
    held = (x[f"x{h}"][i] - x["entry"][i]) / 288 / 365
    return d * x[f"h{h}"][i] - 2 * COST - np.where(d < 0, BORROW * held, 0), d


def within(x, i, split, h):
    """Events that enter and leave inside one period, so no result leaks across a boundary."""
    a, z = (d.toordinal() for d in SPLITS[split])
    days = np.append(x["clock"].day, np.full(max(HOLDS) + 1, 10 ** 7))
    side = np.isfinite(x["react"][i]) & (x["react"][i] != 0)  # no first reaction, no order in "follow" mode; dropped in both so they compare
    return i[(x["day_no"][i] >= a) & (days[x["k"][i] + h] < z) & np.isfinite(x[f"h{h}"][i]) & side]


def learn(x, i) -> dict | None:
    """Direction, mode and holding time with the best t-value on the training years. Nothing later is read."""
    best = None
    for h in HOLDS:
        j = within(x, i, "train", h)
        if len(j) < MIN_TRADES:
            continue
        for mode in MODES:
            for sign in (1, -1):
                y, _ = net(x, j, mode, sign, h)
                m, e = clustered(y, x["day_no"][j])
                if e > 0 and (best is None or m / e > best["t"]):
                    best = {"mode": mode, "sign": sign, "hold": h, "t": m / e, "train": m, "train_n": len(j)}
    return best


def speed(x, i, mode, sign) -> dict:
    """Did prices move before the news, and how fast afterwards?"""
    d = sign * (np.sign(x["react"][i]) if mode == "follow" else 1.0)
    ok = np.isfinite(x["pre"][i]) & np.isfinite(x["day"][i])
    i, d = i[ok], (d[ok] if np.ndim(d) else d)
    if len(i) < 20:
        return {}
    fall = np.nanmean
    path = np.array([fall(d * x[f"w{w}"][i]) for w in WALL] + [fall(d * x["day"][i])])
    size = np.array([fall(np.abs(x[f"w{w}"][i])) for w in WALL] + [fall(np.abs(x["day"][i]))])
    pre, after = float(fall(d * x["pre"][i])), float(path[-1])
    t50 = None
    if after > 0:
        marks = np.insert(np.array(WALL + (390,), float), 0, 0)
        p = np.insert(path, 0, 0)
        j = int(np.argmax(p >= after / 2))
        t50 = float(marks[j - 1] + (after / 2 - p[j - 1]) / (p[j] - p[j - 1]) * (marks[j] - marks[j - 1])) if j else 0.0
    return {"pre": pre, "after": after, "early_share": abs(pre) / (abs(pre) + abs(after)) if pre or after else None, "half_minutes": t50,
            "path": [round(float(v), 6) for v in path], "size": [round(float(v), 6) for v in size], "lost_before_entry": float(fall(d * x["gap"][i]))}


def benjamini_yekutieli(p, q=0.05):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    line = q * np.arange(1, n + 1) / (n * (1 / np.arange(1, n + 1)).sum())
    hit = np.flatnonzero(p[order] <= line)
    out = np.zeros(n, bool)
    if len(hit):
        out[order[:hit[-1] + 1]] = True
    return out


def load_events(root) -> list:
    out = []
    for f in sorted(root.glob("*_events.json.gz")):
        with gzip.open(f, "rt") as z:
            out += json.load(z)
    return out
