"""Candles from 5 seconds to 4 hours: history, backtests, and live paper bots fed by the trade stream.

Alpaca has no bars under one minute, so 5 to 45 second candles are built from individual IEX trades, the same
feed the live stream uses. Positions on candles up to 1 hour close before the day ends. On 2, 3 and 4 hour candles a day
has only two to four of them, so those hold overnight at no more than 2x and pay financing.
"""
import asyncio
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date, datetime, timedelta
from multiprocessing import get_context

import httpx
import numpy as np
import pandas as pd
from numba import njit

from . import config, data, market
from .config import NY
from .engine import BORROW_RATE, LEVERAGED_BOOK, LONG_BOOK, MARGIN_RATE, Terms, liquidation_price
from .strategies import BY_ID, STRATEGIES, Bars

log = logging.getLogger("fast")
SYMBOLS = """SPY QQQ IWM SMH SOXL TQQQ SQQQ NVDA TSLA AAPL AMD META AMZN MSFT GOOGL AVGO PLTR MU INTC COIN HOOD MSTR SMCI
    MRVL NFLX SNDK CRWV ORCL APP MRNA""".split()  # 30, the most a free account may stream
SECONDS = [5, 15, 30, 45]
MINUTES = [1, 2, 3, 5, 10, 15, 30, 45, 60, 120, 180, 240]
SIZES = SECONDS + [60 * m for m in MINUTES]
RULES = [s for s in STRATEGIES if s.style == "swing"]  # these work on any candle; day rules need yesterday's bar
LEVERAGED_FUNDS = {"SOXL", "TQQQ", "SQQQ"}
HOLD = 7200  # candles this long or longer hold overnight
TRADE_DAYS = 20
WARMUP = 260  # candles before a rule may trade, in tests and live
KEEP = 700  # candles a live rule looks back over
VERSION = 2
MINUTE_FILE = f"minutes{config.YEARS}"


def label(size: int) -> str:
    return f"{size}s" if size < 60 else f"{size // 60}m" if size < 3600 else f"{size // 3600}h"


def terms(symbol: str) -> Terms:
    return Terms(0.0002, 1.0, 0.0002, 0.75, 0.90) if symbol in LEVERAGED_FUNDS else Terms(0.0002, slip=0.0002)


def exposure(book: str, symbol: str, size: int) -> dict:
    if book == LONG_BOOK:
        return {1: 1.0, -1: 0.0}
    top = terms(symbol).max_leverage
    return {1: min(2.0 if size >= HOLD else 3.0, top), -1: min(2.0, top)}


@njit(cache=True)
def financing(side, qty, price, equity, nights):
    """Interest on borrowed cash for longs, stock borrow for shorts."""
    owed = max(qty * price - equity, 0.0) * MARGIN_RATE if side > 0 else qty * price * BORROW_RATE
    return owed * nights / 365


# ---------------------------------------------------------------- candles

def session_seconds(ts: np.ndarray):
    """Day number and seconds after 9:30 New York for each time. The clock offset is looked up once per UTC day."""
    utc_day = (ts // 86400).astype(np.int64)
    days, back = np.unique(utc_day, return_inverse=True)
    offset = np.array([datetime.fromtimestamp(int(d) * 86400 + 64800, NY).utcoffset().total_seconds() for d in days])[back]
    local = ts + offset
    return (local // 86400).astype(np.int64), local % 86400 - 34200


def resample(b: dict, size: int) -> dict:
    """Bigger candles anchored at 9:30. `t` is the start of each candle in epoch seconds."""
    day, sec = session_seconds(b["t"])
    key = day * 100000 + (sec // size).astype(np.int64)
    edge = np.flatnonzero(np.diff(key, prepend=-1))
    if not len(edge):
        return {k: x[:0] for k, x in b.items()}
    last = np.append(edge[1:], len(key)) - 1
    return {"t": b["t"][edge] - sec[edge] % size, "o": b["o"][edge], "h": np.maximum.reduceat(b["h"], edge), "l": np.minimum.reduceat(b["l"], edge),
            "c": b["c"][last], "v": np.add.reduceat(b["v"], edge)}


def five_second_bars(t: np.ndarray, p: np.ndarray, v: np.ndarray, close: float) -> dict:
    """One session of trades as 5-second candles. Slots without a trade are left out."""
    _, sec = session_seconds(t)
    ok = (sec >= 0) & (sec < close)
    return resample({"t": t[ok], "o": p[ok], "h": p[ok], "l": p[ok], "c": p[ok], "v": v[ok]}, 5)


def closing_second(day: np.ndarray) -> np.ndarray:
    return np.where(np.isin(day, [d.toordinal() - 719163 for d in market.HALF_DAYS]), 12600, 23400)


def fill_quiet(b: dict, size: int) -> dict:
    """Add a flat, zero-volume candle for every slot without a trade, up to the close. Nothing may fill in those."""
    if not len(b["t"]):
        return b
    day, sec = session_seconds(b["t"])
    slot = np.round(sec / size).astype(int)
    first = np.flatnonzero(np.diff(day, prepend=-1))
    last = np.append(first[1:], len(day)) - 1
    count = -(-closing_second(day[first]) // size) - slot[first]
    src, extra = [], []
    for i, j, k in zip(first, last, count):
        want = slot[i] + np.arange(max(k, slot[j] - slot[i] + 1))
        at = i + np.searchsorted(slot[i:j + 1], want, "right") - 1
        src.append(at); extra.append(want - slot[at])
    src, extra = np.concatenate(src), np.concatenate(extra)
    real, c = extra == 0, b["c"][src]
    return {"t": b["t"][src] + extra * float(size), "o": np.where(real, b["o"][src], c), "h": np.where(real, b["h"][src], c), "l": np.where(real, b["l"][src], c), "c": c, "v": np.where(real, b["v"][src], 0.0)}


def candles(raw: dict, size: int) -> dict:
    b = resample(raw, size)
    return fill_quiet(b, size) if size < 60 else b


# ---------------------------------------------------------------- backtest

@njit(cache=True)
def _curve(day, o, h, l, c, v, ok, limit, h_new, l_new, h_pre, l_pre, o_pre, atr, el, xl, es, xs, k_stop, k_target, max_hold, lev_l, lev_s, cost, slip, ml, ms, cut, hold=False, warmup=WARMUP):
    """Signals at a candle's close fill at the next candle's open the same day. Flat by the last candle,
    unless `hold`.
    ok: whether an order could fill at this candle's open. limit: the furthest an entry may be from the last close.
    cost and slip: per candle. h_new and l_new: high and low from the moment an order at the open fills, for new positions.
    h_pre and l_pre: high and low before that moment, for positions already open (-inf and inf if there is no wait).
    o_pre: the first price then.
    Returns stats for the days before `cut` and from it on (return, Sharpe, drawdown, trades, wins) and the account's
    value at each close."""
    n = len(c)
    out = np.zeros((2, 5))
    path, k = np.ones(n), 0
    cash, side, entry, qty, base, stop, target, held, blocked = 1.0, 0, 0.0, 0.0, 1.0, 0.0, 0.0, 0, 0
    peak = np.ones(2)
    start = np.ones(2)
    ends = np.ones(2)
    total, square, days = np.zeros(2), np.zeros(2), np.zeros(2)
    opened = 1.0
    seen = np.zeros(2)
    for t in range(1, n):
        w = 1 if day[t] >= cut else 0
        fresh = day[t] != day[t - 1]
        final = t == n - 1 or day[t + 1] != day[t]
        flat = t == n - 1 if hold else final
        if fresh and side != 0:
            cash -= financing(side, qty, c[t - 1], cash + side * qty * (c[t - 1] - entry), day[t] - day[t - 1])
        if seen[w] == 0:
            seen[w], start[w], peak[w], ends[w] = 1, opened, opened, opened
            base = opened  # a carried trade counts as won here only if it gains from here
        ready = t > warmup
        if (blocked == 1 and not el[t - 1]) or (blocked == -1 and not es[t - 1]):
            blocked = 0
        trade = v[t] > 0  # no trade in this candle, nothing can fill
        fill = 0.0
        if side != 0 and trade:  # a stop or target reached before a delayed order comes first
            liq = liquidation_price(entry, side, qty, cash, ml, ms)
            level = max(stop, liq) if side > 0 else min(stop, liq)
            worst, best = (l_pre[t], h_pre[t]) if side > 0 else (h_pre[t], l_pre[t])
            if side * (worst - level) <= 0:
                fill, blocked = (o_pre[t] if side * (o_pre[t] - level) < 0 else level) * (1 - side * slip[t]), side
            elif target > 0 and side * (best - target) >= 0:
                fill, blocked = target, side
        if side != 0 and fill == 0 and trade and ok[t]:
            liq = liquidation_price(entry, side, qty, cash, ml, ms)
            level = max(stop, liq) if side > 0 else min(stop, liq)
            if side * (o[t] - level) <= 0:  # opened through the stop
                fill, blocked = o[t] * (1 - side * slip[t]), side
            elif target > 0 and side * (o[t] - target) >= 0:
                fill, blocked = o[t] if fresh else target, side
            elif (xl[t - 1] if side > 0 else xs[t - 1]) or (max_hold > 0 and held >= max_hold):
                fill = o[t]
        for phase in range(2):
            if fill > 0:
                cash = max(cash + side * qty * (fill - entry) - qty * fill * cost[t], 0.0)
                out[w, 3] += 1
                out[w, 4] += cash > base
                side, fill = 0, 0.0
            if phase == 1:
                break
            if side == 0 and ready and trade and ok[t] and (hold or not (fresh or final)) and cash > 0.02 and atr[t - 1] > 0:
                want = 1 if (lev_l > 0 and el[t - 1] and blocked != 1) else -1 if (lev_s > 0 and es[t - 1] and blocked != -1) else 0
                if want != 0 and want * (o[t] - c[t - 1]) <= limit[t] * c[t - 1]:
                    side, entry, base, held = want, o[t], cash, 0
                    lev = lev_l if side > 0 else lev_s
                    qty = lev * cash / (entry * (1 + lev * cost[t]))
                    cash -= qty * entry * cost[t]
                    stop = entry - side * k_stop * atr[t - 1]
                    target = entry + side * k_target * atr[t - 1] if k_target > 0 else 0.0
            if side != 0:
                held += 1
                liq = liquidation_price(entry, side, qty, cash, ml, ms)
                level = max(stop, liq) if side > 0 else min(stop, liq)
                hi, lo = (h_new[t], l_new[t]) if held == 1 else (h[t], l[t])
                worst, best = (lo, hi) if side > 0 else (hi, lo)
                if trade and side * (worst - level) <= 0:  # the order inside a candle is unknown, so assume the worse one
                    if not ok[t] and side * (o[t] - level) <= 0:
                        level = worst  # it opened beyond the stop at a time when nothing could be sold
                    fill, blocked = level * (1 - side * slip[t]), side
                elif trade and target > 0 and side * (best - target) >= 0:
                    fill, blocked = target, side
                elif flat:
                    fill = c[t]
        if final:
            equity = max(cash + side * qty * (c[t] - entry), 0.0) if side != 0 else cash
            peak[w] = max(peak[w], equity)
            if peak[w] > 0:
                out[w, 2] = max(out[w, 2], 1 - equity / peak[w])
            r = equity / opened - 1 if opened > 0 else 0.0
            total[w] += r
            square[w] += r * r
            days[w] += 1
            opened, ends[w] = equity, equity
            path[k] = equity
            k += 1
    for w in range(2):
        if days[w] > 0 and start[w] > 0:
            mean = total[w] / days[w]
            sd = np.sqrt(max(square[w] / days[w] - mean * mean, 0.0))
            out[w, 0] = ends[w] / start[w] - 1
            out[w, 1] = mean / sd * np.sqrt(252.0) if sd > 1e-12 else 0.0
    return out, path[:k]


def run_curve(day, o, h, l, c, v, atr, el, xl, es, xs, k_stop, k_target, max_hold, lev_l, lev_s, cost, slip, *rest):
    """The regular session: every candle with a trade can fill, and the cost is the same all day."""
    n = len(c)
    return _curve(day, o, h, l, c, v, np.ones(n, np.bool_), np.full(n, np.inf), h, l, np.full(n, -np.inf), np.full(n, np.inf), o, atr, el, xl, es, xs, k_stop, k_target, max_hold, lev_l, lev_s, np.full(n, float(cost)), np.full(n, float(slip)), *rest)


def run_intraday(*a):
    return run_curve(*a)[0]


def scramble(b: dict, day, slot, block, rng) -> dict:
    """Each candle's gap and body, drawn from another day at the same time of day and in the same test period. Drift, costs
    and the daily rhythm survive. Anything a rule could learn from earlier candles does not."""
    pc = np.concatenate([[b["o"][0]], b["c"][:-1]])
    at = np.arange(len(pc))
    for key in np.unique(slot * 2 + block):
        i = np.flatnonzero(slot * 2 + block == key)
        at[i] = rng.permutation(i)
    gap, body = (b["o"] / pc)[at], {k: (b[k] / b["o"])[at] for k in "hlc"}
    close = b["o"][0] * np.cumprod(gap * body["c"])
    o = np.concatenate([[b["o"][0]], close[:-1]]) * gap
    return {"t": b["t"], "o": o, "v": b["v"][at]} | {k: body[k] * o for k in "hlc"}


def test_symbol(job) -> list:
    """All rules, books and candle sizes from one source file. The job may also hold a seed for
    scrambled prices and an extra cost per side."""
    symbol, path, sizes, seed, extra = (*job, None, None)[:5]
    with np.load(path.with_name(path.name.replace(symbol + ".", "SPY.", 1))) as z:
        st, sc, so = (z[k].astype(np.float64) for k in "tco")
    sday, _ = session_seconds(st)
    ends = np.append(np.flatnonzero(np.diff(sday)), len(sday) - 1)
    spy_days, spy_close = sday[ends], np.concatenate([[so[0]], sc[ends]])  # spy_close[k] is the close before spy_days[k]
    with np.load(path) as z:
        raw = {k: z[k].astype(np.float64) for k in z.files}
    rows = []
    for size in sizes:
        b = candles(raw, size)
        if len(b["c"]) < 300:
            continue
        day, second = session_seconds(b["t"])
        days = np.unique(day)
        if len(days) < 250:  # too short to split by year
            cut = days[int(len(days) * 0.75)]
        else:
            year = datetime.fromtimestamp(float(b["t"][-1]), NY).year
            cut = date(year, 1, 1).toordinal() - 719163
            if (days >= cut).sum() < 120:  # early in a year, last year is still the recent one
                cut = date(year - 1, 1, 1).toordinal() - 719163
        a, m, e = np.searchsorted(spy_days, days[0]), np.searchsorted(spy_days, cut), np.searchsorted(spy_days, days[-1], "right")
        index = [spy_close[max(m, a)] / spy_close[a] - 1, spy_close[e] / spy_close[max(m, a)] - 1]
        path_ = spy_close[a:e + 1]
        index.append(float((1 - path_ / np.maximum.accumulate(path_)).max()))
        if seed is not None:
            b = scramble(b, day, second.astype(int) // size, (day >= cut).astype(int), np.random.default_rng([seed, size, SYMBOLS.index(symbol)]))
        bars, tm = Bars(*(b[k] for k in "ohlcv")), terms(symbol)
        tm = replace(tm, cost=tm.cost + (extra or 0.0))
        atr = bars.atr()
        for s in RULES:
            with np.errstate(all="ignore"):
                sig = s.rule(bars)
            for book in (LONG_BOOK, LEVERAGED_BOOK):
                lev = exposure(book, symbol, size)
                r = run_intraday(day, bars.o, bars.h, bars.l, bars.c, bars.v, atr, *sig, s.stop_atr, s.target_atr, s.max_hold, lev[1], lev[-1], tm.cost, tm.slip, tm.maint_long, tm.maint_short, cut, size >= HOLD)
                rows.append((symbol, size, book, s.id, len(days), int((days >= cut).sum()), *r[0], *r[1], *index))
    return rows


COLUMNS = ["ticker", "size", "book", "strategy", "days", "recent_days"] + [f"{w}_{k}" for w in ("prior", "recent") for k in ("ret", "sharpe", "mdd", "trades", "wins")] + ["spy_prior", "spy_recent", "spy_mdd"]


def test_all(folder, workers=None) -> pd.DataFrame:
    jobs = [(s, folder / f"{s}.{kind}.npz", sizes) for kind, sizes in (("trades", SECONDS), (MINUTE_FILE, [60 * m for m in MINUTES])) for s in SYMBOLS if (folder / f"{s}.{kind}.npz").exists()]
    with ProcessPoolExecutor(workers or 4, get_context("spawn")) as pool:
        rows = [r for part in pool.map(test_symbol, jobs) for r in part]
    return judge(rows)


def judge(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["profitable"] = (df.prior_ret > 0) & (df.recent_ret > 0) & (df.prior_trades >= 10) & (df.recent_trades >= 5)
    df["beats_spy"] = df.profitable & (df.prior_ret > df.spy_prior) & (df.recent_ret > df.spy_recent)
    return df


def luck(folder, seeds=20, workers=4) -> list:
    """The slower candles on real prices and on scrambled ones, per size and book. A real edge shows as more winners, and a
    higher repeat rate, than nearly every scrambled run."""
    sizes = [60 * m for m in MINUTES if m >= 45]
    jobs = [(s, folder / f"{s}.{MINUTE_FILE}.npz", sizes, seed) for seed in (None, *range(seeds)) for s in SYMBOLS if (folder / f"{s}.{MINUTE_FILE}.npz").exists()]
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        runs = {}
        for job, rows in zip(jobs, pool.map(test_symbol, jobs)):
            runs.setdefault(job[3], []).extend(rows)

    def score(df):
        df = pd.concat([df, df.assign(size=0)])  # size 0 is every size together
        out = {}
        for key, g in df.groupby(["size", "book"]):
            before, best = g[(g.prior_ret > 0) & (g.prior_trades >= 10)], g[g.prior_trades >= 10].nlargest(max(20, len(g) // 20), "prior_ret")
            out[key] = {"profitable": int(g.profitable.sum()), "beats_spy": int(g.beats_spy.sum()), "repeat_rate": float(before.profitable.mean()) if len(before) else np.nan,
                        "best_later": float(best.recent_ret.mean() - g.recent_ret.mean())}
        return out
    scores = {k: score(judge(r)) for k, r in runs.items()}
    real, chance, out = scores.pop(None), list(scores.values()), []
    for key, x in real.items():
        row = {"candle": label(key[0]) if key[0] else "All", "book": key[1]}
        for m, v in x.items():
            c = np.array([s[key][m] for s in chance if key in s], float)
            c = c[np.isfinite(c)]
            row[m] = {"real": v, "scrambled": float(c.mean()), "low": float(c.min()), "high": float(c.max()), "runs_as_good": int((c >= v).sum()), "runs": len(c)} if len(c) else {"real": v}
        out.append(row)
    return out


def summarize(df) -> list:
    """Per candle size: how often a pair that made money earlier did so again in the later period, which played no part in
    picking it, against how often any pair did."""
    out = []
    for (size, book), g in df.groupby(["size", "book"]):
        before = g[(g.prior_ret > 0) & (g.prior_trades >= 10)]
        out.append({"candle": label(size), "size": int(size), "book": book, "days": int(g.days.median()), "recent_days": int(g.recent_days.median()), "tested": len(g), "profitable_before": len(before), "profitable_both": int(g.profitable.sum()), "beats_spy": int(g.beats_spy.sum()), "beat_before": int(((g.prior_ret > g.spy_prior) & (g.prior_trades >= 10)).sum()), "beat_any": float((g.recent_ret > g.spy_recent).mean()),
                    "repeat_rate": float(before.profitable.mean()) if len(before) else None, "any_rate": float(((g.recent_ret > 0) & (g.recent_trades >= 5)).mean()), "median_after": float(before.recent_ret.median()) if len(before) else None,
                    "trades_per_day": float(((g.prior_trades + g.recent_trades) / g.days).median())})
    return out


# ---------------------------------------------------------------- history

async def _pages(client, url, params):
    token = None
    while True:
        try:
            r = await client.get(url, params=params | ({"page_token": token} if token else {}), headers=data._alpaca_headers())
        except httpx.TransportError:
            await asyncio.sleep(3)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            await asyncio.sleep(3)
            continue
        r.raise_for_status()
        body = await asyncio.to_thread(json.loads, r.content)
        yield body
        token = body.get("next_page_token")
        if not token:
            return


def _epoch(times) -> np.ndarray:
    return np.array([t.rstrip("Z") for t in times], dtype="datetime64[ns]").astype(np.int64) / 1e9


def _minutes(rows) -> dict:
    b = {"t": _epoch([x["t"] for x in rows])} | {k: np.array([x[k] for x in rows], dtype=np.float64) for k in "ohlcv"}
    day, sec = session_seconds(b["t"])
    ok = (sec >= 0) & (sec < closing_second(day))
    return {k: x[ok] for k, x in b.items()}


async def download(client, folder, progress, last):
    """One-minute bars for the full test, and IEX trades for the last few weeks. Only new days are fetched again."""
    folder.mkdir(parents=True, exist_ok=True)
    gate, left = asyncio.Semaphore(4), [2 * len(SYMBOLS)]
    now = datetime.now(NY)
    end = market.hours(last)[1].isoformat()  # finished sessions only

    async def minutes(symbol):
        path = folder / f"{symbol}.{MINUTE_FILE}.npz"
        old, start = None, now - timedelta(days=int(365.25 * config.YEARS))
        if path.exists():
            with np.load(path) as z:
                old = {k: z[k] for k in z.files}
            start = datetime.fromtimestamp(float(old["t"][-1]) - 5 * 86400, NY)
        for attempt in range(2):
            rows = []
            async for body in _pages(client, f"{data._ALPACA}/{symbol}/bars", {"timeframe": "1Min", "start": start.isoformat(), "end": end, "limit": 10000, "adjustment": "all", "feed": "sip"}):
                rows += body.get("bars") or []
            new = await asyncio.to_thread(_minutes, rows) if rows else None
            if old is None or new is None or not len(new["t"]):
                break
            i = np.searchsorted(old["t"], new["t"][0])
            if i < len(old["t"]) and abs(old["c"][i] / new["c"][0] - 1) < 1e-4:
                new = {k: np.concatenate([old[k][:i], new[k]]) for k in new}
                break
            old, start = None, now - timedelta(days=int(365.25 * config.YEARS))  # a split or dividend re-priced everything
        if new is not None and len(new["t"]):
            await asyncio.to_thread(np.savez, path, **new)

    async def trades(symbol):
        path = folder / f"{symbol}.trades.npz"
        days = [last]
        while len(days) < TRADE_DAYS:
            days.append(market.previous_session(days[-1]))
        have = {}
        if path.exists():
            with np.load(path) as z:
                b = {k: z[k] for k in z.files}
            day, _ = session_seconds(b["t"])
            have = {int(k): {x: y[day == k] for x, y in b.items()} for k in np.unique(day)}
        parts = []
        for d in sorted(days):
            key = d.toordinal() - 719163
            if key not in have:
                a, z = market.hours(d)
                t, p, v = [], [], []
                async for body in _pages(client, f"{data._ALPACA}/{symbol}/trades", {"start": a.isoformat(), "end": z.isoformat(), "limit": 10000, "feed": "iex"}):
                    for x in body.get("trades") or []:
                        t.append(x["t"]); p.append(x["p"]); v.append(x["s"])
                if not t:
                    continue
                have[key] = await asyncio.to_thread(lambda: five_second_bars(_epoch(t), np.array(p, float), np.array(v, float), (z - a).total_seconds()))
            parts.append(have[key])
        if parts:
            await asyncio.to_thread(np.savez, path, **{k: np.concatenate([x[k] for x in parts]) for k in parts[0]})

    async def one(work, symbol):
        async with gate:
            await work(symbol)
        left[0] -= 1
        progress(f"Downloading fast candles: {left[0]} of {2 * len(SYMBOLS)} files to go")

    await asyncio.gather(*(one(trades, s) for s in SYMBOLS))
    await asyncio.gather(*(one(minutes, s) for s in SYMBOLS))


# ---------------------------------------------------------------- live

SCHEMA = """
create table if not exists fast_bots(id integer primary key, ticker text, size integer, book text, strategy text, state text, info text, created text);
create table if not exists fast_trades(id integer primary key, bot integer, side integer, entry real, exit real, opened real, closed real, pnl real, reason text);
create index if not exists fast_trades_bot on fast_trades(bot);
"""


class FastBot:
    FRESH = {"cash": 0.0, "side": 0, "qty": 0.0, "entry": 0.0, "stop": 0.0, "target": 0.0, "base": 0.0, "opened": 0.0, "held": 0, "blocked": 0, "trades": 0, "won": 0, "todo": None, "mark": 0.0, "day": 0}

    def __init__(self, row):
        self.id, self.ticker, self.size, self.book = row["id"], row["ticker"], row["size"], row["book"]
        self.rule, self.info, self.s, self.saved = BY_ID[row["strategy"]], json.loads(row["info"]), self.FRESH | json.loads(row["state"]), row["state"]
        self.terms, self.lev = terms(self.ticker), exposure(self.book, self.ticker, self.size)
        self.hold, self.done, self.stopped = self.size >= HOLD, [], ""

    def equity(self, price):
        s = self.s
        return max(s["cash"] + (s["side"] * s["qty"] * ((price or s["mark"] or s["entry"]) - s["entry"]) if s["side"] else 0.0), 0.0)

    def candle(self, sig, atr):
        """A candle just closed. Decide now, act on the next trade."""
        s = self.s
        el, xl, es, xs = (bool(x[-1]) for x in sig)
        if (s["blocked"] == 1 and not el) or (s["blocked"] == -1 and not es):
            s["blocked"] = 0
        if s["side"]:
            s["held"] += 1
        leave = bool(s["side"]) and ((xl if s["side"] > 0 else xs) or (self.rule.max_hold > 0 and s["held"] >= self.rule.max_hold))
        want = []
        if atr > 0:
            want = [d for d, on in ((1, el), (-1, es)) if on and self.lev[d] > 0]
        s["todo"] = [leave, want, atr] if leave or want else None

    def leave(self, price, now, reason):
        s = self.s
        s["cash"] = max(s["cash"] + s["side"] * s["qty"] * (price - s["entry"]) - s["qty"] * price * self.terms.cost, 0.0)
        pnl = s["cash"] - s["base"]
        self.done.append((self.id, s["side"], s["entry"], price, s["opened"], now, pnl, reason))
        s.update(trades=s["trades"] + 1, won=s["won"] + (pnl > 0), side=0, qty=0.0)

    def price(self, p, now, may_enter=True):
        """One trade in the market."""
        s, day = self.s, int(now // 86400)  # a session never crosses midnight UTC
        fresh = bool(s["day"]) and day > s["day"]
        if s["side"] and fresh:
            if not 0.6 < p / s["mark"] < 1.6:  # a split, not a move: these names do not gap that far
                k = s["mark"] / p
                k = round(k) if k > 1 else 1 / round(1 / k)
                s.update({x: s[x] / k for x in ("entry", "stop", "target", "mark")}, qty=s["qty"] * k)
            s["cash"] -= financing(s["side"], s["qty"], s["mark"], self.equity(s["mark"]), day - s["day"])
        s["day"], s["mark"] = day, p
        if self.stopped:
            s["todo"] = None
            if s["side"]:
                self.leave(p * (1 - s["side"] * self.terms.slip), now, "bot stopped")
            return
        if s["side"]:
            side, liq = s["side"], liquidation_price(s["entry"], s["side"], s["qty"], s["cash"], self.terms.maint_long, self.terms.maint_short)
            level = max(s["stop"], liq) if side > 0 else min(s["stop"], liq)
            if side * (p - level) <= 0:
                self.leave(p * (1 - side * self.terms.slip), now, "liquidation" if side * (p - liq) <= 0 else "stop")
                s["blocked"] = side
            elif s["target"] and side * (p - s["target"]) >= 0:
                self.leave(p if fresh else s["target"], now, "target")
                s["blocked"] = side
        if s["todo"]:
            leave, want, atr = s["todo"]
            s["todo"] = None
            if leave and s["side"]:
                self.leave(p, now, "signal")
            want = [d for d in want if d != s["blocked"]]
            if want and not s["side"] and may_enter and s["cash"] > 0.02 * config.BOT_CASH:
                side = want[0]
                qty = self.lev[side] * s["cash"] / (p * (1 + self.lev[side] * self.terms.cost))
                s.update(side=side, entry=p, base=s["cash"], qty=qty, opened=now, held=0, stop=p - side * self.rule.stop_atr * atr, target=p + side * self.rule.target_atr * atr if self.rule.target_atr else 0.0)
                s["cash"] -= qty * p * self.terms.cost


class FastDesk:
    def __init__(self, store, folder):
        self.store, self.folder = store, folder
        with store.write() as db:
            db.executescript(SCHEMA)
        self.reload()
        self.bars = {}                                # (symbol, size) -> recent finished candles
        self.trades = {s: [] for s in SYMBOLS}        # trades waiting for the next one-second pass
        self.building, self.last, self.state = {}, {}, "Stream off"
        self.latency = None

    def reload(self):
        self.bots = [FastBot(r) for r in self.store.rows("select * from fast_bots")]
        self.by = {}
        for b in self.bots:
            self.by.setdefault((b.ticker, b.size), []).append(b)

    def hire(self, df):
        with self.store.write() as db:
            db.execute("delete from fast_bots")
            db.execute("delete from fast_trades")
            db.execute("delete from stops where kind='fast'")  # numbers get reused
            keep = ("prior_ret", "recent_ret", "prior_sharpe", "recent_sharpe", "recent_mdd", "prior_mdd", "prior_trades", "recent_trades", "days", "beats_spy", "spy_prior", "spy_recent", "spy_mdd")
            now = datetime.now(NY).isoformat(timespec="seconds")
            db.executemany("insert into fast_bots(ticker,size,book,strategy,state,info,created) values(?,?,?,?,?,?,?)",
                           [(r.ticker, r.size, r.book, r.strategy, json.dumps(FastBot.FRESH | {"cash": config.BOT_CASH}), json.dumps({k: round(float(getattr(r, k, 0)), 4) for k in keep}), now) for r in df.itertuples()])
        self.reload()

    async def refresh(self, client, progress, day):
        """Download new candles, test every size, and open the bots unless they are already trading."""
        await download(client, self.folder, progress, day)
        progress("Testing strategies on 5-second to 4-hour candles")
        df = await asyncio.to_thread(test_all, self.folder)
        await asyncio.to_thread(df.to_pickle, self.folder / "results.pkl")
        self.store.set("fast_summary", summarize(df))
        await asyncio.to_thread(self.warm)
        if not any(b.s["side"] for b in self.bots) and (self.store.get("fast_version") != VERSION or not any(b.s["trades"] for b in self.bots)):
            await asyncio.to_thread(self.hire, df[df.profitable])
            self.store.set("fast_version", VERSION)
            self.store.event("Scanner", f"Tested {len(df):,} fast-candle pairs: {int(df.profitable.sum()):,} made money in both periods")
        self.store.set("fast_day", day.isoformat())

    def warm(self):
        """Load the last candles of every size, so rules can act from the first new one."""
        for s in SYMBOLS:
            for kind, sizes in (("trades", SECONDS), (MINUTE_FILE, [60 * m for m in MINUTES])):
                path = self.folder / f"{s}.{kind}.npz"
                if path.exists():
                    with np.load(path) as z:
                        raw = {k: z[k].astype(np.float64) for k in z.files}
                    if kind == MINUTE_FILE:
                        raw = {k: x[-KEEP * 260:] for k, x in raw.items()}
                    for size in sizes:
                        self.bars[s, size] = {k: x[-KEEP:].copy() for k, x in candles(raw, size).items()}

    def on_trade(self, symbol, ts, price, volume):
        if price > 0:
            self.trades[symbol].append((ts, price, volume))

    def second(self, now: float):
        """Runs once a second. Trades go through one at a time: each first closes the candles it falls after, then
        reaches the bots, then joins its own candle. That is the order the backtest assumes."""
        d = datetime.fromtimestamp(now, NY)
        if not market.is_session(d.date()):
            return
        start, end = (x.timestamp() for x in market.hours(d.date()))
        if now < start or now > end + 60:
            return
        for symbol in SYMBOLS:
            batch, self.trades[symbol] = self.trades[symbol], []
            batch = sorted((x for x in batch if start <= x[0] < end), key=lambda x: x[0])
            if batch:
                self.latency = now - batch[-1][0]
            for ts, p, v in batch:
                if ts < self.last.get(symbol, (0, 0))[1]:
                    continue  # printed late, so it could only act on the past
                moved = p != self.last.get(symbol, (None,))[0]
                self.last[symbol] = (p, ts)
                for size in SIZES:
                    slot = start + (ts - start) // size * size
                    closed = self._close(symbol, size, slot)
                    if moved or closed or (symbol, size) not in self.building:
                        final = slot + size >= end
                        for b in self.by.get((symbol, size), ()):
                            if b.s["todo"] or b.s["side"]:
                                if b.s["side"] and b.s["opened"] < start and not b.hold:  # the service was down at the last close
                                    b.leave(p, ts, "late close")
                                b.price(p, ts, b.hold or not (final or slot == start))
                    cur = self.building.get((symbol, size))
                    if cur is None:
                        self.building[symbol, size] = [slot, p, p, p, p, v]
                    elif slot == cur[0]:
                        cur[2], cur[3], cur[4], cur[5] = max(cur[2], p), min(cur[3], p), p, cur[5] + v
        if now >= end + 5:
            for key in list(self.building):
                self._close(*key, end)
            for b in self.bots:
                if not b.hold:
                    b.s["todo"] = None
                    if b.s["side"] and b.ticker in self.last:
                        b.leave(self.last[b.ticker][0], end, "close")

    def _close(self, symbol, size, slot):
        """Finish the open candle if a trade in a later slot shows it is over. Quiet second-level slots become flat candles."""
        key = (symbol, size)
        cur = self.building.get(key)
        if cur is None or slot <= cur[0]:
            return False
        del self.building[key]
        self._finish(key, cur)
        if size < 60 and slot - cur[0] < 23400:  # not across a night
            c, t = cur[4], cur[0] + size
            while t < slot:
                self._finish(key, [t, c, c, c, c, 0.0])
                t += size
        return True

    def _finish(self, key, bar):
        old = self.bars.get(key)
        if old is not None and len(old["t"]) and old["t"][-1] >= bar[0]:
            return
        self.bars[key] = b = {k: np.append(old[k][-KEEP + 1:] if old is not None else [], x) for k, x in zip("tohlcv", bar)}
        bots = self.by.get(key, ())
        if bots and len(b["c"]) > WARMUP:
            bars = Bars(*(b[k] for k in "ohlcv"))
            atr = float(bars.atr()[-1])
            with np.errstate(all="ignore"):
                for bot in bots:
                    if bot.stopped:
                        continue
                    bot.candle(bars.get(("signals", bot.rule.id), lambda: bot.rule.rule(bars)), atr)

    def save(self):
        states = {}
        with self.store.write() as db:
            for b in self.bots:
                state = json.dumps(b.s)
                if state != b.saved:
                    db.execute("update fast_bots set state=? where id=?", (state, b.id))
                    states[b.id] = state
                if b.done:
                    db.executemany("insert into fast_trades(bot,side,entry,exit,opened,closed,pnl,reason) values(?,?,?,?,?,?,?,?)", b.done)
        for b in self.bots:  # only once the write has gone through
            b.saved, b.done = states.get(b.id, b.saved), []

    async def stream(self):
        """Trades for all 30 symbols, reconnecting for as long as the service runs."""
        import websockets
        wait = 1
        while True:
            try:
                async with websockets.connect("wss://stream.data.alpaca.markets/v2/iex", ping_interval=15) as ws:
                    await ws.send(json.dumps({"action": "auth", "key": config.ALPACA_KEY, "secret": config.ALPACA_SECRET}))
                    await ws.send(json.dumps({"action": "subscribe", "trades": SYMBOLS}))
                    async for message in ws:
                        for m in json.loads(message):
                            if m["T"] == "t":
                                self.on_trade(m["S"], float(np.datetime64(m["t"].rstrip("Z"), "ns").astype(np.int64)) / 1e9, m["p"], m["s"])
                            elif m["T"] == "subscription":
                                self.state, wait = f"Streaming {len(m['trades'])} symbols", 1
                            elif m["T"] == "error":
                                raise RuntimeError(m.get("msg"))
            except Exception as e:
                self.state = f"Stream reconnecting ({str(e)[:60] or type(e).__name__})"
                log.warning("stream dropped: %s", e)
            await asyncio.sleep(wait)
            wait = min(wait * 2, 60)

    async def clock(self):
        saved = 0
        while True:
            now = time.time()
            try:
                await asyncio.to_thread(self.second, now)
                if now - saved > 10:
                    saved = now
                    await asyncio.to_thread(self.save)
            except Exception:
                log.exception("fast bots failed")
            await asyncio.sleep(max(0.05, 1 - (time.time() - now)))

    def rows(self):
        out = []
        for b in self.bots:
            p = self.last.get(b.ticker, (None,))[0]
            i = b.info
            out.append({"ticker": b.ticker, "candle": label(b.size), "size": b.size, "strategy": b.rule.name.replace("-day", "-candle"), "book": b.book, "stopped": b.stopped, "live_pnl": round(b.equity(p) - config.BOT_CASH, 2), "live_trades": b.s["trades"], "live_won": b.s["won"],
                        "in_trade": {1: "long", -1: "short", 0: ""}[b.s["side"]], "earlier_pnl": round(i["prior_ret"] * config.BOT_CASH, 2), "recent_pnl": round(i["recent_ret"] * config.BOT_CASH, 2),
                        "beats_spy": bool(i.get("beats_spy")), "over_spy_earlier": round((i["prior_ret"] - i.get("spy_prior", 0)) * config.BOT_CASH, 2), "over_spy_recent": round((i["recent_ret"] - i.get("spy_recent", 0)) * config.BOT_CASH, 2), "spy_max_drop_pct": round(100 * i.get("spy_mdd", 0), 1),
                        "recent_sharpe": i["recent_sharpe"], "max_drop_pct": round(100 * max(i["recent_mdd"], i["prior_mdd"]), 1), "backtest_trades": int(i["prior_trades"] + i["recent_trades"]), "days_tested": int(i["days"])})
        return out
