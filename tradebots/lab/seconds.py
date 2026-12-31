"""Candles under one minute over the whole history of IEX trades, which starts in 2020. The live bots stream the same feed.

Trades arrive as they were printed, so each day is rescaled by that day's split and dividend factor before the days are joined."""
import asyncio
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
from multiprocessing import get_context

import numpy as np
import pandas as pd

from .. import data, fast, market
from ..config import NY

log = logging.getLogger("lab")
FIRST = date(2020, 7, 1)


def months(last):
    a = FIRST
    while a <= last:
        z = (a.replace(day=1) + timedelta(days=32)).replace(day=1)
        yield a, min(z - timedelta(days=1), last)
        a = z


def bars(rows) -> dict:
    """Five-second candles, day by day, inside regular hours."""
    t = fast._epoch([x[0] for x in rows])
    p, v = np.array([x[1] for x in rows], float), np.array([x[2] for x in rows], float)
    day, sec = fast.session_seconds(t)
    ok = (sec >= 0) & (sec < fast.closing_second(day)) & (p > 0)
    return fast.resample({"t": t[ok], "o": p[ok], "h": p[ok], "l": p[ok], "c": p[ok], "v": v[ok]}, 5)


async def download(folder, last):
    folder.mkdir(parents=True, exist_ok=True)
    todo = [(s, a, z) for a, z in months(last) for s in fast.SYMBOLS if not (folder / f"{s}.{a:%Y%m}.npz").exists()]
    left, seen, gate = [len(todo)], [0, 0], asyncio.Semaphore(10)
    log.info("SECONDS %d symbol-months to download", len(todo))

    async def one(client, s, a, z):
        async with gate:
            parts, rows = [], []
            q = {"start": f"{a}T13:00:00Z", "end": f"{z + timedelta(days=1)}T00:00:00Z", "limit": 10000, "feed": "iex"}
            async for body in fast._pages(client, f"{data._ALPACA}/{s}/trades", q):
                new = [(x["t"], x["p"], x["s"]) for x in body.get("trades") or []]
                seen[0] += len(new); seen[1] += 1
                rows += new
                if len(rows) >= 200000:  # keep memory small, and never cut a day in two
                    edge = rows[-1][0][:10]
                    k = next(i for i in range(len(rows) - 1, -1, -1) if rows[i][0][:10] != edge) + 1 if rows[0][0][:10] != edge else 0
                    if k:
                        parts.append(await asyncio.to_thread(bars, rows[:k]))
                        rows = rows[k:]
            if rows:
                parts.append(await asyncio.to_thread(bars, rows))
            keys = ("t", "o", "h", "l", "c", "v")
            await asyncio.to_thread(np.savez, folder / f"{s}.{a:%Y%m}.npz", **{k: np.concatenate([x[k] for x in parts]) if parts else np.zeros(0) for k in keys})
        left[0] -= 1
        if left[0] % 60 == 0:
            log.info("SECONDS %d left, %d trades in %d pages, now %s %s", left[0], *seen, s, a)

    async with data.new_client(90) as client:
        await asyncio.gather(*(one(client, *x) for x in todo))


async def factors(last) -> dict:
    """symbol -> {day: adjusted close / printed close}."""
    out = {}
    async with data.new_client(90) as client:
        async def one(s):
            got = {}
            for kind in ("all", "raw"):
                rows = []
                async for body in fast._pages(client, f"{data._ALPACA}/{s}/bars", {"timeframe": "1Day", "start": str(FIRST), "end": f"{last}T23:00:00Z", "limit": 10000, "adjustment": kind, "feed": "sip"}):
                    rows += body.get("bars") or []
                got[kind] = {date.fromisoformat(x["t"][:10]).toordinal() - 719163: x["c"] for x in rows}
            out[s] = {d: c / got["raw"][d] for d, c in got["all"].items() if got["raw"].get(d)}, got["raw"]
        await asyncio.gather(*(one(s) for s in fast.SYMBOLS))
    return out


def join(folder, s, factor, raw_close):
    parts = [np.load(p) for p in sorted(folder.glob(f"{s}.20*.npz"))]
    b = {k: np.concatenate([p[k] for p in parts]) for k in "tohlcv"}
    day, _ = fast.session_seconds(b["t"])
    f, near = np.array([factor.get(int(d), np.nan) for d in day]), np.array([raw_close.get(int(d), np.nan) for d in day])
    ok = np.isfinite(f) & (np.abs(b["l"] / near - 1) < .5) & (np.abs(b["h"] / near - 1) < .5)  # a print half off the day's close is an error
    dropped = int((~ok).sum())
    b = {k: x[ok] for k, x in b.items()}
    for k in "ohlc":
        b[k] = b[k] * f[ok]
    path = folder / f"{s}.iex.npz"
    np.savez(path, **b)
    days = np.unique(day[ok])
    ends = np.append(np.flatnonzero(np.diff(day[ok])), ok.sum() - 1)
    jump = np.abs(np.diff(np.log(b["c"][ends])))
    return path, len(days), dropped, float(jump.max()) if len(jump) else 0.0


def study(folder, adjust, workers=3):
    for s in fast.SYMBOLS:
        path, n, dropped, jump = join(folder, s, *adjust[s])
        log.info("SECONDS file %s %d days, %d odd candles dropped, biggest day move %.0f%%", s, n, dropped, 100 * jump)
    rows = []
    with ProcessPoolExecutor(workers, get_context("spawn"), max_tasks_per_child=4) as pool:
        jobs = [(s, folder / f"{s}.iex.npz", [z]) for z in fast.SECONDS[::-1] for s in fast.SYMBOLS]
        for job, part in zip(jobs, pool.map(fast.test_symbol, jobs)):
            rows += part
            log.info("SECONDS tested %s %ss: %d rows", job[0], job[2][0], len(part))
    df = fast.judge(rows)
    df["full_ret"] = (1 + df.prior_ret) * (1 + df.recent_ret) - 1
    df.to_csv(folder / "results.csv.gz", index=False)
    return df


def report(df):
    for (z, book), g in df.groupby(["size", "book"]):
        log.info("SECONDS result %s", json.dumps({"size": int(z), "book": book, "pairs": len(g), "full_profit": int((g.full_ret > 0).sum()), "both": int(g.profitable.sum()), "beats_spy": int(g.beats_spy.sum()), "median_full": round(float(g.full_ret.median()), 4), "days": int(g.days.median()), "trades": float((g.prior_trades + g.recent_trades).median())}))


async def prepare(folder):
    last = market.previous_session(datetime.now(NY).date())
    await download(folder, last)
    return await factors(last)
