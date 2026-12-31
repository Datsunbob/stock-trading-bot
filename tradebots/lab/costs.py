"""What trading really costs the fast bots: quoted spreads at the times they trade, and the 7-year test with more cost added.

Half the quoted spread is what a small market order pays per side. Quotes are the consolidated ones, kept by Alpaca for the
whole test. For each stock: two ordinary sessions a year, twelve times of day, the first minute of quotes at each."""
import asyncio
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config, data, falls, fast, market
from ..config import NY

log = logging.getLogger("lab")
TIMES = [1, 5, 15, 30, 45, 75, 120, 180, 240, 300, 360, 385]  # minutes after the open


def half_spread(quotes, a, z) -> float:
    """Average half spread in basis points over [a, z), each quote weighted by how long it stood."""
    t, h = [], []
    for q in quotes:
        if q["bp"] > 0 and q["ap"] >= q["bp"] and q["bs"] and q["as"]:
            t.append(datetime.fromisoformat(q["t"][:26].rstrip("Z") + "+00:00").timestamp())
            h.append(1e4 * (q["ap"] - q["bp"]) / (q["ap"] + q["bp"]))
    if not t:
        return np.nan
    stood = np.diff(np.append(t, max(t[-1] + .001, min(z, t[-1] + 1))))  # a page can end before the minute does
    return float(np.average(h, weights=np.maximum(stood, 1e-6)))


def sessions(day) -> list:
    """Two full sessions a year and the newest one. day: the day number of each one-minute bar of the S&P 500 fund."""
    d, n = np.unique(day, return_counts=True)
    full = [date.fromordinal(int(x) + 719163) for x in d[n >= 385]]
    want = [date(y, m, k) for y in range(full[0].year, full[-1].year + 1) for m, k in ((3, 10), (9, 20))]
    return sorted({next(x for x in full if x >= w) for w in want if full[0] <= w <= full[-1]} | {full[-1]})


async def spreads(folder) -> pd.DataFrame:
    path = folder / "spreads.csv"
    if path.exists():
        return pd.read_csv(path)
    with np.load(folder / f"SPY.{fast.MINUTE_FILE}.npz") as z:
        days = sessions(fast.session_seconds(z["t"])[0])
    log.info("COSTS quotes from %d sessions, %s to %s", len(days), days[0], days[-1])
    rows, gate = [], asyncio.Semaphore(12)
    async with data.new_client(60) as client:
        async def one(s, d, m):
            a = datetime(d.year, d.month, d.day, 9, 30, tzinfo=NY) + timedelta(minutes=m)
            async with gate:
                pages = fast._pages(client, f"{data._ALPACA}/{s}/quotes", {"start": a.isoformat(), "end": (a + timedelta(minutes=1)).isoformat(), "limit": 2000, "feed": "sip"})
                body = await anext(pages)
            q = body.get("quotes") or []
            if q:
                rows.append((s, d.isoformat(), m, half_spread(q, a.timestamp(), a.timestamp() + 60), len(q)))
        await asyncio.gather(*(one(s, d, m) for s in fast.SYMBOLS for d in days for m in TIMES))
    df = pd.DataFrame(rows, columns=["ticker", "day", "minute", "half_bp", "quotes"])
    df.to_csv(path, index=False)
    return df


async def minutes(folder):
    folder.mkdir(parents=True, exist_ok=True)
    last, gate = market.previous_session(datetime.now(NY).date()), asyncio.Semaphore(5)
    async with data.new_client(90) as client:
        async def one(s):
            path = folder / f"{s}.{fast.MINUTE_FILE}.npz"
            if path.exists():
                return
            async with gate:
                rows = []
                start = datetime.now(NY) - timedelta(days=int(365.25 * config.YEARS))
                async for body in fast._pages(client, f"{data._ALPACA}/{s}/bars", {"timeframe": "1Min", "start": start.isoformat(), "end": market.hours(last)[1].isoformat(), "limit": 10000, "adjustment": "all", "feed": "sip"}):
                    rows += body.get("bars") or []
                await asyncio.to_thread(lambda: np.savez(path, **fast._minutes(rows)))
        await asyncio.gather(*(one(s) for s in fast.SYMBOLS))


def test(folder, extra, workers=4) -> pd.DataFrame:
    """The live service's own test with `extra` added to the cost of each side. extra: a number, or one per stock."""
    jobs = [(s, folder / f"{s}.{fast.MINUTE_FILE}.npz", [60 * m for m in fast.MINUTES], None, extra[s] if isinstance(extra, dict) else extra) for s in fast.SYMBOLS]
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        df = fast.judge([r for part in pool.map(fast.test_symbol, jobs) for r in part])
    df["full_ret"] = (1 + df.prior_ret) * (1 + df.recent_ret) - 1
    return df


def sheet(folder, measured, keep):
    """One line for each bot in `keep` at the measured cost: what ChatGPT judges it on."""
    with np.load(folder / f"SPY.{fast.MINUTE_FILE}.npz") as z:
        day = fast.session_seconds(z["t"])[0]
        last = np.append(day[1:] != day[:-1], True)
        spy = np.append(day[0] - 1, day[last]) + 719163, np.append(z["o"][0], z["c"][last]).astype(float)  # starts at the first open
    ids = {n: k for n, k in enumerate(keep)}  # ticker, size, book, rule id
    jobs = [(s, folder / f"{s}.{fast.MINUTE_FILE}.npz", b, spy, measured[s]) for s in fast.SYMBOLS
            if (b := [(n, int(k[1]), k[3], k[2]) for n, k in ids.items() if k[0] == s])]
    lines = []
    with ProcessPoolExecutor(4, get_context("spawn")) as pool:
        for part in pool.map(falls.quick, jobs):
            for n, r in part:
                verdict = "early" if r["early"] else "hold" if r["hold"] else "ok"
                lines.append("|".join(map(str, (*ids[n], r["pnl"], r["spy_pnl"], r["pnl_double_cost"], r["trades"], r["won"], round(100 * r["worst"], 1), verdict, ",".join(f"{y[2:]}:{v}" for y, v in r["years"].items())))))
    for i in range(0, len(lines), 60):
        log.info("SHEET %s", ";".join(lines[i:i + 60]))


async def sheets(root):
    folder = root / "costs"
    await minutes(folder)
    half = (await spreads(folder)).groupby("ticker").half_bp.mean()
    measured = {s: max(float(half.get(s, 0)) / 1e4 - fast.terms(s).cost, 0.0) for s in fast.SYMBOLS}  # never cheaper than assumed
    keep = [(t, int(z), b, r) for t, z, b, r in pd.read_csv(Path(__file__).with_name("fast_bots.csv")).itertuples(index=False)]  # every bot, running or stopped
    log.info("SHEET bots %d, measured cost above the assumed one, in basis points %s", len(keep), json.dumps({s: round(1e4 * x, 2) for s, x in measured.items()}))
    await asyncio.to_thread(sheet, folder, measured, keep)


async def study(root):
    folder = root / "costs"
    await minutes(folder)
    q = await spreads(folder)
    now = q[q.day == q.day.max()]
    base = {s: 1e4 * fast.terms(s).cost for s in fast.SYMBOLS}
    m = q.groupby("ticker").half_bp.agg(["median", "mean", "size"])
    typical = q.groupby("ticker").half_bp.mean()
    for s in fast.SYMBOLS:
        if s in m.index:
            log.info("COSTS spread %s", json.dumps({"t": s, "assumed": round(base[s], 2), "median": round(m["median"][s], 2), "mean": round(m["mean"][s], 2), "latest": round(float(now[now.ticker == s].half_bp.mean()), 2), "first_5m": round(float(q[(q.ticker == s) & (q.minute <= 5)].half_bp.mean()), 2), "n": int(m["size"][s])}))
    log.info("COSTS by minute %s", json.dumps(q.groupby("minute").half_bp.mean().round(2).to_dict()))
    log.info("COSTS by year %s", json.dumps(q.assign(y=q.day.str[:4]).groupby("y").half_bp.mean().round(2).to_dict()))
    measured = {s: (float(typical.get(s, base[s])) - base[s]) / 1e4 for s in fast.SYMBOLS}  # replaces the assumed cost
    out = {}
    for name, extra in (("0", 0.0), ("1", .0001), ("2", .0002), ("measured", measured)):
        out[name] = (await asyncio.to_thread(test, folder, extra)).set_index(["ticker", "size", "book", "strategy"])
        d = out[name].reset_index()
        for z, g in d.groupby("size"):
            log.info("COSTS all %s %s", name, json.dumps({"size": int(z), "pairs": len(g), "both": int(g.profitable.sum()), "full_profit": int((g.full_ret > 0).sum())}))
    keep = out["0"]
    keep = keep[keep.profitable]
    lines = ["|".join(map(str, (*k, *(round(1000 * float(out[n].full_ret.get(k, np.nan)), 1) for n in out)))) for k in keep.index]
    for i in range(0, len(lines), 150):
        log.info("COSTBOT %s", ";".join(lines[i:i + 150]))
        await asyncio.sleep(.1)
