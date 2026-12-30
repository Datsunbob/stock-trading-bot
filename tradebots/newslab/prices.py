"""Past prices for the news test: daily candles for every US stock, then 5-minute candles, before and after hours included,
for each stock while it was liquid enough to trade."""
import asyncio
import os
import pickle
import time
from collections import Counter
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
import orjson

from .. import config, data
from ..catalyst_desk import FUNDS
from ..config import NY

START = datetime(2018, 9, 1, tzinfo=timezone.utc)  # a year more than the news, for each stock's link to the market
FIRST = datetime(2019, 9, 25, tzinfo=timezone.utc)
MIN_PRICE, MIN_DOLLARS = 5.0, 50e6  # raised from $20 million before any result was seen, to keep the download to one evening
BARS = f"{data._ALPACA}/bars"


class Slow:
    """Stays under the share of the Alpaca limit this job may use."""

    def __init__(self, client, per_minute=float(os.environ.get("PER_MINUTE", 50))):
        self.client, self.gap, self.lock, self.count = client, 60 / per_minute, asyncio.Lock(), 0
        self.tally, self.spent, self.said = Counter(), 0.0, time.time()

    async def get(self, url, params):
        while True:
            async with self.lock:
                await asyncio.sleep(self.gap)
            began = time.time()
            if began - self.said > 60:
                print(f"Alpaca: {dict(self.tally)} in the last minute, {self.spent / max(sum(self.tally.values()), 1):.1f} seconds each", flush=True)
                self.tally, self.spent, self.said = Counter(), 0.0, began
            try:
                r = await self.client.get(url, params=params, headers=data._alpaca_headers())
                self.tally[r.status_code] += 1
                self.spent += time.time() - began
            except httpx.TransportError as e:
                self.tally[type(e).__name__] += 1
                await asyncio.sleep(3)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                await asyncio.sleep(10)
                continue
            if r.status_code in (400, 422):
                return {}
            r.raise_for_status()
            self.count += 1
            return orjson.loads(r.content)

    async def bars(self, symbols, timeframe, start, end, adjustment):
        token = None
        while True:
            body = await self.get(BARS, {"symbols": ",".join(symbols), "timeframe": timeframe, "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": 10000, "adjustment": adjustment, "feed": "sip"} | ({"page_token": token} if token else {}))
            for s, rows in (body.get("bars") or {}).items():
                yield s, rows
            token = body.get("next_page_token")
            if not token:
                return


def seconds(t):
    return datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()


async def daily(root):
    path = root / "daily.pkl"
    if path.exists():
        return
    end = datetime.now(timezone.utc) - timedelta(minutes=16)
    async with httpx.AsyncClient(timeout=60) as client:
        slow, names = Slow(client), {}
        for status in ("active", "inactive"):
            for a in await slow.get("https://paper-api.alpaca.markets/v2/assets", {"status": status, "asset_class": "us_equity"}):
                if a["exchange"] not in ("OTC", "") and not FUNDS.search(a.get("name") or "") and a["symbol"].replace(".", "").isalpha():
                    names.setdefault(a["symbol"], a.get("name") or "")
        symbols, out = sorted(names) + ["SPY"], {}
        for i in range(0, len(symbols), 100):
            for adj in ("raw", "all"):
                async for s, rows in slow.bars(symbols[i:i + 100], "1Day", START, end, adj):
                    out.setdefault(s, {}).setdefault(adj, []).extend((datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(NY).toordinal(), b["o"], b["h"], b["l"], b["c"], b["v"], b["vw"]) for b in rows)
            if i % 1000 == 0:
                print(f"Daily prices: {i:,} of {len(symbols):,} stocks", flush=True)
    keep = {}
    for s, x in out.items():
        raw, adj = np.array(x.get("raw", []), float).reshape(-1, 7), np.array(x.get("all", []), float).reshape(-1, 7)
        if len(raw) == len(adj) and len(raw) and (raw[:, 0] == adj[:, 0]).all():
            keep[s] = {"day": raw[:, 0].astype(int), "raw": raw[:, 4], "dollars": raw[:, 5] * raw[:, 6], "o": adj[:, 1], "h": adj[:, 2], "l": adj[:, 3], "c": adj[:, 4]}
    with open(path.with_suffix(".tmp"), "wb") as f:
        pickle.dump({"names": names, "bars": keep}, f)
    path.with_suffix(".tmp").replace(path)
    print(f"Daily prices: {len(keep):,} stocks, delisted ones included", flush=True)


def liquid(x: dict) -> np.ndarray:
    """For each day, judged on the 20 days before it: at least $5 a share and $50 million traded a day."""
    n = len(x["raw"])
    ok = np.zeros(n, bool)
    if n > 20:
        total = np.cumsum(np.insert(x["dollars"], 0, 0))
        ok[20:] = ((total[20:-1] - total[:-21]) / 20 >= MIN_DOLLARS) & (x["raw"][19:-1] >= MIN_PRICE)
    return ok


async def minutes(root):
    """One file per stock, on disk as soon as it is read, so a restart carries on."""
    folder = root / "five"
    folder.mkdir(exist_ok=True)
    with open(root / "daily.pkl", "rb") as f:
        bars = pickle.load(f)["bars"]
    first = FIRST.toordinal()
    want = {}
    for s, x in bars.items():
        days = x["day"][liquid(x) & (x["day"] >= first)]
        if s == "SPY" or len(days) >= 20:
            want[s] = (first if s == "SPY" else days[0] - 5, max(x["day"][-1] if s == "SPY" else days[-1] + 35, days[-1] if len(days) else 0))
    todo = sorted((s for s in want if not (folder / f"{s}.npz").exists()), key=lambda s: (s != "SPY", -float(np.median(bars[s]["dollars"][-250:]))))
    print(f"5-minute prices: {len(want):,} liquid stocks, {len(todo):,} still to download", flush=True)
    limit = datetime.now(timezone.utc) - timedelta(minutes=16)
    async with httpx.AsyncClient(timeout=60) as client:
        slow, gate, done, began = Slow(client), asyncio.Semaphore(20), [0], time.time()

        async def one(s):
            async with gate:
                a, z = (datetime.fromordinal(int(d)).replace(tzinfo=timezone.utc) for d in want[s])
                rows = []
                async for _, x in slow.bars([s], "5Min", a, min(z + timedelta(days=1), limit), "all"):
                    rows += [(seconds(b["t"]), b["c"], b["vw"], b["v"]) for b in x]
                m = np.array(rows, float).reshape(-1, 4)
                tmp = folder / f"{s}.tmp.npz"
                np.savez_compressed(tmp, t=(m[:, 0] // 300).astype(np.int32), c=m[:, 1].astype(np.float32), w=m[:, 2].astype(np.float32), v=m[:, 3].astype(np.float32))
                tmp.replace(folder / f"{s}.npz")
                done[0] += 1
                if done[0] % 10 == 0:
                    print(f"5-minute prices: {len(todo) - done[0]:,} stocks to go, {slow.count:,} requests, {60 * slow.count / (time.time() - began):.0f} a minute", flush=True)

        await asyncio.gather(*(one(s) for s in todo))


async def grid(root):
    """What an order would have paid at each order time, for every stock liquid that day. A 5-minute request costs as much as
    its 1-minute candles, so whole histories are out of reach, but one moment for 600 stocks fits in one request."""
    from ..market import HALF_DAYS
    from .study import GRID
    folder = root / "grid"
    folder.mkdir(exist_ok=True)
    with open(root / "daily.pkl", "rb") as f:
        bars = pickle.load(f)["bars"]
    by = {}
    for s, x in bars.items():
        for d in x["day"][liquid(x) & (x["day"] >= FIRST.toordinal())]:
            by.setdefault(int(d), []).append(s)
    today = datetime.now(NY).toordinal()
    todo = [d for d in sorted(by) if d < today and not (folder / f"{d}.pkl").exists()]
    todo = [d for start in range(8) for d in todo[start::8]]
    print(f"Order prices: {len(todo):,} days, {np.mean([len(v) for v in by.values()]):,.0f} stocks a day", flush=True)
    async with httpx.AsyncClient(timeout=60) as client:
        slow, gate, done, began = Slow(client), asyncio.Semaphore(4), [0], time.time()

        async def one(d):
            async with gate:
                day, out = datetime.fromordinal(d), {}
                start, n = day.replace(hour=9, minute=30, tzinfo=NY), 42 if day.date() in HALF_DAYS else 78
                names = sorted({*by[d], "SPY"})

                async def moment(g, part):
                    a = (start + timedelta(minutes=5 * int(g - 1))).astimezone(timezone.utc)
                    async for s, rows in slow.bars(part, "5Min", a, a + timedelta(seconds=599), "all"):
                        out.setdefault(s, []).extend((seconds(b["t"]) // 300, b["c"], b["vw"]) for b in rows)
                await asyncio.gather(*(moment(g, names[i:i + 900]) for g in GRID if g <= n - 5 for i in range(0, len(names), 900)))
                tmp = folder / f"{d}.tmp"
                with open(tmp, "wb") as f:
                    pickle.dump({s: np.array(sorted(r), float) for s, r in out.items()}, f)
                tmp.replace(folder / f"{d}.pkl")
                done[0] += 1
                if done[0] % 20 == 0:
                    print(f"Order prices: {len(todo) - done[0]:,} days to go, {slow.count / done[0]:.0f} requests a day, {(time.time() - began) / done[0] * (len(todo) - done[0]) / 60:.0f} minutes left", flush=True)

        await asyncio.gather(*(one(d) for d in todo))


async def main(root):
    await daily(root)
    await grid(root)
