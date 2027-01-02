"""The catalyst bots tested on published headlines since January 2020. Our own news feed starts in April 2026, so before that
only earnings, from SEC filing times, could be tested. GDELT's article list adds FDA news, upgrades and contracts.

The same reader, setups and account rules as live are used. Results are kept apart from the live service's own test."""
import asyncio
import bisect
import gzip
import json
import logging
import os
from contextlib import aclosing
from datetime import date, datetime, timedelta

import httpx
import numpy as np

from .. import data, filings
from ..catalyst import BY_ID
from ..catalyst_desk import FUNDS, MONTHS, CatalystDesk, bars_by_slot, fetch_bars, test_plans
from ..config import NY
from ..newslab.press import LATENCY
from ..trader import Store
from .. import market

log = logging.getLogger("lab")
URL = os.environ.get("HEADLINES", "http://news-lab.railway.internal:8080/headlines.tsv.gz")


async def headlines(path):
    if not path.exists():
        async with httpx.AsyncClient(timeout=300, trust_env=False) as client:
            while True:
                try:
                    r = await client.get(URL)
                    if r.status_code == 200:
                        path.write_bytes(r.content)
                        break
                    log.info("NEWS waiting for the headline file: %d", r.status_code)
                except httpx.TransportError as e:
                    log.info("NEWS waiting for the headline file: %s", type(e).__name__)
                await asyncio.sleep(60)
    return await asyncio.to_thread(parse, path)


def parse(path) -> list:
    out = []
    with gzip.open(path, "rt") as f:
        next(f)
        for line in f:
            at, symbol, _, _, title = line.rstrip("\n").split("\t", 4)
            out.append([datetime.fromisoformat(at.replace("Z", "+00:00")).timestamp() + LATENCY, "GOOGL" if symbol == "GOOG" else symbol, title[:200]])
    return sorted(out)


async def desk_for(root) -> tuple:
    """The desk with its archived news and filings, an open client, company names, and the months to test, newest first."""
    folder = root / "catalyst2"  # the second run: live feed, each year's own volume pattern, 67% limit
    folder.mkdir(parents=True, exist_ok=True)
    rows = await headlines(root / "headlines.tsv.gz")
    times = [r[0] for r in rows]
    log.info("NEWS %d headlines, %s to %s", len(rows), datetime.fromtimestamp(times[0], NY).date(), datetime.fromtimestamp(times[-1], NY).date())
    desk = CatalystDesk(Store(folder / "lab.db"), folder)
    desk.archive = lambda a, z: rows[bisect.bisect_left(times, a):bisect.bisect_left(times, z)]
    last = market.previous_session(datetime.now(NY).date())
    months, y, m = [], last.year, last.month
    for _ in range(MONTHS):
        months.append((y, m))
        y, m = (y, m - 1) if m > 1 else (y - 1, 12)
    desk.test_feed = "iex"
    client = data.new_client(60)
    desk.curves = await curves(desk, client, folder / "curves.json", range(min(y for y, _ in months), last.year + 1))
    names = await desk._asset_names(client)
    desk.filings = await filings.fetch({s: x for s, x in names.items() if not FUNDS.search(x)}, folder / "filings.json.gz", progress=log.info)
    return desk, client, names, months


async def collect(root) -> tuple:
    desk, client, names, months = await desk_for(root)
    folder, last = desk.folder, market.previous_session(datetime.now(NY).date())
    async with aclosing(client):
        gate = asyncio.Semaphore(3)

        async def one(y, m):
            path = desk._days_file(y, m)
            if not path.exists():
                async with gate:
                    await desk._month(client, names, y, m, path)
                    log.info("NEWS month %d-%02d ready", y, m)
        await asyncio.gather(*(one(*x) for x in months))
    data.save_daily(await data.fetch_daily(["SPY"], datetime(last.year - 8, 1, 1)))  # the index to compare with
    df, summary = await asyncio.to_thread(test_plans, [desk._days_file(*x) for x in months])
    df.to_csv(folder / "results.csv.gz", index=False)
    return df, summary


async def curves(desk, client, path, years) -> dict:
    """{year: share of a day's volume traded by the end of each 5-minute bar}, from the year before, so nothing is known early."""
    if not path.exists():
        names, out = "AAPL AMD NVDA TSLA PFE BAC XOM F CSCO KO DIS INTC MRNA UBER SNAP NFLX CCL OXY MU GM".split(), {}
        spy = (await fetch_bars(desk.slow, client, ["SPY"], "1Day", datetime(min(years) - 1, 1, 1, tzinfo=NY), datetime.now(NY) - timedelta(minutes=16)))["SPY"]
        days = [date.fromisoformat(x["t"][:10]) for x in spy]  # our calendar starts in 2026
        for y in years:
            shares, totals = [], []
            for m in range(1, 13):
                d = next(x for x in days if x >= date(y - 1, m, 11))
                a, z = market.hours(d)
                if d in market.HALF_DAYS:
                    continue
                feed = "iex" if y >= 2022 else "sip"  # the live feed has no whole year before 2021
                whole = await fetch_bars(desk.slow, client, names, "1Day", a.replace(hour=0, minute=0), z + timedelta(hours=7), feed=feed)
                for s, r in (await fetch_bars(desk.slow, client, names, "5Min", a, z - timedelta(seconds=1), feed=feed)).items():
                    b = bars_by_slot(r, 78)
                    if b and b["v"].sum() > 0 and whole.get(s):
                        shares.append(b["v"])
                        totals.append(max(whole[s][0]["v"], b["v"].sum()))
            shares = np.array(shares)
            out[str(y)] = np.median(np.cumsum(shares, 1) / np.array(totals)[:, None], 0).round(4).tolist()
            log.info("NEWS volume pattern for %d from %d stock-days: %s", y, len(shares), out[str(y)][::13])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out))
        tmp.replace(path)
    return {int(k): np.array(v) for k, v in json.loads(path.read_text()).items()}


def report(df, summary):
    df = df.assign(kind=[BY_ID[p].catalyst for p in df.plan])
    for k, g in df.groupby("kind"):
        log.info("NEWS result %s", json.dumps({"kind": k, "bots": len(g), "profitable_full": int((g.full_pnl > 0).sum()), "both": int(g.profitable.sum()), "median_pnl": round(float(g.full_pnl.median()), 1), "median_trades": int(g.full_trades.median()), "prior_trades": int(g.prior_trades.median()), "no_trades": int((g.full_trades == 0).sum()), "halted": int(g.full_halted.sum())}))
    log.info("NEWS per trade %s", json.dumps(summary["per_trade"]))
    for r in df.itertuples():
        log.info("NEWSBOT %s", json.dumps([r.plan, round(r.full_pnl, 1), int(r.full_trades), round(r.prior_pnl, 1), int(r.prior_trades), round(r.recent_pnl, 1), int(r.recent_trades), round(r.full_mdd, 3), bool(r.full_halted)]))
