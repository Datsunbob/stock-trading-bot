"""When companies reported earnings, back to 2019, from the SEC. Our news feed starts in April 2026, but every US company must
file an 8-K with item 2.02 when it announces results, and the SEC records the second it was accepted."""
import asyncio
import gzip
import json
import logging
from datetime import datetime, timezone

import httpx
import numpy as np

from .config import NY

log = logging.getLogger("filings")
AGENT = {"User-Agent": "stock-paper-bots/1.0"}
READING = {"report": False, "earnings": False, "_beat": False, "_raise": False}  # results are out; whether they were good is not known


def result_times(block: dict, since: str) -> list:
    """Acceptance times of the 8-Ks that announced results, as written by the SEC."""
    return [t for form, items, day, t in zip(block["form"], block["items"], block["filingDate"], block["acceptanceDateTime"]) if form == "8-K" and day >= since and "2.02" in (items or "").split(",")]


def to_seconds(times: list, as_utc: bool) -> list:
    out = []
    for t in times:
        d = datetime.fromisoformat(t.replace("Z", "").split(".")[0])
        out.append(d.replace(tzinfo=timezone.utc if as_utc else NY).timestamp())
    return out


def usual_share(seconds) -> float:
    """Share of times in the hours companies report: 6 to 9 AM and 4 to 5 PM New York. Read in the wrong zone, few are."""
    return float(np.mean([datetime.fromtimestamp(s, NY).hour in (6, 7, 8, 16) for s in seconds])) if seconds else 0.0


def zones(times) -> dict:
    """{year: were its times written in UTC}, decided from the times themselves, since the SEC has not always been consistent."""
    out = {}
    for year in sorted({t[:4] for t in times}):
        some = [t for t in times if t[:4] == year]
        utc, local = (usual_share(to_seconds(some, x)) for x in (True, False))
        log.info("%s: %s reports, %.0f%% in the usual hours read as UTC, %.0f%% read as New York time", year, f"{len(some):,}", 100 * utc, 100 * local)
        if len(some) > 500 and max(utc, local) < 0.6:
            raise RuntimeError(f"the SEC's filing times for {year} make no sense in either time zone")
        out[year] = utc >= local
    return out


async def fetch(names: dict, path, since="2019-09-01", progress=lambda text: None) -> dict:
    """{symbol: [seconds, ...]} for every listed company still filing today. Kept on disk."""
    if path.exists():
        with gzip.open(path, "rt") as f:
            return json.load(f)
    async with httpx.AsyncClient(timeout=30, headers=AGENT) as client:
        turn, missing = asyncio.Lock(), [0]

        async def get(url):
            last = ""
            for attempt in range(6):
                async with turn:
                    await asyncio.sleep(0.14)  # the SEC allows 10 a second
                try:
                    r = await client.get(url)
                except httpx.TransportError as e:
                    last = type(e).__name__
                    await asyncio.sleep(5)
                    continue
                if r.status_code == 404:
                    missing[0] += 1
                    return None
                if r.status_code in (403, 429) or r.status_code >= 500:
                    last = str(r.status_code)
                    await asyncio.sleep(20 * (attempt + 1))
                    continue
                r.raise_for_status()
                return await asyncio.to_thread(json.loads, r.content)
            raise RuntimeError(f"the SEC refused {url} ({last})")

        ciks = {}
        for x in (await get("https://www.sec.gov/files/company_tickers.json")).values():
            s = x["ticker"].replace("-", ".")
            if s in names:
                ciks.setdefault(x["cik_str"], s)  # the first ticker is the company's main one
        raw, left, gate = {}, [len(ciks)], asyncio.Semaphore(12)

        async def one(cik, s):
            async with gate:
                d = await get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
                if d:
                    times = result_times(d["filings"]["recent"], since)
                    for f in d["filings"].get("files") or []:
                        if f["filingTo"] >= since:
                            times += result_times(await get(f"https://data.sec.gov/submissions/{f['name']}") or {"form": [], "items": [], "filingDate": [], "acceptanceDateTime": []}, since)
                    if times:
                        raw[s] = times
            left[0] -= 1
            if left[0] % 100 == 0:
                progress(f"Reading earnings dates from the SEC: {left[0]:,} companies to go")

        await asyncio.gather(*(one(c, s) for c, s in ciks.items()))
    utc = zones([t for x in raw.values() for t in x])
    log.info("%s of %s companies have results filings; %s pages were missing", f"{len(raw):,}", f"{len(ciks):,}", missing[0])
    # a minute is added because a filing shows up in public shortly after it is accepted
    out = {s: sorted({to_seconds([t], utc[t[:4]])[0] + 60 for t in x}) for s, x in raw.items()}

    def write():
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as f:
            json.dump(out, f)
        tmp.replace(path)
    await asyncio.to_thread(write)
    return out


def rows(filings: dict, start: datetime, end: datetime) -> list:
    """[time, symbol, reading, headline], shaped like the news."""
    a, z = start.timestamp(), end.timestamp()
    return sorted([t, s, dict(READING), "Reported results (SEC filing)"] for s, x in filings.items() for t in x if a <= t < z)
