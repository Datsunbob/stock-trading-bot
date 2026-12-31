"""The seven-year test again on every company, those Alpaca's list has since dropped included. Same frozen rules; only the
missing prices, filings and headlines are added. Works in a folder of its own, so the first test stays as it was."""
import asyncio
import csv
import gzip
import io
import json
import pickle
import shutil
import zipfile
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np

from ..config import NY
from ..market import HALF_DAYS
from . import full, press
from .prices import FIRST, FUNDS, START, Slow, liquid, seconds
from .sec import AGENT, SETS
from .study import GRID


def issuers(blob) -> dict:
    with zipfile.ZipFile(io.BytesIO(blob)).open("SUBMISSION.tsv") as f:
        return {(r["ISSUERTRADINGSYMBOL"] or "").strip().upper().replace("-", ".").replace("/", "."): (r["ISSUERNAME"] or "").strip().title() for r in csv.DictReader(io.TextIOWrapper(f, "utf-8", errors="replace"), delimiter="\t", quoting=csv.QUOTE_NONE)}


async def daily(root, new, slow):
    if (new / "daily.pkl").exists():
        return
    with open(root / "daily.pkl", "rb") as f:
        d = pickle.load(f)
    bars, names, extra, called = d["bars"], d["names"], {}, {}
    with gzip.open(root / "sec_events.json.gz", "rt") as f:
        want = sorted({e[1] for e in json.load(f)} - set(bars) - set(names))
    async with httpx.AsyncClient(timeout=120, headers=AGENT, follow_redirects=True) as web:
        for y in range(2019, 2027):
            for q in range(1, 5):
                r = await web.get(SETS.format(y, q))
                await asyncio.sleep(0.2)
                if r.status_code == 200:
                    called |= await asyncio.to_thread(issuers, r.content)
    want = [s for s in want if not FUNDS.search(called.get(s, ""))]
    print(f"WHOLE {len(want):,} tickers to look for, {sum(s in called for s in want):,} with a name", flush=True)
    for i in range(0, len(want), 100):
        for adj in ("raw", "all"):
            async for s, rows in slow.bars(want[i:i + 100], "1Day", START, datetime.now(timezone.utc) - timedelta(minutes=16), adj):
                extra.setdefault(s, {}).setdefault(adj, []).extend((datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(NY).toordinal(), b["o"], b["h"], b["l"], b["c"], b["v"], b["vw"]) for b in rows)
    keep = {}
    for s, x in extra.items():
        raw, adj = np.array(x.get("raw", []), float).reshape(-1, 7), np.array(x.get("all", []), float).reshape(-1, 7)
        if len(raw) and len(raw) == len(adj) and (raw[:, 0] == adj[:, 0]).all():
            keep[s] = {"day": raw[:, 0].astype(int), "raw": raw[:, 4], "dollars": raw[:, 5] * raw[:, 6], "o": adj[:, 1], "h": adj[:, 2], "l": adj[:, 3], "c": adj[:, 4]}
    keep = {s: b for s, b in keep.items() if liquid(b).any()}
    # a dropped company joins the headline reader only if its name is not already another ticker's, such as after a rename
    known = press.company_index(names)
    more = {s: called[s] for s in keep if called.get(s) and not set(press.company_index({s: called[s]})) & set(known)}
    print(f"WHOLE {len(keep):,} added stocks were ever big enough to trade, {len(more):,} of them new to the headline reader", flush=True)
    with open(new / "daily.tmp", "wb") as f:
        pickle.dump({"names": names | more, "bars": bars | keep, "added": sorted(keep)}, f)
    (new / "daily.tmp").rename(new / "daily.pkl")


async def grid(root, new, slow):
    with open(new / "daily.pkl", "rb") as f:
        d = pickle.load(f)
    folder, by = new / "grid", {}
    folder.mkdir(exist_ok=True)
    for s in d["added"]:
        b = d["bars"][s]
        for day in b["day"][liquid(b) & (b["day"] >= FIRST.toordinal())]:
            by.setdefault(int(day), []).append(s)
    todo = [p for p in sorted((root / "grid").glob("*.pkl")) if not (folder / p.name).exists()]
    print(f"WHOLE prices for {len(todo):,} days, {np.mean([len(v) for v in by.values()]):.0f} added stocks a day", flush=True)
    spots, gate, left = {5 * int(x) for g in GRID for x in (g - 1, g)}, asyncio.Semaphore(6), [len(todo)]

    async def one(path):
        async with gate:
            n, out = int(path.stem), {}
            day = datetime.fromordinal(n)
            start = day.replace(hour=9, minute=30, tzinfo=NY)
            if n in by:
                length = 210 if day.date() in HALF_DAYS else 390
                async for s, rows in slow.bars(by[n], "5Min", start.astimezone(timezone.utc), (start + timedelta(minutes=length - 1)).astimezone(timezone.utc), "all"):
                    out.setdefault(s, []).extend((seconds(b["t"]) // 300, b["c"], b["vw"]) for b in rows if (seconds(b["t"]) - start.timestamp()) / 60 in spots)
            with open(path, "rb") as f:
                have = pickle.load(f)
            have |= {s: np.array(sorted(r), float) for s, r in out.items() if r}
            with open(folder / f"{n}.tmp", "wb") as f:
                pickle.dump(have, f)
            (folder / f"{n}.tmp").rename(folder / path.name)
            left[0] -= 1
            if left[0] % 100 == 0:
                print(f"WHOLE prices: {left[0]:,} days to go, {slow.count:,} requests so far", flush=True)
    await asyncio.gather(*(one(p) for p in todo))


async def main(root):
    new = root / "whole"
    new.mkdir(exist_ok=True)
    async with httpx.AsyncClient(timeout=60) as client:
        slow = Slow(client)
        await daily(root, new, slow)
        for name in ("sec_events.json.gz", "halt_events.json.gz", "result.json"):
            shutil.copy(root / name, new / name)
        if not (new / "press2").exists():
            (new / "press2").symlink_to(root / "press2")
        jobs = [grid(root, new, slow)]
        if not (new / "press_events.json.gz").exists():
            jobs.append(press.build(new))
        await asyncio.gather(*jobs)
    await full.main(new)
