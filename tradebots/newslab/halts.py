"""Trading halts for pending news and volatility pauses, from Nasdaq, for every US exchange. The signal is the resumption."""
import asyncio
import gzip
import json
import re
from datetime import date, datetime, timedelta

import httpx

from ..config import NY

URL = "https://www.nasdaqtrader.com/rss.aspx?feed=tradehalts&haltdate={:%m%d%Y}"
ITEM = re.compile(r"<item>(.*?)</item>", re.S)


def _tag(x, name):
    m = re.search(rf"<ndaq:{name}>(.*?)</ndaq:{name}>", x, re.S)
    return m[1].strip() if m else ""


def read(text: str) -> list:
    out = {}
    for x in ITEM.findall(text):
        code, s = _tag(x, "ReasonCode"), _tag(x, "IssueSymbol").replace("-", ".")
        day, at = _tag(x, "ResumptionDate"), _tag(x, "ResumptionTradeTime")
        name = "news_halt" if code in ("T1", "T2", "T3") else "volatility_pause" if code in ("LUDP", "LUDS", "M") else None
        if name and day and at:
            t = datetime.strptime(f"{day} {at.split('.')[0].strip()}", "%m/%d/%Y %H:%M:%S").replace(tzinfo=NY).timestamp()
            out[(t, s, f"exchange: {name}")] = 1
    return [[*k, f"{k[1]}{datetime.fromtimestamp(k[0], NY).date()}halt"] for k in out]


async def main(root):
    folder = root / "halts"
    folder.mkdir(exist_ok=True)
    d, end = date(2019, 10, 1), datetime.now(NY).date()
    async with httpx.AsyncClient(timeout=30, headers={"User-Agent": "stock-paper-bots/1.0"}, follow_redirects=True) as c:
        while d < end:
            f = folder / f"{d}.json"
            if d.weekday() < 5 and not f.exists():
                for attempt in range(5):
                    try:
                        r = await c.get(URL.format(d))
                        if r.status_code == 200 and "<rss" in r.text:
                            f.write_text(json.dumps(read(r.text)))
                            break
                    except httpx.TransportError:
                        pass
                    await asyncio.sleep(10 * (attempt + 1))
                await asyncio.sleep(1)
                if d.day < 4:
                    print(f"Halts: read to {d}", flush=True)
            d += timedelta(days=1)
    rows = sorted(r for f in folder.glob("*.json") for r in json.loads(f.read_text()))
    with gzip.open(root / "halt_events.json.gz", "wt") as z:
        json.dump(rows, z)
    print(f"Halt events: {len(rows):,}", flush=True)
