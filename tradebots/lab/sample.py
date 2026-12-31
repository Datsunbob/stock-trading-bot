"""Prints price files for a few stocks to the log, so an outside reviewer can recompute some results from raw prices."""
import asyncio
import base64
import io
import logging
from datetime import datetime, timedelta

import numpy as np

from .. import config, data, fast

log = logging.getLogger("lab")
DAILY = ["SPY", "QQQ", "NVDA", "KO", "MSTR", "OKTA", "IONQ", "PBF", "ASTS", "XOM"]
MINUTES = ["SPY", "NVDA", "MRNA"]


async def main():
    out = {}
    for s, b in (await data.fetch_daily(DAILY, datetime.now() - timedelta(days=int(365.25 * config.YEARS) + 400))).items():
        out |= {f"D.{s}.{k}": np.asarray(x) if k == "date" else np.asarray(x, np.float32) for k, x in b.items()}
    async with data.new_client(90) as client:
        for s in MINUTES:
            rows = []
            async for body in fast._pages(client, f"{data._ALPACA}/{s}/bars", {"timeframe": "1Min", "start": (datetime.now(config.NY) - timedelta(days=int(365.25 * config.YEARS))).isoformat(), "end": datetime.now(config.NY).strftime("%Y-%m-%dT00:00:00-05:00"), "limit": 10000, "adjustment": "all", "feed": "sip"}):
                rows += body.get("bars") or []
            b = fast.resample(fast._minutes(rows), 900)
            out |= {f"M.{s}.{k}": x if k == "t" else x.astype(np.float32) for k, x in b.items()}
    f = io.BytesIO()
    np.savez_compressed(f, **out)
    text = base64.b64encode(f.getvalue()).decode()
    parts = [text[i:i + 12000] for i in range(0, len(text), 12000)]
    for i, p in enumerate(parts):
        log.info("FILE %d %d %s", i, len(parts), p)
        await asyncio.sleep(.05)
