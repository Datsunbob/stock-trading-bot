"""The research service: collects data once, runs a round, writes the results to the log, and stops."""
import asyncio
import logging

import numpy as np

from .. import config, data, filings
from . import run, stocks

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("lab")


async def main():
    data.GATE.rate = 120 / 60  # leaves room for the live bots, which share the account's limit
    folder = config.DATA_DIR / "lab"
    folder.mkdir(parents=True, exist_ok=True)
    d, f = await asyncio.gather(stocks.download(folder), dates_of_results(folder))
    recent = d["dollars"][-61:-1]
    top = sorted(zip(-np.nanmedian(recent, 0), d["ids"], d["names"]))[:40]
    log.info("biggest now: %s", ", ".join(f"{s}" for _, s, _ in top))
    return d, f, folder


async def dates_of_results(folder):
    names = {}
    async with data.new_client(90) as client:
        for a in await stocks._json(client, "https://paper-api.alpaca.markets/v2/assets", {"asset_class": "us_equity"}):
            n = a.get("name") or ""
            if n and not stocks.FUND_WORDS.search(n) and not stocks.NOT_COMMON.search(n):
                names[a["symbol"]] = n
    return await filings.fetch(names, folder / "filings2016.json.gz", since="2016-06-01", progress=log.info)

if __name__ == "__main__":
    d, f, folder = asyncio.run(main())
    out = run.run(d, f, folder)
    log.info("luck %s champion %s", out["luck"], out["champion"])
    run.show(out, "choose")
    for block in ("confirm", "sealed"):  # opened for the one champion only
        run.show(out, block, {out["champion"]})
    log.info("ROUND DONE")
