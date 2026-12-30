"""The research service: collects data once, runs a round, writes the results to the log, and stops."""
import asyncio
import json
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
    size = np.nan_to_num(np.nanmean(d["dollars"][-61:-1], 0))
    log.info("biggest now: %s", ", ".join(str(d["ids"][j]) for j in np.argsort(-size)[:40]))
    for y in range(2016, int(d["dates"][-1]) // 10000 + 1):  # stocks that later vanished should be common in the early years
        t = np.flatnonzero(np.asarray(d["dates"]) // 10000 == y)[-1]
        had = np.isfinite(d["c"][t])
        log.info("end of %d: %d securities traded, %d of them gone today", y, had.sum(), (had & np.isnan(d["c"][-1])).sum())
    return d, f, folder


async def dates_of_results(folder):
    names = {}
    async with data.new_client(90) as client:
        for a in await stocks._json(client, "https://paper-api.alpaca.markets/v2/assets", {"asset_class": "us_equity"}):
            n = a.get("name") or ""
            if n and not stocks.FUND_WORDS.search(n) and not stocks.NOT_COMMON.search(n):
                names[a["symbol"]] = n
    return await filings.fetch(names, folder / "filings2016.json.gz", since="2016-06-01", progress=log.info)


async def later_funds():
    """Past results of the fund rules suggested later, on our own prices, before they may trade."""
    from datetime import datetime

    from .. import index_bots as ib, market
    raw = await data.fetch_daily(list(ib.FUNDS), datetime(2015, 12, 28))
    last = market.previous_session(datetime.now(config.NY).date())
    raw = {k: {x: y[b["date"] <= market.as_int(last)] for x, y in b.items()} for k, b in raw.items()}
    s = ib.study(raw, market.as_int(market.next_open(market.hours(last)[1]).date()))
    log.info("funds to %s, %d sessions missing", s["last"], s["missing"])
    for r in s["rows"]:
        if r["group"] in ("later", "control") or r["id"] in ("lev-trend-QLD", "trend-QQQ-150-bil"):
            log.info("fund %s | %s | switches lately %s", r["id"], " | ".join(f"{p} {100 * r[p]['cagr']:.1f}%/y drop {100 * r[p]['mdd']:.0f}% vol {100 * r[p]['vol']:.0f}% trades {r[p]['turnover']:.1f}" for p in ("all", "early", "choose", "check")), r["orders"][-3:])
            log.info("fund %s by year %s, now %s", r["id"], r["years"], r["weights"])


if __name__ == "__main__":
    d, f, folder = asyncio.run(main())
    asyncio.run(later_funds())
    ready = False
    for rnd in (run.r1, run.round2):
        path = folder / f"{getattr(rnd, 'NAME', 'round1')}.json"
        if path.exists():  # done already
            out = json.loads(path.read_text())
        else:
            out = run.run(d, f, folder, rnd=rnd)
            ready = True
        log.info("%s luck %s champion %s", path.stem, out["luck"], out["champion"])
        run.show(out, "choose")
        for block in ("confirm", "sealed") if out["champion"] else ():  # opened for the one champion only
            run.show(out, block, {out["champion"]})
        if ready and out["champion"]:
            run.look_inside(out["champion"], rnd)
    log.info("ROUND DONE")
