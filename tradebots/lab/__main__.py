"""The research service: collects data once, runs what STAGE asks for, writes the results to the log, and stops."""
import asyncio
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .. import config, data, filings
from . import catalyst_hours, costs, evening, evening_daily, extended, extended2, full, old_news, run, sample, seconds, stocks

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("lab")


async def collect():
    folder = config.DATA_DIR / "lab"
    folder.mkdir(parents=True, exist_ok=True)
    d, f = await asyncio.gather(stocks.download(folder), dates_of_results(folder))
    return d, f, folder


async def dates_of_results(folder):
    names = {}
    async with data.new_client(90) as client:
        for a in await stocks._json(client, "https://paper-api.alpaca.markets/v2/assets", {"asset_class": "us_equity"}):
            n = a.get("name") or ""
            if n and not stocks.FUND_WORDS.search(n) and not stocks.NOT_COMMON.search(n):
                names[a["symbol"]] = n
    return await filings.fetch(names, folder / "filings2016.json.gz", since="2016-06-01", progress=log.info)


async def probe_trades():
    """How many IEX trades a day each streamed name has, year by year, and how far back they go."""
    from datetime import date

    from .. import market
    from ..fast import SYMBOLS, _pages
    async with data.new_client(90) as client:
        for d in (date(2020, 1, 15), date(2020, 9, 16), date(2022, 6, 15), date(2024, 6, 12), date(2026, 6, 10)):
            async def count(s):
                a, z = market.hours(d)
                n = pages = 0
                async for b in _pages(client, f"{data._ALPACA}/{s}/trades", {"start": a.isoformat(), "end": z.isoformat(), "limit": 10000, "feed": "iex"}):
                    n, pages = n + len(b.get("trades") or []), pages + 1
                return s, n, pages
            x = await asyncio.gather(*(count(s) for s in SYMBOLS))
            log.info("TRADES %s total %d pages %d %s", d, sum(y[1] for y in x), sum(y[2] for y in x), {s: n for s, n, _ in x})


async def probe_overnight():
    """Do whole-market prices exist for the exchanges' new overnight session (9 PM to 4 AM New York)?"""
    from ..fast import _pages
    async with data.new_client(90) as client:
        for a, z in (("2026-12-15T02:00:00Z", "2026-12-15T09:00:00Z"), ("2026-12-30T02:00:00Z", "2026-12-30T09:00:00Z"), ("2026-12-31T02:00:00Z", "2026-12-31T09:00:00Z")):
            for s in ("SPY", "QQQ", "NVDA", "TSLA", "AAPL"):
                bars = []
                async for b in _pages(client, f"{data._ALPACA}/{s}/bars", {"timeframe": "1Min", "start": a, "end": z, "limit": 10000, "feed": "sip"}):
                    bars += b.get("bars") or []
                log.info("OVERNIGHT %s %s minutes %d dollars %.0f", a[:10], s, len(bars), sum(x["c"] * x["v"] for x in bars))


def rounds(d, f, folder):
    for rnd in (run.r1, run.round2):
        path = folder / f"{getattr(rnd, 'NAME', 'round1')}.json"
        ready = not path.exists()
        out = run.run(d, f, folder, rnd=rnd) if ready else json.loads(path.read_text())
        log.info("%s luck %s champion %s", path.stem, out["luck"], out["champion"])
        run.show(out, "choose")
        for block in ("confirm", "sealed") if out["champion"] else ():  # opened for the one champion only
            run.show(out, block, {out["champion"]})
        if ready and out["champion"]:
            run.look_inside(out["champion"], rnd)


def main(stage):
    if stage == "probe":
        asyncio.run(probe_trades())
    elif stage == "full":
        from ..stock_desk import VARIANTS
        d, f, folder = asyncio.run(collect())
        (folder / "full.json").write_text(json.dumps(full.record(d, f, VARIANTS.values())))
    elif stage == "sample":
        asyncio.run(sample.main())
    elif stage == "news":
        old_news.report(*asyncio.run(old_news.collect(config.DATA_DIR / "lab")))
    elif stage == "whole":  # the portfolios again, with the companies that Alpaca's own list leaves out
        import pandas as pd
        from ..stock_desk import VARIANTS
        folder = config.DATA_DIR / "lab"
        more = pd.read_csv(Path(__file__).parent / "missing.csv", keep_default_na=False).set_index("symbol").company.to_dict()
        d = asyncio.run(stocks.download(folder, path=folder / "stocks_whole.npz", more=more))
        log.info("WHOLE %d of %d missing companies were ever heavily traded: %s", sum(str(s) in more for s in d["ids"]), len(more), " ".join(str(s) for s in d["ids"] if str(s) in more))
        full.record(d, asyncio.run(dates_of_results(folder)), VARIANTS.values(), "WHOLE")
    elif stage == "exits":
        from ..stock_desk import VARIANTS
        folder = config.DATA_DIR / "lab"
        d = asyncio.run(stocks.download(folder, path=folder / "stocks_whole.npz"))  # saved by "whole"
        full.exits(d, asyncio.run(dates_of_results(folder)), list(VARIANTS.values()))
    elif stage == "falls":
        from ..stock_desk import VARIANTS
        from . import portfolio_falls
        folder = config.DATA_DIR / "lab"
        d = asyncio.run(stocks.download(folder, path=folder / "stocks_whole.npz"))  # saved by "whole"
        portfolio_falls.check(d, asyncio.run(dates_of_results(folder)), VARIANTS.values())
    elif stage == "rest":
        async def rest():
            folder = config.DATA_DIR / "lab"
            side = asyncio.create_task(seconds.prepare(folder / "seconds"))
            await costs.study(folder)
            return await side
        seconds.report(seconds.study(config.DATA_DIR / "lab" / "seconds", asyncio.run(rest())))
    elif stage == "extended2":
        asyncio.run(extended2.study(config.DATA_DIR / "lab"))
    elif stage == "late_volume":   # does a decision day's volume from after 16:30 change what the evening portfolios buy?
        from ..feed import KNOWN
        from ..stock_desk import VARIANTS

        async def given():
            folder = config.DATA_DIR / "lab"
            return await stocks.download(folder, path=folder / "stocks_whole.npz"), await dates_of_results(folder)
        d, first = run.load(*asyncio.run(given()))
        full_day, g = d["dollars"].copy(), np.random.default_rng(1)
        mine = {i: VARIANTS[i] for i in KNOWN["evening_stocks"]}
        base, cache = {}, {}
        for i, v in mine.items():
            base[i] = run.held(v, d, first, cache=cache)
        days = sorted({int(t) for when, _, _ in base.values() for t in when if t + 1 < len(d["dates"])})
        same = total = moved = 0
        for t in days[::4]:        # without up to a fifth of that day's dollars, another share for each stock
            d["dollars"][t] = full_day[t] * g.uniform(.8, 1, full_day.shape[1])
            cache = {}
            for i, v in mine.items():
                when, idx, w = run.held(v, d, first, cache=cache)
                k, k0 = np.flatnonzero(when == t), np.flatnonzero(base[i][0] == t)
                if len(k) and len(k0):
                    a, b = ({int(j): float(x) for j, x in zip(ix[n], ww[n]) if j >= 0} for ix, ww, n in ((idx, w, k[0]), (base[i][1], base[i][2], k0[0])))
                    change = sum(abs(a.get(j, 0) - b.get(j, 0)) for j in {*a, *b}) / 2
                    total, same, moved = total + 1, same + (change < 1e-9), moved + change
            d["dollars"][t] = full_day[t]
        log.info("LATEVOL %d decisions, %d unchanged, average share of the account bought differently %.4f", total, same, moved / max(total, 1))
    elif stage == "cost_tables":
        for symbol, (at, cost) in extended2.cost_table(config.DATA_DIR / "lab").items():
            log.info("COSTTABLE %s", json.dumps({"s": symbol, "at": at.tolist(), "cost": [round(x, 8) for x in cost.tolist()]}))
    elif stage == "extended":
        asyncio.run(extended.study(config.DATA_DIR / "lab"))
    elif stage == "catalyst_hours":
        asyncio.run(catalyst_hours.study(config.DATA_DIR / "lab"))
    elif stage == "evening_daily":
        asyncio.run(evening_daily.study(config.DATA_DIR / "lab"))
    elif stage == "overnight":
        asyncio.run(probe_overnight())
    elif stage == "evening_funds":
        from .. import market
        from ..config import NY
        asyncio.run(evening.funds(config.DATA_DIR / "lab", market.as_int(market.next_open(datetime.now(NY)).date())))
    elif stage == "evening":
        from ..stock_desk import VARIANTS

        async def evenings():
            folder = config.DATA_DIR / "lab"
            d = await stocks.download(folder, path=folder / "stocks_whole.npz")  # saved by "whole"
            await evening.portfolios(folder, d, await dates_of_results(folder), list(VARIANTS.values()))
        asyncio.run(evenings())
    elif stage == "sheets":
        asyncio.run(costs.sheets(config.DATA_DIR / "lab"))
    elif stage == "costs":
        asyncio.run(costs.study(config.DATA_DIR / "lab"))
    elif stage == "history":  # the news test, then the cost test, while the trades download in the background
        async def everything():
            folder = config.DATA_DIR / "lab"
            side = asyncio.create_task(seconds.prepare(folder / "seconds"))
            old_news.report(*await old_news.collect(folder))
            await costs.study(folder)
            return await side
        seconds.report(seconds.study(config.DATA_DIR / "lab" / "seconds", asyncio.run(everything())))
    elif stage == "seconds":
        folder = config.DATA_DIR / "lab" / "seconds"
        seconds.report(seconds.study(folder, asyncio.run(seconds.prepare(folder))))
    elif stage == "rounds":
        rounds(*asyncio.run(collect()))


if __name__ == "__main__":
    data.GATE.rate = float(os.environ.get("LAB_RATE", 120)) / 60  # the live bots share the account's limit
    for name in os.environ.get("STAGE", "rounds").split(","):
        try:
            main(name)
            log.info("STAGE DONE %s", name)
        except Exception:  # the next stage does not depend on this one
            log.exception("STAGE FAILED %s", name)
    time.sleep(10 ** 8)  # finished: stay idle instead of restarting
