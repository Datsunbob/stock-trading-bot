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
    elif stage == "rehearse":      # the live early and after-hours desk on real minutes, against the long test's saved ones
        asyncio.run(rehearse())
    elif stage == "rehearse_late":  # the live early and evening catalyst desk on real news and prices, against the long test's saved days
        asyncio.run(rehearse_late())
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


async def rehearse_late(start="2026-12-07", end="2026-12-30"):
    import tempfile
    from datetime import date
    from pathlib import Path
    from .. import catalyst as cat, catalyst_late as cl, stops
    from ..catalyst_desk import _load
    from ..trader import Store
    cl.START = date.fromisoformat(start)
    home = Path(tempfile.mkdtemp())
    store = Store(home / "x.db")
    store.db.executescript(stops.SCHEMA)
    desk, root = cl.CatalystLate(store, home / "late"), config.DATA_DIR / "lab"
    import shutil
    had = [f for f in (root / "catalyst2").glob("raw_2026*.json.gz")]
    for f in had:
        shutil.copy2(f, desk.folder / f.name)    # the headlines the long test read; a month read before it ended is read again
    log.info("LATE months of news at hand: %s", sorted(f.name for f in had))
    began = time.time()
    async with data.new_client(60) as client:
        await desk.collect(client, date.fromisoformat(end))
    desk.replay()
    keep = lambda days: [d for d in days if cl.number(cl.START) <= d["day"] <= cl.number(date.fromisoformat(end))]
    a = keep(_load([root / "catalyst2" / f"days_202612_v2.pkl.gz"]))
    b = {d["day"]: d for d in keep(_load([root / "catalyst_hours" / "ext2_202612.pkl.gz"]))}
    mine = [len(d["setups"]) for d in desk.days["regular"].values()], [len(d["setups"]) for d in desk.days["extra"].values()]
    log.info("LATE collected in %.0f s, setups live %s %s, test %s %s", time.time() - began, *mine, [len(d["setups"]) for d in a], [len(d["setups"]) for d in b.values()])
    off, n = [], [0, 0]
    for p in cat.PLANS:                          # every rule, so the comparison rests on many trades
        for size in (.5, 1.0):
            x = cl.test.run(p, cl.joined(desk.days["regular"]), {d["day"]: d for d in cl.joined(desk.days["extra"])}, size, "free")
            y = cl.test.run(p, a, b, size, "free")
            off.append(float(x["curve"][-1] - y["curve"][-1]))
            n[0] += len(x["log"]); n[1] += len(y["log"])
    log.info("LATE %d runs, largest difference $%.2f, %d over $1, trades %s", len(off), max(map(abs, off)), sum(abs(x) > 1 for x in off), n)
    log.info("LATE page %s", json.dumps([{k: r[k] for k in ("id", "live_pnl", "trades", "holding")} for r in desk.page()["rows"]]))


async def rehearse(start="2026-12-07"):
    import resource
    import tempfile
    from datetime import date, timedelta
    from .. import fast, longer_desk as ld, stops
    from ..strategies import Bars
    from ..trader import Store
    ld.START = date.fromisoformat(start)
    home = Path(tempfile.mkdtemp())
    store = Store(home / "x.db")
    store.db.executescript(stops.SCHEMA)
    desk = ld.LongerDesk(store, config.DATA_DIR / "lab" / "rehearsal")
    async with data.new_client(60) as client:
        await desk.step(client, datetime.now(config.NY))
    with np.load(config.DATA_DIR / "lab" / "extended" / "SPY.npz") as z:
        newest = datetime.fromtimestamp(float(z["t"][-1]), config.NY).date()
    desk.days = {d: x for d, x in desk.days.items() if d <= newest}      # the saved test minutes stop here
    desk.upto = desk._end(newest).timestamp()
    async with data.new_client(60) as client:      # the minutes are kept between rehearsals, but this store starts empty
        for d in sorted(desk.days):
            if d.isoformat() not in desk.adjusted:
                await desk._adjust(client, d)
    began = time.time()
    desk.rows = desk.replay()
    log.info("REHEARSE %d bots, replay %.1f s, memory %d MB, minutes to %s, adjustments %s", len(desk.rows), time.time() - began, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, datetime.fromtimestamp(desk.upto, config.NY), desk.factors[:6])
    begins, off, trades = datetime(ld.START.year, ld.START.month, ld.START.day, 4, tzinfo=config.NY).timestamp(), [], []
    for s in ld.SYMBOLS:
        with np.load(config.DATA_DIR / "lab" / "extended" / f"{s}.npz") as z:
            raw = {k: z[k].astype(float) for k in z.files}
        end = min(raw["t"][-1] + 60, desk.upto)
        sec = fast.session_seconds(raw["t"])[1]
        keep = (raw["t"] < end) & (raw["t"] > end - 86400 * ld.HISTORY) & (sec >= extended.EARLY) & (sec < extended.LATE)
        raw = {k: x[keep] for k, x in raw.items()}
        m, tm = extended2.prepare(raw, True), fast.terms(s)
        cost = extended2.minute_costs(m, [np.array(x) for x in ld.KNOWN["costs"][s]], tm.cost)
        for bot in (b for b in ld.KNOWN["bots"] if b["ticker"] == s):
            size, rule = 60 * bot["minutes"], ld.RULES[bot["sid"]]
            b = fast.resample(raw, size)
            x = Bars(*(b[k] for k in "ohlcv"))
            with np.errstate(all="ignore"):
                sig = [np.asarray(y, bool) for y in rule.rule(x)]
            r, eq, _ = extended2.play(m, b["c"], x.atr(), extended2.signals_at(b, size, m, True), sig, rule, fast.exposure(bot["book"], s, size), tm, size, begins, 0, cost)
            row = desk.rows[ld.bot_id(bot)]
            off.append(abs(row["equity"] - 1000 * eq[-1]))
            trades.append((row["trades"], int(r[:, 0].sum())))
            if off[-1] > 1:
                log.info("REHEARSE differs %s live %.2f test %.2f trades %s last test minute %s", ld.bot_id(bot), row["equity"], 1000 * eq[-1], trades[-1], datetime.fromtimestamp(end, config.NY))
    log.info("REHEARSE largest difference $%.2f, median $%.4f, over $1: %d of %d, trades live %d test %d", max(off), float(np.median(off)), sum(x > 1 for x in off), len(off), sum(a for a, _ in trades), sum(b for _, b in trades))


if __name__ == "__main__":
    data.GATE.rate = float(os.environ.get("LAB_RATE", 120)) / 60  # the live bots share the account's limit
    for name in os.environ.get("STAGE", "rounds").split(","):
        try:
            main(name)
            log.info("STAGE DONE %s", name)
        except Exception:  # the next stage does not depend on this one
            log.exception("STAGE FAILED %s", name)
    time.sleep(10 ** 8)  # finished: stay idle instead of restarting
