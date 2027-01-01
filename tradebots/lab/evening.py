"""The fund strategies and stock portfolios, trading the evening they decide instead of the next morning.

The decision needs the whole market's closing prices, which reach us about 16 minutes after the close. So the order goes in at
16:25 New York and fills at the first price of the five minutes from then, if the stock traded at least $20,000 in them. If not,
it waits for the next open, as now. Same rules, same days, nothing tuned. The evening's quoted spread is measured on a
sample of the orders that filled then. Every trade pays a blend of it and the usual cost, by the share that filled in the evening."""
import asyncio
import json
import logging
from datetime import date, datetime, timedelta

import numpy as np

from .. import data, falls, fast, index_bots
from ..config import NY
from . import costs, round1 as r1, run
from .portfolio import rebalance

log = logging.getLogger("lab")
AT, ENOUGH = (16, 25), 20000.0


def symbol(x) -> str:
    return str(x).split("#")[0].replace("-", ".")  # Alpaca writes BRK.B


async def prices(path, want: dict) -> dict:
    """{(day, symbol): [first price, dollars traded]} of the five minutes from 16:25, on the daily history's adjustment.
    want: {day number 20260102: symbols}."""
    have = json.loads(path.read_text()) if path.exists() else {}
    todo, gate = {d: sorted(set(s) - set(have.get(str(d), {}))) for d, s in want.items()}, asyncio.Semaphore(8)
    async with data.new_client(60) as client:
        async def one(d, names):
            a = datetime.strptime(str(d), "%Y%m%d").replace(hour=AT[0], minute=AT[1], tzinfo=NY)
            got, back = dict.fromkeys(names), {symbol(n): n for n in names}
            async with gate:
                for i in range(0, len(names), 200):
                    async for body in fast._pages(client, f"{data._ALPACA}/bars", {"symbols": ",".join(symbol(n) for n in names[i:i + 200]), "timeframe": "5Min", "start": a.isoformat(), "end": (a + timedelta(minutes=4, seconds=59)).isoformat(), "limit": 10000, "adjustment": "all", "feed": "sip"}):
                        for s, b in (body.get("bars") or {}).items():
                            got[back[s]] = [b[0]["o"], b[0]["vw"] * b[0]["v"]]
            have.setdefault(str(d), {}).update(got)
        await asyncio.gather(*(one(d, s) for d, s in todo.items() if s))
    path.write_text(json.dumps(have))
    return {(int(d), s): x for d, v in have.items() for s, x in v.items()}


async def half_spreads(path, orders, n=500) -> dict:
    """Mean half spread in basis points at 16:25, over a random sample of the (day, symbol) orders. The mean, not the
    median, because a few very wide ones are what hurts."""
    if path.exists():
        return json.loads(path.read_text())
    pick = [orders[i] for i in np.random.default_rng(5).permutation(len(orders))[:n]]
    gate, got = asyncio.Semaphore(8), []
    async with data.new_client(60) as client:
        async def one(d, s):
            a = datetime.strptime(str(d), "%Y%m%d").replace(hour=AT[0], minute=AT[1], tzinfo=NY)
            async with gate:
                body = await anext(fast._pages(client, f"{data._ALPACA}/{symbol(s)}/quotes", {"start": a.isoformat(), "end": (a + timedelta(minutes=2)).isoformat(), "limit": 2000, "feed": "sip"}))
            x = costs.half_spread(body.get("quotes") or [], a.timestamp(), a.timestamp() + 120)
            if np.isfinite(x):
                got.append(x)
        await asyncio.gather(*(one(*x) for x in pick))
    q = np.minimum(got, 300)  # a quote wider than 6% is nobody's price: a limit order would wait for the morning
    out = {"mean": float(q.mean()), "median": float(np.median(q)), "p90": float(np.quantile(q, .9)), "quoted": len(got), "asked": len(pick)}
    path.write_text(json.dumps(out))
    return out


def moved(close, nxt, got) -> tuple:
    """The price an order gets, and whether it filled in the evening. A price over 40% from the close is taken as an error."""
    ok = got is not None and got[1] >= ENOUGH and close > 0 and abs(got[0] / close - 1) <= .4
    return (got[0], True) if ok else (nxt, False)


def line(kind, i, name, day, a, eq, spy, before):
    """One result: dollars on $1,000 in the last seven years and since the start, with and without the evening."""
    r = falls.judge(day[a:], eq[a:], (day, spy))
    r0 = falls.judge(day[a:], before[a:], (day, spy))
    verdict = "early" if r["early"] else "hold" if r["hold"] else "ok"
    log.info("EVENING %s", json.dumps({"kind": kind, "id": i, "name": name, "evening": r["pnl"], "morning": r0["pnl"], "spy": r["spy_pnl"], "drop": r["worst"], "morning_drop": r0["worst"], "rule": verdict, "years": falls.by_year(day[a:], eq[a:])}))


def ordinals(dates):
    return np.array([date(int(x) // 10000, int(x) // 100 % 100, int(x) % 100).toordinal() for x in dates])


async def portfolios(folder, raw, filings, variants):
    d, first = run.load(raw, filings)
    dates, cache, want = np.asarray(d["dates"]), {}, {}
    plans = {v.id: run.held(v, d, first, cache=cache) for v in variants}
    for when, idx, _ in plans.values():
        was = np.array([], int)
        for t, row in zip(when, idx):
            now = row[row >= 0]
            if t + 1 < len(dates):
                want.setdefault(int(t), set()).update(now.tolist(), was.tolist(), [r1.SPY])
            was = now
    got = await prices(folder / "evening_stocks.json", {int(dates[t]): {symbol(d["ids"][j]) for j in js} for t, js in want.items()})
    O, done, asked, filled = d["po"].copy(), 0, 0, set()
    for t, js in want.items():
        for j in js:
            O[t + 1, j], ok = moved(d["pc"][t, j], d["po"][t + 1, j], got.get((int(dates[t]), symbol(d["ids"][j]))))
            done, asked = done + ok, asked + 1
            if ok:
                filled.add((int(dates[t]), symbol(d["ids"][j])))
    spread = await half_spreads(folder / "evening_spread_stocks2.json", sorted(filled))
    log.info("EVENING stocks: %d of %d orders could fill, half spread %s", done, asked, json.dumps(spread))
    pay, day, spy = run.costs(d), ordinals(dates), np.asarray(d["pc"][:, r1.SPY], float)
    dear, a = pay + done / asked * np.maximum(spread["mean"] / 1e4 - pay, 0), int(np.searchsorted(dates, 20200101)) - 1
    for v in variants:
        eq = rebalance(O, d["pc"], d["live"], *plans[v.id], dear, 0, first)[0]
        line("stock", v.id, v.name, day, a, eq, spy, run.curve(v, d, first, cache=cache)[0])


async def funds(folder, following):
    raw = await data.fetch_daily(list(index_bots.FUNDS), datetime(2015, 12, 28))
    dates = raw["SPY"]["date"]
    for f in index_bots.FUNDS:
        dates = np.intersect1d(dates, raw[f]["date"])
    px = {f: {k: raw[f][k][np.isin(raw[f]["date"], dates)] for k in ("o", "h", "l", "c", "date")} for f in index_bots.FUNDS}
    ends, first = index_bots.period_ends(dates, following), int(np.searchsorted(dates, index_bots.START)) - 1
    days = sorted({int(dates[t]) for r in index_bots.RULES for t, w in enumerate(index_bots.targets(r, px, ends, first)) if w is not None and t >= first and t + 1 < len(dates)})
    got = await prices(folder / "evening_funds.json", {d: index_bots.FUNDS for d in days})
    late, done, filled = {f: x | {"o": x["o"].copy()} for f, x in px.items()}, 0, []
    at = {int(x): t for t, x in enumerate(dates)}
    for (d, f), x in got.items():
        if d in at and at[d] + 1 < len(dates):
            late[f]["o"][at[d] + 1], ok = moved(px[f]["c"][at[d]], px[f]["o"][at[d] + 1], x)
            done += ok
            if ok:
                filled.append((d, f))
    spread = await half_spreads(folder / "evening_spread_funds2.json", sorted(filled))
    log.info("EVENING funds: %d of %d orders could fill, half spread %s", done, len(got), json.dumps(spread))
    day, a = ordinals(dates), int(np.searchsorted(dates, 20200101)) - 1
    spy = np.asarray(px["SPY"]["c"], float)
    usual = np.mean([index_bots.COST[f] for f in index_bots.FUNDS])
    for r in index_bots.RULES:
        before = index_bots.simulate(r, px, ends, first)["equity"]
        after = index_bots.simulate(r, late, ends, first, cost=1 + done / len(got) * max(spread["mean"] / 1e4 / usual - 1, 0))["equity"]
        line("fund", r.id, r.name, day, a, after, spy, before)
