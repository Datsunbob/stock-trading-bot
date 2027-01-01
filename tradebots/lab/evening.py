"""The fund strategies and stock portfolios, trading the evening they decide instead of the next morning.

Same rules, same days, nothing tuned. The bot decides a millisecond before 16:30 New York, from the day's closing prices, the
dollars traded in the four full minutes from 16:25, and the quote standing at that moment. Orders that can't trade then go to the
next open. Funds move all at once or not at all; stock portfolios trade what they can and finish the rest at the open."""
import asyncio
import json
import logging
from datetime import date, datetime, timedelta

import numpy as np

from .. import data, falls, fast, index_bots
from ..config import NY
from . import round1 as r1, run

log = logging.getLogger("lab")
AT, ENOUGH = (16, 25), 20000.0


def symbol(x) -> str:
    return str(x).split("#")[0].replace("-", ".")  # Alpaca writes BRK.B


def line(kind, i, name, day, a, eq, spy, before):
    """One result: dollars on $1,000 in the last seven years and since the start, with and without the evening."""
    r = falls.judge(day[a:], eq[a:], (day, spy))
    r0 = falls.judge(day[a:], before[a:], (day, spy))
    verdict = "early" if r["early"] else "hold" if r["hold"] else "ok"
    log.info("EVENING %s", json.dumps({"kind": kind, "id": i, "name": name, "evening": r["pnl"], "morning": r0["pnl"], "spy": r["spy_pnl"], "drop": r["worst"], "morning_drop": r0["worst"], "rule": verdict, "years": falls.by_year(day[a:], eq[a:])}))


def ordinals(dates):
    return np.array([date(int(x) // 10000, int(x) // 100 % 100, int(x) % 100).toordinal() for x in dates])


WIDEST = 25.0  # half spread in basis points. A dearer quote waits for the morning


async def tonight(path, want: dict) -> dict:
    """{(day, fund): (price against that day's close, cost)} for the orders that could fill the same evening, using only what
    was known in time. want: {day: funds}. A millisecond before 16:30 New York the bot decides: enough must have traded in
    the four full minutes from 16:25 to 16:29, and the quote standing at that moment must be tight. Then it trades against that quote: its middle is the
    price, half its spread the cost, but never less than the cost the next-open test assumes. Orders are $1,000 or less, so the shares on show are enough."""
    have, gate = {}, asyncio.Semaphore(8)
    async with data.new_client(60) as client:
        closes = {}
        every = sorted({s for v in want.values() for s in v})
        for i in range(0, len(every), 100):
          async for body in fast._pages(client, f"{data._ALPACA}/bars", {"symbols": ",".join(every[i:i + 100]), "timeframe": "1Day", "start": f"{min(want) // 10000}-01-01", "end": (datetime.now(NY) - timedelta(minutes=20)).isoformat(), "limit": 10000, "adjustment": "raw", "feed": "sip"}):
            for s, b in (body.get("bars") or {}).items():
                closes |= {(int(x["t"][:10].replace("-", "")), s): x["c"] for x in b}

        async def one(d, names):
            a = datetime.strptime(str(d), "%Y%m%d").replace(hour=AT[0], minute=AT[1], tzinfo=NY)
            z, traded = a + timedelta(minutes=5), {}
            async with gate:
                async for body in fast._pages(client, f"{data._ALPACA}/bars", {"symbols": ",".join(names), "timeframe": "1Min", "start": a.isoformat(), "end": (z - timedelta(seconds=61)).isoformat(), "limit": 10000, "adjustment": "raw", "feed": "sip"}):
                    for s, b in (body.get("bars") or {}).items():
                        traded[s] = traded.get(s, 0) + sum(x["vw"] * x["v"] for x in b)
                for s in names:
                    if traded.get(s, 0) < ENOUGH or (d, s) not in closes:
                        continue
                    # newest first: the last quote before 16:30
                    body = await anext(fast._pages(client, f"{data._ALPACA}/{s}/quotes", {"start": (z - timedelta(minutes=1)).isoformat(), "end": (z - timedelta(milliseconds=1)).isoformat(), "limit": 1, "feed": "sip", "sort": "desc"}))
                    q = (body.get("quotes") or [None])[0]
                    if q and q["bp"] > 0 and q["ap"] >= q["bp"] and q["bs"] and q["as"] and (q["ap"] - q["bp"]) / (q["ap"] + q["bp"]) * 1e4 <= WIDEST:
                        have[f"{d} {s}"] = [(q["ap"] + q["bp"]) / 2 / closes[d, s], (q["ap"] - q["bp"]) / (q["ap"] + q["bp"])]
        await asyncio.gather(*(one(d, sorted(s)) for d, s in want.items()))
    path.write_text(json.dumps(have))
    return {(int(k.split()[0]), k.split()[1]): tuple(x) for k, x in have.items()}


def same_evening(rule, px, ends, first, night) -> tuple:
    """index_bots.simulate, but an order decided at a close trades that evening if every fund it touches can, and otherwise
    wholly at the next open. So no trade is ever sized or paid for with a price from another time. Returns equity, number of
    orders, number filled in the evening."""
    n, want, dates = len(px["SPY"]["c"]), index_bots.targets(rule, px, ends, first), px["SPY"]["date"]
    shares, cash, eq, order, asked, done = {}, 1.0, np.ones(n), None, 0, 0

    def trade(w, price, cost):
        nonlocal shares, cash
        old = {f: q * price[f] for f, q in shares.items()}
        value, fee = cash + sum(old.values()), 0.0
        for _ in range(20):
            fee = sum(cost[f] * abs(w.get(f, 0) * (value - fee) - old.get(f, 0)) for f in set(w) | set(old))
        shares, cash = {f: x * (value - fee) / price[f] for f, x in w.items() if x > 0}, 0.0

    for t in range(first, n):
        if order is not None:
            trade(order, {f: px[f]["o"][t] for f in index_bots.FUNDS}, index_bots.COST)
        eq[t] = cash + sum(q * px[f]["c"][t] for f, q in shares.items())
        now, order = {f: q * px[f]["c"][t] / eq[t] for f, q in shares.items()}, want[t]
        if order is not None and rule.kind == "vol" and shares and abs(index_bots._exposure(rule, order) - index_bots._exposure(rule, now)) < 0.10:
            order = None
        if order is None or t + 1 == n:
            continue
        asked += 1
        got = {f: night.get((int(dates[t]), f)) for f in {f for f, w in order.items() if w > 0} | set(shares)}
        if all(got.values()):
            trade({f: w for f, w in order.items() if w > 0}, {f: x[0] * px[f]["c"][t] for f, x in got.items()}, {f: max(x[1], index_bots.COST[f]) for f, x in got.items()})
            order, done = None, done + 1
    return eq, asked, done


async def funds(folder, following):
    raw = await data.fetch_daily(list(index_bots.FUNDS), datetime(2015, 12, 28))
    dates = raw["SPY"]["date"]
    for f in index_bots.FUNDS:
        dates = np.intersect1d(dates, raw[f]["date"])
    px = {f: {k: raw[f][k][np.isin(raw[f]["date"], dates)] for k in ("o", "h", "l", "c", "date")} for f in index_bots.FUNDS}
    ends, first = index_bots.period_ends(dates, following), int(np.searchsorted(dates, index_bots.START)) - 1
    want = {}
    for r in index_bots.RULES:
        held = set()
        for t, w in enumerate(index_bots.targets(r, px, ends, first)):
            if w is not None and t >= first and t + 1 < len(dates):
                want.setdefault(int(dates[t]), set()).update(w, held)
                held |= set(w)  # a skipped order can leave an older holding in place
    night = await tonight(folder / "tonight_funds4.json", want)
    night = {k: x for k, x in night.items() if abs(x[0] - 1) <= .4}
    log.info("EVENING funds: %d of %d orders could fill, mean half spread %.1f", len(night), sum(map(len, want.values())), 1e4 * np.mean([x[1] for x in night.values()]))
    day, a, spy = ordinals(dates), int(np.searchsorted(dates, 20200101)) - 1, np.asarray(px["SPY"]["c"], float)
    for r in index_bots.RULES:
        before = index_bots.simulate(r, px, ends, first)["equity"]
        after, asked, done = same_evening(r, px, ends, first, night)
        log.info("EVENING share %s", json.dumps({"id": r.id, "orders": asked, "evening": done}))
        line("fund", r.id, r.name, day, a, after, spy, before)


def at_open(qty, cash, want, done, price, dead, cost, spy) -> tuple:
    """Finish at the open what the evening left: every name not in `done`. qty, price, cost: by name. dead: names that do not
    trade today, which can only shrink, at their last price; money meant for them goes to the S&P 500 fund. Returns the new
    shares, cash and dollars traded. The live bots (evening_stocks.py) call this and at_close too."""
    held = [j for j, q in qty.items() if q]
    value = cash + sum(qty[j] * price[j] for j in held)
    left = {j: x for j, x in want.items() if j not in done}
    done = set(done)
    kept_ = {j: min(left.pop(j), qty.get(j, 0) * price[j] / value) for j in list(left) if j in dead}
    spare = sum(want[j] - x for j, x in kept_.items())
    if spare > 0:                                      # as in the regular test, it goes to the S&P 500 fund
        left[spy] = (left.get(spy, 0) if spy not in done else qty.get(spy, 0) * price[spy] / value) + spare
        done.discard(spy)
    both, share, out, moved = {*left, *kept_, *(j for j in held if j not in done)}, sum(left.values()), dict(qty), 0.0
    if both:
        fixed = cash + sum(qty[j] * price[j] for j in held if j not in done)          # what the unfinished names may use
        fee = 0.0
        for _ in range(20):                            # all of them together take what the finished ones left
            kept = {j: x * (value - fee) for j, x in kept_.items()}
            size = max(fixed - fee - sum(kept.values()), 0) / share if share > 0 else 0.0
            goal = kept | {j: x * size for j, x in left.items()}
            fee = sum(cost[j] * abs(goal.get(j, 0) - qty.get(j, 0) * price[j]) for j in both)
        cash = fixed - fee - sum(goal.values())
        for j in both:
            moved += abs(goal.get(j, 0) - qty.get(j, 0) * price[j])
            out[j] = goal.get(j, 0) / price[j]
    return {j: q for j, q in out.items() if q}, cash, moved


def at_close(qty, cash, want, close, got) -> tuple:
    """The evening's trades, sized on the account at the closing prices. got: {name: (price, cost)} for the names that can
    trade now. Returns the new shares, cash, the names that are finished and the dollars traded."""
    value, out, done, moved = cash + sum(q * close[j] for j, q in qty.items()), dict(qty), set(), 0.0
    now = {*want, *qty}
    need = {j: want.get(j, 0) * value / close[j] - qty.get(j, 0) for j in now if j in got}
    for j, x in need.items():
        if x <= 0:
            p, c = got[j]
            cash, out[j], moved = cash - x * p * (1 - c), max(out.get(j, 0) + x, 0.0) if want.get(j, 0) > 0 else 0.0, moved - x * p
            done.add(j)
    buys = {j: x for j, x in need.items() if x > 0}
    bill = sum(x * got[j][0] * (1 + got[j][1]) for j, x in buys.items())
    k = min(1.0, max(cash, 0.0) / bill) if bill > 0 else 0.0
    for j, x in buys.items():
        p, c = got[j]
        cash, out[j], moved = cash - k * x * p * (1 + c), out.get(j, 0) + k * x, moved + k * x * p
        if k == 1 or len(need) == len(now):            # complete, or short only by fees and price moves, not by a late sale
            done.add(j)
    return {j: q for j, q in out.items() if q}, cash, done, moved


def split_rebalance(O, C, live, when, idx, w, cost, first, night) -> tuple:
    """portfolio.rebalance, but each name trades on the evening of the decision if it can. The evening's orders are sized on the
    account at the closing prices. Sales go first, and purchases share the cash there is: none waits on money the next morning
    brings. Names that could not trade, or not fully, are finished at the open. night(t, j): (price, cost) or None.
    Returns equity, dollars traded and dollars traded in the evening, both as shares of the account."""
    n, m = C.shape
    eq, qty, cash, moved, late = np.ones(n), {}, 1.0, 0.0, 0.0
    plans, rest = {int(t): (i[i >= 0], x[i >= 0]) for t, i, x in zip(when, idx, w)}, None
    for t in range(first - 1, n):
        if rest is not None:
            names = {*rest[0], *qty, 0}
            price = {j: O[t, j] for j in names}
            value = cash + sum(q * price[j] for j, q in qty.items())
            qty, cash, x = at_open(qty, cash, *rest, price, {j for j in names if not live[t, j]}, cost, 0)
            moved, rest = moved + x / value, None
        eq[t] = cash + sum(q * C[t, j] for j, q in qty.items()) if t >= first else 1.0
        if t not in plans or t + 1 >= n:
            continue
        want = {}
        for j, x in zip(*plans[t]):
            want[int(j)] = want.get(int(j), 0) + float(x)
        names = {*want, *qty}
        got = {j: x for j in names if live[t, j] and (x := night(t, j))}
        qty, cash, done, x = at_close(qty, cash, want, {j: C[t, j] for j in names}, got)
        moved, late, rest = moved + x / eq[t], late + x / eq[t], (want, done)
    return eq, moved, late


async def portfolios(folder, raw, filings, variants):
    d, first = run.load(raw, filings)
    dates, cache, want = np.asarray(d["dates"]), {}, {}
    plans = {v.id: run.held(v, d, first, cache=cache) for v in variants}
    for when, idx, _ in plans.values():
        was = set()
        for t, row in zip(when, idx):
            now = {int(j) for j in row[row >= 0]} | {r1.SPY, r1.BIL}
            if t + 1 < len(dates):
                want.setdefault(int(dates[t]), set()).update(symbol(d["ids"][j]) for j in now | was)
            was = now
    log.info("EVENING stocks: %d orders on %d evenings to look up", sum(map(len, want.values())), len(want))
    night = await tonight(folder / "tonight_stocks.json", want)
    log.info("EVENING stocks: %d of %d orders could fill, mean half spread %.1f", len(night), sum(map(len, want.values())), 1e4 * np.mean([x[1] for x in night.values()]))
    pay, day, spy = run.costs(d), ordinals(dates), np.asarray(d["pc"][:, r1.SPY], float)
    a = int(np.searchsorted(dates, 20200101)) - 1

    def at(t, j):
        x = night.get((int(dates[t]), symbol(d["ids"][j])))
        return x and (x[0] * d["pc"][t, j], max(x[1], pay[j]) + 0.0002 * (j > r1.BIL))  # the same extra for impact as the daily bots
    for v in variants:
        eq, moved, late = split_rebalance(d["po"], d["pc"], d["live"], *plans[v.id], pay, first, at)
        log.info("EVENING share %s", json.dumps({"id": v.id, "traded_in_evening": round(late / moved, 3)}))
        line("stock", v.id, v.name, day, a, eq, spy, run.curve(v, d, first, cache=cache)[0])
