"""The catalyst bots with early (8:00 to 9:25) and evening (16:15 to 19:30 New York) entries added to their regular hours.

The draft rules for those hours, written before this test: news since the last regular close, twice the usual volume for that
time of day, above VWAP and the 20-day average, a break of the session's first 15 minutes or a pullback that holds VWAP, at
least $1M traded in the session, a quoted gap of 0.5% or less, never up 8% or more, a limit order 0.3% above the trigger that
lives five minutes. Evening trades end at 19:45 unless a holding bot is up by its risk. The limits on positions, trades and
daily loss cover all hours together.

Four arms: half or full risk in those hours, and two kinds of prices. "free" sees the whole market 16 minutes late from 17:00 on,
so entries and stops come late, and the 19:45 decision goes by the newest price it has. "paid" always sees it at once. Before 17:00 both assume real-time prices of the
whole market, which the free feed only approximates with one exchange.

When the market closes at 13:00, evening trading ends at 17:00, so every evening time moves three hours earlier.
A limit order that fills after a candle's first price counts that candle for its stop, never for its target.
The random control buys the same stocks at a random later time of the same session, under the same limits on the quoted gap
(measured at that time), the day's rise and the order price, but without the signals (VWAP, average, break, volume).
Regular-hours trades use the saved days of the corrected seven-year test. Not modelled: a stop's move to breakeven is
immediate also when prices are late, an exit is charged the quoted gap measured at the entry, and dividends on the few positions
kept overnight are left out."""
import asyncio
import gzip
import json
import logging
import pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import aclosing
from dataclasses import replace
from datetime import date, datetime, timedelta
from multiprocessing import get_context

import numpy as np

from .. import catalyst as cat, data, falls, fast, market
from ..catalyst_desk import FUNDS, bars_by_slot, fetch_bars, read_rows, _load
from ..config import NY
from . import costs

log = logging.getLogger("lab")
OPENS, PRE, POST = 480, 18, 48                 # slots of 5 minutes: 18 from 8:00 to 9:30, 48 from the close on
LAST_PRE, LAST_POST, OUT = 16, 41, 45          # last entry slot of each session, and the 19:45 exit, counted from its start
LATE, LATE_FROM = 4, 12                        # the free plan's delay in slots, and where it begins after the close (17:00)
SEEDS = 3
ENOUGH, GAP, LIMIT, IMPACT = 1e6, 0.0025, 0.003, 0.0002
ARMS = [(size, feed) for size in (0.5, 1.0) for feed in ("free", "paid")]
NAMES = "AAPL AMD NVDA TSLA PFE BAC XOM F CSCO KO DIS INTC MRNA UBER SNAP NFLX CCL OXY MU GM".split()


def number(d):
    return d.year * 10000 + d.month * 100 + d.day


def regular(d):
    return 42 if d in market.HALF_DAYS else 78


def part(b, a, z):
    """One session of a day's slots. The closing auction prints in the first evening slot, so that slot's volume is ignored."""
    out = {k: b[k][a:z].copy() for k in "ohlcvw"}
    if a:
        out["v"][0] = min(out["v"][0], 1.0)
    return out


def random_times(setups, bars, prev, g):
    """The same stocks in the same sessions, with the same stop distances, at a random later time. What a bot could not buy
    because of the day's rise is left out, as in session_setups."""
    for x, w, gaps in setups:
        b = bars[x.symbol]
        # the waits with which the original could be bought: both tests draw on the same opportunities
        can = {k for k, g in gaps.items() if x.bar + k < len(b["c"]) and fill(x, b, x.bar + k, g) > x.floor}
        last = LAST_PRE - 1 if w == "early" else len(b["c"]) - POST + LAST_POST - 1 - LATE   # late prices can still buy it
        turn = len(b["c"]) - POST + LATE_FROM - 2        # the last signal that is bought before 17:00 with prompt prices
        if w == "evening" and x.bar <= turn:
            last = turn                              # the two parts of the evening are compared separately
        i = int(g.integers(x.bar, max(x.bar, last) + 1))
        c, cap = float(b["c"][i]), prev[w == "evening"][x.symbol] * (1 + cat.CHASE)
        if cat.MIN_PRICE <= c < cap:
            yield replace(x, bar=i, close=c, floor=0.0, ceiling=min(c * (1 + LIMIT), cap), stops={k: c * v / x.close for k, v in x.stops.items()}), w, can


def fill(x, b, i, gap) -> float:
    """What a limit order sent at the start of candle i pays before costs, or 0. The limit covers half the quoted gap too."""
    most = x.ceiling * .99999 / (1 + gap)
    return 0 if not gap <= GAP or b["v"][i] <= 0 else b["o"][i] if b["o"][i] <= most else most if b["l"][i] < most * .999 else 0


# ---------------------------------------------------------------- data

async def curves(pace, client, path, years) -> dict:
    """{year: (early, evening)}: the usual share of a day's volume traded since each session began, from the year before."""
    if not path.exists():
        out = {}
        spy = await fetch_bars(pace, client, ["SPY"], "1Day", datetime(min(years) - 1, 1, 1, tzinfo=NY), datetime.now(NY) - timedelta(minutes=16))
        days = [date.fromisoformat(x["t"][:10]) for x in spy["SPY"]]
        for y in years:
            got = [[], []]
            for m in range(1, 13):
                d = next(x for x in days if x >= date(y - 1, m, 11))
                if regular(d) != 78:
                    continue
                a = datetime(d.year, d.month, d.day, 8, tzinfo=NY)
                for r in (await fetch_bars(pace, client, NAMES, "5Min", a, a + timedelta(hours=12, seconds=-1))).values():
                    b = bars_by_slot(r, PRE + 78 + POST, opens=OPENS)
                    for k, (i, j) in enumerate(((0, PRE), (PRE + 78, PRE + 78 + POST))):
                        got[k].append(np.cumsum(part(b, i, j)["v"]) / b["v"].sum())
            out[str(y)] = [np.maximum(np.median(g, 0), 1e-6).round(7).tolist() for g in got]
            log.info("CATX usual volume %d: early %.4f, evening %.4f of the day", y, out[str(y)][0][-1], out[str(y)][1][-1])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out))
        tmp.replace(path)
    return {int(k): [np.array(x) for x in v] for k, v in json.loads(path.read_text()).items()}


def session_setups(s, b, stat, news, weak, start, last, curve) -> list:
    """find_setups on one extended session, plus the draft rules that differ. Bars are counted from the session's start."""
    b = b | stat | {"curve": curve}
    dollars, out = np.cumsum(b["w"] * b["v"]), []
    for x in cat.find_setups(s, b, news, weak, start, last_entry=last):
        cap = stat["prev"] * (1 + cat.CHASE)
        if x.close < cap and dollars[x.bar] >= ENOUGH:
            out.append(replace(x, ceiling=min(x.close * (1 + LIMIT), cap)))
    return out


async def month(desk, client, names, y, m, path, usual, seeds=SEEDS):
    """Like CatalystDesk._month, for the early and evening sessions, on whole-market prices."""
    from .. import filings
    from ..catalyst_desk import NEWS_FROM
    pace, rows = desk.slow, []
    before = (y, m - 1) if m > 1 else (y - 1, 12)
    for a, b in ((before[0], before[1] - 1) if before[1] > 1 else (before[0] - 1, 12), before, (y, m)):
        if (a, b) >= NEWS_FROM:
            rows += read_rows(await desk._news_file(client, a, b), names)
        else:
            span = datetime(a, b, 1, tzinfo=NY), datetime(a + b // 12, b % 12 + 1, 1, tzinfo=NY)
            rows += filings.rows(desk.filings, *span) + read_rows(desk.archive(*(x.timestamp() for x in span)), names)
    news = defaultdict(list)
    for ts, s, reading, _ in sorted(rows, key=lambda r: r[0]):
        if s in names and not FUNDS.search(names[s]):  # a cached filing can name a stock that has left the list since
            news[s].append((ts, reading))
    first, now = datetime(y, m, 1, tzinfo=NY), datetime.now(NY)
    last = min(datetime(y + m // 12, m % 12 + 1, 1, tzinfo=NY), now - timedelta(minutes=16))
    day_of = lambda x: datetime.fromisoformat(x["t"].replace("Z", "+00:00")).astimezone(NY).date()
    spy = await fetch_bars(pace, client, ["SPY", "QQQ"], "1Day", first - timedelta(days=45), last)
    sessions = [day_of(r) for r in spy["SPY"]]
    closes = {t: {day_of(x): x["c"] for x in spy[t]} for t in ("SPY", "QQQ")}
    symbols = sorted(s for s, x in news.items() if any(set(r) & set(cat.KINDS) for ts, r in x if ts >= first.timestamp() - 5 * 86400))
    daily = {a: {s: {day_of(x): x for x in r} for s, r in (await fetch_bars(pace, client, symbols, "1Day", first - timedelta(days=45), last, a)).items()} for a in ("raw", "split")}

    def stat(s, d, past, upto):
        """What was known at the last regular close, on day d's price scale."""
        raw, adj = daily["raw"].get(s, {}), daily["split"].get(s, {})
        past = [p for p in past if p in raw and p in adj]
        if d not in raw or d not in adj or len(past) < 20:
            return None
        k = raw[d]["c"] / adj[d]["c"]
        reports = [ts for ts, r in news[s] if "report" in r and ts < upto]
        out = {"prev": adj[past[-1]]["c"] * k, "sma20": float(np.mean([adj[p]["c"] for p in past])) * k, "adv": float(np.mean([adj[p]["v"] for p in past])) / k, "last_report": (upto - reports[-1]) / 86400 if reports else 999}
        return (out, k) if out["prev"] >= cat.MIN_PRICE and out["adv"] >= cat.MIN_VOLUME else None

    async def one(d):
        i, n = sessions.index(d), regular(d)
        start = datetime(d.year, d.month, d.day, 8, tzinfo=NY)
        close = start + timedelta(minutes=5 * (PRE + n))
        since = datetime.combine(sessions[i - 1], datetime.min.time(), NY) + timedelta(hours=8, minutes=5 * (PRE + regular(sessions[i - 1])))
        parts = [(0, PRE, LAST_PRE, start, since, sessions[i - 20:i]), (PRE + n, PRE + n + POST, LAST_POST, close, close, sessions[i - 19:i + 1])]
        picks = [{}, {}]
        for k, (a, z, _, opens, known, past) in enumerate(parts):
            for s in symbols:
                x = [e for e in news[s] if known.timestamp() <= e[0] < opens.timestamp() + 300 * (z - a)]
                if any(set(r) & set(cat.KINDS) for _, r in x) and (got := stat(s, d, past, known.timestamp())):
                    picks[k][s] = (*got, x)
        size, want = PRE + n + POST, sorted({*picks[0], *picks[1]})
        rows = await fetch_bars(pace, client, ["SPY", "QQQ", *want], "5Min", start, start + timedelta(minutes=5 * size, seconds=-1))
        whole = {s: b for s, r in rows.items() if (b := bars_by_slot(r, size, opens=OPENS))}
        found, late = [], []
        for k, (a, z, until, opens, _, past) in enumerate(parts):
            weak = cat.market_weak(*(part(whole[t], a, z) | {"prev": closes[t][past[-1]]} for t in ("SPY", "QQQ")))
            for s, (st, _, x) in picks[k].items():
                if s in whole:
                    for q in session_setups(s, part(whole[s], a, z), st, x, weak, opens.timestamp(), until, usual[y][k]):
                        found.append((replace(q, bar=q.bar + a), ("early", "evening")[k]))
        # the quoted gap in the two minutes before each order
        async def gap(key, slot):
            z = start + timedelta(minutes=5 * slot)
            body = await pace.get(client, f"{data._ALPACA}/{key[0]}/quotes", {"start": (z - timedelta(minutes=2)).isoformat(), "end": z.isoformat(), "limit": 5000, "feed": "sip"})
            return costs.half_spread(body.get("quotes") or [], z.timestamp() - 120, z.timestamp()) / 1e4
        async def priced(items):
            asks = {k: await gap(k, k[1]) for k in sorted({(x.symbol, x.bar + wait) for x, _ in items for wait in (1, 1 + LATE)})}
            return [(x, w, {wait: asks[x.symbol, x.bar + wait] for wait in (1, 1 + LATE)}) for x, w in items]
        out = await priced(found)
        out = [x for x in out if any(g <= GAP for g in x[2].values())]  # also drops stocks with no quote
        prev = [{s: p[0]["prev"] for s, p in x.items()} for x in picks]
        chance = []
        for seed in range(seeds):
            items = list(random_times(out, whole, prev, np.random.default_rng([number(d), seed])))
            own = await priced([(x, w) for x, w, _ in items])
            chance.append(sorted([(x, w, {k: g if k in can else np.nan for k, g in gaps.items()}) for (x, w, gaps), (_, _, can) in zip(own, items)], key=lambda x: x[0].bar))
        stay, follow = sorted({x.symbol for x, _, _ in out if x.can_hold}), {}
        if stay:
            later = await fetch_bars(pace, client, stay, "5Min", start + timedelta(hours=15), min(start + timedelta(days=7), now - timedelta(minutes=16)), "split")
            for s, r in later.items():
                by = defaultdict(list)
                for q in r:
                    by[day_of(q)].append(q)
                scale = (picks[0].get(s) or picks[1].get(s))[1]
                for e in [e for e in sorted(by) if e > d][:4]:
                    if b := bars_by_slot(by[e], PRE + regular(e) + POST, scale, OPENS):
                        follow[number(e), s] = b
        return {"day": number(d), "bars": {s: whole[s] for s in {x.symbol for x, _, _ in out}}, "setups": sorted(out, key=lambda x: (x[0].bar, -x[0].rel_volume)), "random": chance, "follow_out": follow, "follow": {}, "candidates": len(want)}

    gate = asyncio.Semaphore(4)

    async def guarded(d):
        async with gate:
            return await one(d)
    days = await asyncio.gather(*(guarded(d) for d in sessions if first.date() <= d and (d.year, d.month) == (y, m) and datetime(d.year, d.month, d.day, 20, 20, tzinfo=NY) < now))
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wb", 3) as f:
        pickle.dump(days, f)
    tmp.replace(path)
    log.info("CATX month %d-%02d: %d days, %d setups", y, m, len(days), sum(len(d["setups"]) for d in days))


# ---------------------------------------------------------------- test

class Trader(cat.Account):
    """The same account with its own trading cost and risk for orders outside regular hours."""
    cost, risk = cat.COST, 1.0

    def enter(self, x, price, now):
        keep = cat.COST, cat.RISK, cat.RISK_APLUS
        cat.COST, cat.RISK, cat.RISK_APLUS = self.cost, cat.RISK * self.risk, cat.RISK_APLUS * self.risk
        try:
            return super().enter(x, price, now)
        finally:
            cat.COST, cat.RISK, cat.RISK_APLUS = keep

    def _sell(self, *a):
        keep, cat.COST = cat.COST, self.cost
        try:
            return super()._sell(*a)
        finally:
            cat.COST = keep


def run(plan, days, extra, size=1.0, feed="paid", off=()) -> dict:
    """days: the regular test's days. extra: {day: this module's day}, or {} for regular hours only, which must match cat.run.
    off: days on which the bot is paused: it buys nothing and sells what it holds at the first regular price."""
    a, curve, own = Trader(plan), [], {}            # own: {stock: (day bought, half gap or None for a regular-hours trade)}
    for d in days:
        today, n, e = d["day"], d["n"], extra.get(d["day"])
        a.stopped = "paused" if today in off else ""
        a.new_day(2 if today < 20240528 else 1)
        todo, k, more, j = d["setups"], 0, e["setups"] if e else [], 0
        close = PRE + n

        def candles(t):
            """The stock's candles and the slot they start at."""
            bought, gap = own[t]
            if gap is None:
                return (d["bars"][t] if bought == today else d["follow"].get((bought, t))), PRE
            return (e["bars"].get(t) if bought == today else e["follow"].get((bought, t))) if e else None, 0

        for i in range(close + POST if e else close):
            inside = PRE <= i < close
            slow = feed == "free" and i >= close + LATE_FROM
            wait = 1 + LATE if slow else 1

            def charge(t):
                a.cost = cat.COST if inside or own[t][1] is None else own[t][1] + IMPACT

            def sell(t, price, why):
                charge(t)
                a._sell(t, a.s["open"][t]["qty"], price, (today, i), why)
                a.cost = cat.COST

            middle = set()                           # bought during this candle, so its high may have come before
            held = [t for t in a.s["open"] if inside or own[t][1] is not None]
            for t in held:                           # what the first price of these five minutes decides
                b, at = candles(t)
                if b is None or b["v"][i - at] <= 0:
                    continue
                p, o = a.s["open"][t], b["o"][i - at]
                if p.get("sell", 1e9) <= i or p.get("sell_day", today) != today:
                    sell(t, o, p["sell_why"])
                elif inside and "sell" not in p:
                    a.touch(t, o, o, o, (today, i))
            if held:
                a.check_limits()

            if inside:
                r = i - PRE
                while k < len(todo) and todo[k].bar < r - 1:
                    k += 1
                while k < len(todo) and todo[k].bar == r - 1:
                    x = todo[k]; k += 1
                    b = d["bars"][x.symbol]
                    if b["v"][r] > 0 and a.wants(x) and a.enter(x, b["o"][r], (today, i)):
                        own[x.symbol] = today, None
            else:
                last = LAST_PRE if i < PRE else close + LAST_POST
                while j < len(more) and more[j][0].bar < i - wait:
                    j += 1
                while j < len(more) and more[j][0].bar == i - wait:
                    x, window, gaps = more[j]; j += 1
                    gap, b = gaps[wait], e["bars"][x.symbol]
                    if not gap <= GAP or i > last or b["v"][i] <= 0 or not a.wants(x):
                        continue
                    price = fill(x, b, i, gap)
                    a.cost, a.risk = gap + IMPACT, size
                    if price and a.enter(x, price, (today, i)):
                        own[x.symbol] = today, gap
                        if price != b["o"][i]:
                            middle.add(x.symbol)
                        when = "early" if window == "early" else "to 17:00" if i < close + LATE_FROM else "after 17:00"
                        a.s["open"][x.symbol]["why"] = when + "|" + a.s["open"][x.symbol]["why"]
                    a.cost, a.risk = cat.COST, 1.0

            for t in list(a.s["open"]):
                if not inside and own[t][1] is None:
                    continue                         # a regular-hours stop rests at the broker and waits for the open
                b, at = candles(t)
                if b is None or i - at < b.get("first", 0):
                    continue
                q, p = i - at, a.s["open"][t]
                if b["v"][q] > 0 and "sell" in p and not inside and not p["half"] and t not in middle and b["h"][q] >= p["target"]:
                    charge(t)                        # the sale is not out yet, so the resting target can still fill
                    a.touch(t, b["o"][q], b["h"][q], max(b["l"][q], p["stop"] * 1.000001), (today, i))
                    a.cost = cat.COST
                elif b["v"][q] > 0 and "sell" not in p:
                    if inside:
                        a.touch(t, b["o"][q], b["h"][q], b["l"][q], (today, i))
                        p = a.s["open"].get(t)
                        if p and p["stop"] <= p["entry"] and p["high"] >= p["entry"] + p["risk"] and b["c"][q] <= p["entry"]:
                            p["stop"] = p["entry"]
                            a._stop_out(t, p["entry"], (today, i))
                    elif b["l"][q] <= p["stop"]:     # no stop orders in these hours: the bot has to see it and sell
                        why = "stop" if p["stop"] < p["entry"] else "trailing stop"
                        if slow:
                            if not p["half"] and t not in middle and b["h"][q] >= p["target"]:
                                charge(t)            # the target rests in the market, and the stop is not seen yet
                                a.touch(t, b["o"][q], b["h"][q], max(b["l"][q], p["stop"] * 1.000001), (today, i))
                                a.cost = cat.COST
                            p.update(sell=i + LATE, sell_day=today, sell_why=why)
                        else:
                            sell(t, min(b["o"][q], p["stop"]) * (1 - cat.STOP_SLIP), why)
                    elif t not in middle:            # the target is a resting limit order, which these hours allow
                        charge(t)
                        a.touch(t, b["o"][q], b["h"][q], max(b["l"][q], p["stop"] * 1.000001), (today, i))
                        a.cost = cat.COST
                        p = a.s["open"].get(t)
                        if p and p["stop"] <= p["entry"] and p["high"] >= p["entry"] + p["risk"] and b["c"][q] <= p["entry"]:
                            p["stop"] = p["entry"]   # up by its risk and back within one candle, as in regular hours
                            if slow:
                                p.update(sell=i + LATE, sell_day=today, sell_why="breakeven stop")
                            else:
                                sell(t, p["entry"] * (1 - cat.STOP_SLIP), "breakeven stop")
                        elif p and p["high"] >= p["entry"] + p["risk"]:
                            p["stop"] = max(p["stop"], p["entry"])
                back = LATE if slow else 0           # late prices also mean a late mark and a late trailing stop
                if t in a.s["open"] and (q - back >= 0 and (not back or i - back >= close + LATE_FROM and p["opened"] <= (today, i - back))):
                    a.manage(t, b["l"][max(q - back - 2, 0):q - back + 1], b["c"][q - back])
            if a.s["open"]:
                a.check_limits()

            if i == close - 1:
                for t in list(a.s["open"]):
                    b, at = candles(t)
                    z = close - at
                    if "sell" not in a.s["open"][t] and b is not None and b["v"][z - 6:z].sum() > 0:
                        a.close_day(t, b["c"][z - 1], (today, i + 1), b["c"][z - 2])
                    elif a.s["open"][t]["nights"] > cat.MAX_NIGHTS + 1:
                        a._sell(t, a.s["open"][t]["qty"], a.s["open"][t]["mark"], (today, i + 1), "no price")
                a.check_limits()
            if i == close + OUT - 1:                 # 19:45: only a winner of a holding bot stays
                for t in list(a.s["open"]):
                    p = a.s["open"][t]
                    if own[t] != (today, own[t][1]) or own[t][1] is None or p["opened"][1] < close:
                        continue
                    if p.get("sell", 1e9) <= i + 1:
                        continue                     # a stop seen later than this does not count in the decision
                    seen = candles(t)[0]["c"][i - LATE if feed == "free" else i]
                    if not (plan.hold and p["can_hold"] and seen >= p["entry"] + p["risk"]):
                        p.update(sell=i + 1, sell_day=today, sell_why="19:45")
        curve.append(a.equity())
    return {"curve": np.array(curve), "log": a.log, "halted": a.s["halted"], "open": a.s["open"]}


def _test(job):
    files, more, plans, arms, seed, spy = job
    days, extra = _load(files), {d["day"]: d for d in _load(more)}
    if seed is not None:
        extra = {d: e | {"setups": e["random"][seed]} for d, e in extra.items()}
    when, out = np.array([falls._ordinal(d["day"]) for d in days]), []
    for p in plans:
        for arm in arms:
            r = run(cat.BY_ID[p], days, extra if arm else {}, *(arm or ()))
            whole = np.append(cat.CASH, r["curve"])
            j = falls.judge(np.append(when[0] - 1, when), whole, spy)
            out.append({"plan": p, "arm": "regular" if not arm else f"{'half' if arm[0] < 1 else 'full'} {arm[1]}", "pnl": float(whole[-1] - cat.CASH), "trades": len(r["log"]), "worst": j["worst"], "rule": "early" if j["early"] else "hold" if j["hold"] else "ok", "halted": r["halted"],
                        "years": falls.by_year(np.append(when[0] - 1, when), whole), "by": [[x[8].split("|")[0] if "|" in x[8] else "regular", x[4][0], x[9], x[6]] for x in r["log"]]})
    return out


def report(files, more, workers=4) -> list:
    spy = data.load_daily()["SPY"]
    line, ids = (np.array([falls._ordinal(d) for d in spy["date"]]), np.asarray(spy["c"], float)), [p.id for p in cat.PLANS]
    few = [p.id for p in cat.PLANS if p.entry == "both" and p.catalyst == "any" and p.size == 1.0]
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        rows = [r for x in pool.map(_test, [(files, more, ids[i::workers * 2], [None, *ARMS], None, line) for i in range(workers * 2)]) for r in x]
        chance = [r for x in pool.map(_test, [(files, more, few, ARMS, seed, line) for seed in range(SEEDS)]) for r in x]
    base = {r["plan"]: r["pnl"] for r in rows if r["arm"] == "regular"}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        g, l = [r for r in rows if r["arm"] == arm], [r for r in chance if r["arm"] == arm]
        log.info("CATX arm %s", json.dumps({"arm": arm, "profitable": sum(r["pnl"] > 0 for r in g), "passes_rule": sum(r["pnl"] > 0 and r["rule"] == "ok" for r in g), "better_than_regular": sum(r["pnl"] > base[r["plan"]] for r in g), "median": round(float(np.median([r["pnl"] for r in g])), 1), "best": round(max(r["pnl"] for r in g), 1), "halted": sum(r["halted"] for r in g)}))
        for window in ("early", "to 17:00", "after 17:00", "regular"):
            def each(rs):
                x = [b for r in rs for b in r["by"] if b[0] == window]
                return x, (float(np.mean([b[2] for b in x])) if x else None)
            x, mean = each(g)
            same = each([r for r in g if r["plan"] in few])
            if x:
                by = defaultdict(list)
                for b in x:
                    by[b[1]].append(b[2])
                err = float(np.sqrt(sum((sum(v) - mean * len(v)) ** 2 for v in by.values())) / len(x))  # a day is one observation
                log.info("CATX window %s", json.dumps({"arm": arm, "window": window, "trades_per_bot": round(len(x) / len(g), 1), "days": len(by), "r": round(mean, 4), "error": round(err, 4), "pnl_per_bot": round(sum(b[3] for b in x) / len(g), 2), "any_news_r": same[1], "random_r": each(l)[1] if window != "regular" else None}))
    lines = [[r["plan"], r["arm"], round(r["pnl"], 1), r["trades"], round(r["worst"], 3), r["rule"], r["halted"], r["years"]] for r in rows]
    for i in range(0, len(lines), 25):               # few, long lines: the log drops the rest when they come too fast
        log.info("CATXBOTS %s", json.dumps(lines[i:i + 25], separators=(",", ":")))
    return rows


async def study(root):
    from . import old_news
    desk, client, names, months = await old_news.desk_for(root)
    folder = root / "catalyst_hours"
    folder.mkdir(exist_ok=True)
    async with aclosing(client):
        usual = await curves(desk.slow, client, folder / "usual.json", range(min(y for y, _ in months), months[0][0] + 1))
        gate = asyncio.Semaphore(3)

        async def one(y, m):
            path = folder / f"ext2_{y}{m:02d}.pkl.gz"
            if not path.exists():
                async with gate:
                    await month(desk, client, names, y, m, path, usual)
        await asyncio.gather(*(one(*x) for x in months))
    await asyncio.to_thread(report, [desk._days_file(*x) for x in months], [folder / f"ext2_{y}{m:02d}.pkl.gz" for y, m in months])
