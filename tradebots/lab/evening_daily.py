"""The running daily-candle bots, trading after the close as well as in regular hours.

Every choice uses only what a bot knew at the time. A millisecond before 16:30 New York it looks at the four full minutes from
16:25: if at least $20,000 traded in them and the quote is tight, it sends an order that lives five minutes and fills at the first
price from 16:30 on. No price in those minutes means no fill, and the order goes to the next open. Swing bots decide on the day's
finished candle and trade that way instead of at the next open. Stops and targets stay in regular hours.
Day bots must choose at the close, before they know whether the evening will have buyers. They skip the closing price only if the
stock could be traded on each of the last 20 evenings. If it then can't, they are stuck until the next open.
Quotes are measured on a sample, by how dear the stock is in regular hours and by the dollars just traded. The share of wide or
missing quotes in a group is the chance that one of its orders is refused; the others pay the mean half gap of the tight ones."""
import asyncio
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from .. import config, data, falls, fast
from ..engine import BORROW_RATE, MARGIN_RATE, leverage, liquidation_price, simulate
from ..config import NY
from ..repair import from_real_start, open_ratios, repair
from ..research import periods, terms_at
from ..strategies import BY_ID, Bars
from . import evening

log = logging.getLogger("lab")
IMPACT = 0.0002


@njit(cache=True)
def run_swing(o, h, l, c, ev, ok, atr, el, xl, es, xs, k_stop, k_target, max_hold, lev_l, lev_s, cost, late, slip, ml, ms, margin, borrow):
    """engine.run_swing with orders filled the evening before. ev[t] is the price after the close of session t-1, and ok[t] says
    whether an order filled at it. late[t]: its cost per side. Returns equity and the number of trades."""
    n = len(c)
    eq, trades, nights = np.ones(n), 0, 0
    cash, side, entry, qty, held = 1.0, 0, 0.0, 0.0, 0
    stop, target, blocked = 0.0, 0.0, 0
    for t in range(1, n):
        fresh = False
        if (blocked == 1 and not el[t - 1]) or (blocked == -1 and not es[t - 1]):
            blocked = 0
        want = 0
        if atr[t - 1] > 0:
            want = 1 if (lev_l > 0 and el[t - 1] and blocked != 1) else -1 if (lev_s > 0 and es[t - 1] and blocked != -1) else 0
        leave = side != 0 and ((xl[t - 1] if side > 0 else xs[t - 1]) or (max_hold > 0 and held >= max_hold))
        if ok[t]:
            if leave:
                cash = max(cash + side * qty * (ev[t] - entry) - qty * ev[t] * late[t], 0.0)
                side, leave, nights = 0, False, nights + 1
            if side == 0 and cash > 0.02 and want != 0:
                side, entry, held, fresh, trades, nights = want, ev[t], 0, True, trades + 1, nights + 1
                lev = lev_l if side > 0 else lev_s
                qty = lev * cash / (entry * (1 + lev * late[t]))
                cash -= qty * entry * late[t]
                stop = entry - side * k_stop * atr[t - 1]
                target = entry + side * k_target * atr[t - 1] if k_target > 0 else 0.0
        fill = 0.0
        if side != 0:
            before = entry if fresh else c[t - 1]
            notional = qty * before
            equity = cash + side * qty * (before - entry)
            cash -= (max(notional - equity, 0.0) * margin if side > 0 else notional * borrow) / 252
            liq = liquidation_price(entry, side, qty, cash, ml, ms)
            if side * (o[t] - liq) <= 0 or side * (o[t] - stop) <= 0 or (target > 0 and side * (o[t] - target) >= 0):
                fill, blocked = o[t], side
            elif leave:
                fill = o[t]
        for phase in range(2):
            if fill > 0:
                cash = max(cash + side * qty * (fill - entry) - qty * fill * cost, 0.0)
                side, fill = 0, 0.0
            if phase == 1:
                break
            if side == 0 and cash > 0.02 and atr[t - 1] > 0 and not fresh:
                want = 1 if (lev_l > 0 and el[t - 1] and blocked != 1) else -1 if (lev_s > 0 and es[t - 1] and blocked != -1) else 0
                if want != 0:
                    side, entry, held, trades = want, o[t], 0, trades + 1
                    lev = lev_l if side > 0 else lev_s
                    qty = lev * cash / (entry * (1 + lev * cost))
                    cash -= qty * entry * cost
                    stop = entry - side * k_stop * atr[t - 1]
                    target = entry + side * k_target * atr[t - 1] if k_target > 0 else 0.0
            if side != 0:
                held += 1
                liq = liquidation_price(entry, side, qty, cash, ml, ms)
                first = max(stop, liq) if side > 0 else min(stop, liq)
                worst, best = (l[t], h[t]) if side > 0 else (h[t], l[t])
                if side * (worst - first) <= 0:
                    fill, blocked = first * (1 - side * slip), side
                elif target > 0 and side * (best - target) >= 0:
                    fill, blocked = target, side
        eq[t] = max(cash + (side * qty * (c[t] - entry) if side != 0 else 0.0), 0.0)
    return eq, trades, nights


@njit(cache=True)
def _trade(side, entry, h, l, c, out, dist, reach, lev, cost, leaving, rate, slip, ml, ms):
    """engine._day_trade for a trade that, if still open at the close c, ends at out for a cost of leaving and after paying a
    night's interest at rate. Returns the day's result as it stood at the close, the final result, and whether it stayed open."""
    qty = lev / (entry * (1 + lev * cost))
    cash = 1 - qty * entry * cost
    liq = liquidation_price(entry, side, qty, cash, ml, ms)
    stop = entry - side * dist
    first = max(stop, liq) if side > 0 else min(stop, liq)
    worst, best = (l, h) if side > 0 else (h, l)
    end, stayed = c, False
    if side * (worst - first) <= 0:
        end = first * (1 - side * slip)
    elif reach > 0 and side * (best - entry) >= reach:
        end = entry + side * reach
    else:
        stayed = True
    known = cash + side * qty * (end - entry) - qty * end * cost - 1
    if not stayed:
        return known, known, False
    notional, equity = qty * c, cash + side * qty * (c - entry)
    interest = (max(notional - equity, 0.0) if side > 0 else notional) * rate / 252
    return known, cash + side * qty * (out - entry) - qty * out * leaving - interest - 1, True


@njit(cache=True)
def run_day_late(o, h, l, c, out, leaving, night, rate_l, rate_s, atr, want_l, want_s, trig_l, trig_s, k_stop, k_target, lev_l, lev_s, cost, slip, ml, ms):
    """engine.run_day where a trade open at the close of session t ends at out[t], at a cost of leaving[t].
    night[t]: 1 if that is the next morning, so a night's interest is due. When one candle touched both triggers, the side is
    chosen by the results at the close, as the regular test does."""
    n = len(c)
    eq, trades, late = np.ones(n), 0, 0
    cash = 1.0
    for t in range(1, n):
        a = atr[t - 1]
        if cash > 0.02 and a > 0:
            go_l = lev_l > 0 and want_l[t] and (trig_l[t] == 0 or h[t] >= trig_l[t])
            go_s = lev_s > 0 and want_s[t] and (trig_s[t] == 0 or l[t] <= trig_s[t])
            if go_l and go_s:
                now_l, now_s = o[t] >= trig_l[t], trig_s[t] == 0 or o[t] <= trig_s[t]
                if now_l and not now_s:
                    go_s = False
                elif now_s and not now_l:
                    go_l = False
            r, known, side, stayed = 0.0, 0.0, 0, False
            if go_l:
                known, r, stayed = _trade(1, o[t] if o[t] >= trig_l[t] else trig_l[t] * (1 + slip), h[t], l[t], c[t], out[t], k_stop * a, k_target * a, lev_l, cost, leaving[t], rate_l * night[t], slip, ml, ms)
                side = 1
            if go_s:
                k, x, q = _trade(-1, o[t] if trig_s[t] == 0 or o[t] <= trig_s[t] else trig_s[t] * (1 - slip), h[t], l[t], c[t], out[t], k_stop * a, k_target * a, lev_s, cost, leaving[t], rate_s * night[t], slip, ml, ms)
                if side == 0 or k < known:
                    r, side, stayed = x, -1, q
            if side != 0:
                cash *= 1 + max(r, -1.0)
                trades += 1
                late += stayed and out[t] != c[t]
        eq[t] = cash
    return eq, trades, late


def after(strategy, book, bars, terms, first, ev, ok, late, busy=None):
    """(equity, trades, evening orders) with the evening. ev, ok and late as in run_swing, one value a session.
    busy: evenings when the stock traded, whatever its quote; a day bot goes by these."""
    lev_l, lev_s = leverage(strategy, book, terms)
    atr = np.where(np.arange(len(bars)) >= first - 1, bars.atr(), np.nan)
    with np.errstate(all="ignore"):
        sig = bars.get(("signals", strategy.id), lambda: strategy.rule(bars))
    if strategy.style != "day":
        return run_swing(bars.o, bars.h, bars.l, bars.c, ev, ok, atr, *sig, strategy.stop_atr, strategy.target_atr, strategy.max_hold, lev_l, lev_s, terms.cost, late, terms.slip, terms.maint_long, terms.maint_short, MARGIN_RATE, BORROW_RATE)
    n = len(ok)
    seen = np.cumsum(ok if busy is None else busy)                                # evenings up to the one before session t, which is ok[t]
    usual = np.zeros(n, bool)
    usual[20:] = seen[20:] - seen[:-20] == 20
    usual[-1] = False                                   # no evening after the last session in the data
    sold, stuck = usual & np.append(ok[1:], False), usual & ~np.append(ok[1:], True)
    out = np.where(sold, np.append(ev[1:], 0), np.where(stuck, np.append(bars.o[1:], 0), bars.c))
    leaving = np.where(sold, np.append(late[1:], 0), terms.cost)
    wl, ws, tl, ts = sig
    return run_day_late(bars.o, bars.h, bars.l, bars.c, out, leaving, stuck.astype(float), MARGIN_RATE, BORROW_RATE, atr, wl, ws, np.nan_to_num(tl, nan=np.inf), np.nan_to_num(ts, nan=1e-12), strategy.stop_atr, strategy.target_atr, lev_l, lev_s, terms.cost, terms.slip, terms.maint_long, terms.maint_short)


BUCKETS = (2e4, 5e4, 2e5, 1e6)                          # dollars traded from 16:25 to 16:29


def bucket(x) -> int:
    return int(np.searchsorted(BUCKETS, x, "right")) - 1


async def evenings(path, want: dict) -> dict:
    """{(day, stock): (dollars traded 16:25 to 16:29, first price from 16:30 to 16:35 against the day's close, or None)}."""
    have, gate, closes = {}, asyncio.Semaphore(8), {}
    names = sorted({s for v in want.values() for s in v})
    back = {evening.symbol(n): n for n in names}
    async with data.new_client(60) as client:
        for i in range(0, len(names), 100):
            async for body in fast._pages(client, f"{data._ALPACA}/bars", {"symbols": ",".join(evening.symbol(n) for n in names[i:i + 100]), "timeframe": "1Day", "start": f"{min(want) // 10000}-01-01", "end": (datetime.now(NY) - timedelta(minutes=20)).isoformat(), "limit": 10000, "adjustment": "raw", "feed": "sip"}):
                for s, b in (body.get("bars") or {}).items():
                    closes |= {(int(x["t"][:10].replace("-", "")), back[s]): x["c"] for x in b}

        async def one(d, of):
            a = datetime.strptime(str(d), "%Y%m%d").replace(hour=16, minute=25, tzinfo=NY)
            z, of = a + timedelta(minutes=5), sorted(of)
            async with gate:
                for i in range(0, len(of), 200):
                    async for body in fast._pages(client, f"{data._ALPACA}/bars", {"symbols": ",".join(evening.symbol(n) for n in of[i:i + 200]), "timeframe": "1Min", "start": a.isoformat(), "end": (z + timedelta(minutes=4, seconds=59)).isoformat(), "limit": 10000, "adjustment": "raw", "feed": "sip"}):
                        for s, b in (body.get("bars") or {}).items():
                            x = have.setdefault(f"{d} {back[s]}", [0.0, None])
                            for q in b:
                                m = (datetime.fromisoformat(q["t"].replace("Z", "+00:00")) - a).total_seconds() // 60
                                if m < 4:
                                    x[0] += q["vw"] * q["v"]
                                elif m >= 5 and x[1] is None and (d, back[s]) in closes:
                                    x[1] = q["o"] / closes[d, back[s]]
            seen.append(d)
            if len(seen) % 200 == 0:
                log.info("EVEDAILY %d of %d evenings", len(seen), len(want))
        seen = []
        await asyncio.gather(*(one(d, s) for d, s in want.items()))
    path.write_text(json.dumps(have))
    return have


async def gaps(path, groups: dict, n=250) -> dict:
    """{group: [share of wide or missing quotes, mean half gap of the others]} for {group: [(day, stock)]}, at the decision."""
    if path.exists():
        return json.loads(path.read_text())
    out, gate = {}, asyncio.Semaphore(8)
    async with data.new_client(60) as client:
        async def one(d, s):
            z = datetime.strptime(str(d), "%Y%m%d").replace(hour=16, minute=30, tzinfo=NY)
            async with gate:
                body = await anext(fast._pages(client, f"{data._ALPACA}/{evening.symbol(s)}/quotes", {"start": (z - timedelta(minutes=1)).isoformat(), "end": (z - timedelta(milliseconds=1)).isoformat(), "limit": 1, "feed": "sip", "sort": "desc"}))
            q = (body.get("quotes") or [None])[0]
            good = q and q["bp"] > 0 and q["ap"] >= q["bp"] and q["bs"] and q["as"]
            return (q["ap"] - q["bp"]) / (q["ap"] + q["bp"]) if good else np.inf
        for k, orders in sorted(groups.items()):
            pick = [orders[i] for i in np.random.default_rng(5).permutation(len(orders))[:n]]
            x = np.array(await asyncio.gather(*(one(*p) for p in pick)))
            tight = x[x * 1e4 <= evening.WIDEST]
            out[k] = [1 - len(tight) / len(x), float(tight.mean()) if len(tight) else 1.0]
            log.info("EVEDAILY group %s: %d orders, %.0f%% refused, half gap %.1f", k, len(orders), 100 * out[k][0], 1e4 * out[k][1])
    path.write_text(json.dumps(out))
    return out


def _stock(job) -> list:
    ticker, group, b, bots, got, gap, spy = job
    first, _ = periods(b["date"], config.YEARS)
    bars, terms = Bars(*(b[k] for k in "ohlcv")), terms_at(group, b, first)
    ev, ok, late = b["o"].copy(), np.zeros(len(b["o"]), bool), np.full(len(b["o"]), terms.cost)
    busy = ok.copy()
    luck = np.random.default_rng(list(ticker.encode())).random(len(ok))
    for t in range(1, len(ok)):
        dollars, price = got.get(int(b["date"][t - 1]), (0, None))
        if dollars < evening.ENOUGH or price is None:
            continue
        busy[t] = True
        refused, half = gap[f"{terms.cost:.4f} {bucket(dollars)}"]
        if luck[t] >= refused:
            ev[t], ok[t], late[t] = price * b["c"][t - 1], True, max(terms.cost, half) + IMPACT
    day, rows = np.array([falls._ordinal(d) for d in b["date"][first - 1:]]), []
    for rule, book in bots:
        eq, trades, nights = after(BY_ID[rule], book, bars, terms, first, ev, ok, late, busy)
        before = simulate(BY_ID[rule], book, bars, terms, first)[0]
        r, r0 = (falls.judge(day, x[first - 1:] / x[first - 1], spy) for x in (eq, before))
        rows.append([ticker, rule, book, r["pnl"], r0["pnl"], r["spy_pnl"], round(r["worst"], 3), "early" if r["early"] else "hold" if r["hold"] else "ok", trades, int(nights), round(float(ok[first:].mean()), 2), falls.by_year(day, eq[first - 1:])])
    return rows


async def study(root):
    folder = root / "evening_daily"
    folder.mkdir(exist_ok=True)
    bots = pd.read_csv(Path(__file__).parent / "daily_pairs.csv", keep_default_na=False)
    tickers = sorted(bots.ticker.unique())
    raw = await data.fetch_daily(sorted({*tickers, "SPY"}), datetime.now(NY) - timedelta(days=int(365.25 * (config.YEARS + 1.2))))
    raw = {t: from_real_start(t, b) for t, b in raw.items()}
    async with data.new_client(60) as client:          # the same repairs of wrong opening prices as the live service
        raw, fixes = repair(raw, await open_ratios(client, raw, lambda job: log.info(job) if job.endswith("00 days to go") else None))
    tickers = [t for t in tickers if t in raw]
    want, tier = {}, {}
    groups = bots.drop_duplicates("ticker").set_index("ticker").group
    for t in tickers:
        b = raw[t]
        first, _ = periods(b["date"], config.YEARS)
        tier[t] = f"{terms_at(groups[t], b, first).cost:.4f}"
        for d in b["date"][max(first - 22, 0):-1]:      # 20 evenings before the first session, for the day bots' choice
            want.setdefault(int(d), set()).add(t)
    log.info("EVEDAILY %d stocks, %d bots, %d evenings", len(tickers), len(bots), len(want))
    path = folder / f"evenings_{max(want)}.json"                      # ratios to the day's close, so later splits and dividends don't matter
    got = json.loads(path.read_text()) if path.exists() else await evenings(path, want)
    by, kinds = {}, {}
    for k, (dollars, price) in sorted(got.items()):
        d, t = k.split()
        by.setdefault(t, {})[int(d)] = (dollars, price)
        if dollars >= evening.ENOUGH:
            kinds.setdefault(f"{tier[t]} {bucket(dollars)}", []).append((int(d), t))
    log.info("EVEDAILY %d of %d first prices are over 40%% from the close", sum(p is not None and abs(p - 1) > .4 for _, p in got.values()), len(got))
    gap = await gaps(folder / f"gaps_{max(want)}.json", kinds)
    line = np.array([falls._ordinal(d) for d in raw["SPY"]["date"]]), np.asarray(raw["SPY"]["c"], float)
    jobs = [(t, groups[t], raw[t], list(g[["rule", "book"]].itertuples(index=False, name=None)), by.get(t, {}), gap, line) for t, g in bots.groupby("ticker") if t in raw]
    with ProcessPoolExecutor(4, get_context("spawn")) as pool:
        rows = [r for x in pool.map(_stock, jobs, chunksize=4) for r in x]
    (folder / "results.json").write_text(json.dumps(rows))
    df = pd.DataFrame(rows, columns=["ticker", "rule", "book", "evening", "regular", "spy", "worst", "verdict", "trades", "nights", "fills", "years"])
    df["style"] = [BY_ID[r].style for r in df.rule]
    for k, g in [("all", df), *df.groupby(["style", "book"])]:
        log.info("EVEDAILY group %s", json.dumps({"group": k if isinstance(k, str) else "-".join(k), "bots": len(g), "profit_regular": int((g.regular > 0).sum()), "profit_evening": int((g.evening > 0).sum()), "passes": int(((g.evening > 0) & (g.verdict == "ok")).sum()), "better": int((g.evening > g.regular).sum()), "beats_spy_regular": int((g.regular > g.spy).sum()), "beats_spy_evening": int((g.evening > g.spy).sum()), "median_change": round(float((g.evening - g.regular).median()), 1)}))
    thin = df.drop_duplicates("ticker")[lambda x: x.fills < .5]
    log.info("EVEDAILY thin in the evening (%d of %d): %s", len(thin), df.ticker.nunique(), " ".join(thin.ticker))
    for i in range(0, len(rows), 25):
        log.info("EVEBOTS %s", json.dumps(rows[i:i + 25], separators=(",", ":")))
