"""The running daily-candle bots, trading after the close as well as in regular hours.

Swing bots decide on the day's finished candle and now trade at the next open. Here they trade at 16:25 New York the same evening
when the stock really traded ($20,000 in five minutes), and at the next open when it did not. Stops and targets stay in regular
hours. Day bots must be flat by the evening: here they sell at 16:25 instead of the close, where they could. Same rules, same stops.
Costs for an evening order are the quoted gap measured at 16:25, averaged over stocks that are about as easy to trade."""
import asyncio
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from .. import config, data, falls
from ..engine import BORROW_RATE, MARGIN_RATE, leverage, liquidation_price, run_day, simulate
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
    whether an order filled at it. late: cost per side in the evening. Returns equity and the number of trades."""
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
                cash = max(cash + side * qty * (ev[t] - entry) - qty * ev[t] * late, 0.0)
                side, leave, nights = 0, False, nights + 1
            if side == 0 and cash > 0.02 and want != 0:
                side, entry, held, fresh, trades, nights = want, ev[t], 0, True, trades + 1, nights + 1
                lev = lev_l if side > 0 else lev_s
                qty = lev * cash / (entry * (1 + lev * late))
                cash -= qty * entry * late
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


def after(strategy, book, bars, terms, first, ev, ok, late):
    """(equity, trades, evening orders) with the evening. ev and ok as in run_swing, one value a session."""
    lev_l, lev_s = leverage(strategy, book, terms)
    atr = np.where(np.arange(len(bars)) >= first - 1, bars.atr(), np.nan)
    with np.errstate(all="ignore"):
        sig = bars.get(("signals", strategy.id), lambda: strategy.rule(bars))
    if strategy.style != "day":
        return run_swing(bars.o, bars.h, bars.l, bars.c, ev, ok, atr, *sig, strategy.stop_atr, strategy.target_atr, strategy.max_hold, lev_l, lev_s, terms.cost, late, terms.slip, terms.maint_long, terms.maint_short, MARGIN_RATE, BORROW_RATE)
    sold = np.append(ok[1:], False)                     # this session's close is followed by the next row's evening
    c = np.where(sold, np.append(ev[1:], np.nan), bars.c)
    wl, ws, tl, ts = sig
    eq, pos, done, _ = run_day(bars.o, bars.h, bars.l, c, atr, wl, ws, np.nan_to_num(tl, nan=np.inf), np.nan_to_num(ts, nan=1e-12), strategy.stop_atr, strategy.target_atr, lev_l, lev_s, (terms.cost + late) / 2, terms.slip, terms.maint_long, terms.maint_short)
    return eq, int((done[:, 0, 0] > 0).sum()), int(((pos != 0) & sold).sum())


def _stock(job) -> list:
    ticker, group, b, bots, got, spread, spy = job
    first, _ = periods(b["date"], config.YEARS)
    bars, terms = Bars(*(b[k] for k in "ohlcv")), terms_at(group, b, first)
    late = max(terms.cost, spread[f"{terms.cost:.4f}"[:6]] if f"{terms.cost:.4f}"[:6] in spread else max(spread.values())) + IMPACT
    ev, ok = b["o"].copy(), np.zeros(len(b["o"]), bool)
    for t in range(1, len(ok)):
        ev[t], ok[t] = evening.moved(b["c"][t - 1], b["o"][t], got.get(int(b["date"][t - 1])))
    day, out = np.array([falls._ordinal(d) for d in b["date"][first - 1:]]), []
    for rule, book in bots:
        eq, trades, nights = after(BY_ID[rule], book, bars, terms, first, ev, ok, late)
        before = simulate(BY_ID[rule], book, bars, terms, first)[0]
        r, r0 = (falls.judge(day, x[first - 1:] / x[first - 1], spy) for x in (eq, before))
        out.append([ticker, rule, book, r["pnl"], r0["pnl"], r["spy_pnl"], round(r["worst"], 3), "early" if r["early"] else "hold" if r["hold"] else "ok", trades, nights, round(float(ok[first:].mean()), 2), falls.by_year(day, eq[first - 1:])])
    return out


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
        tier[t] = f"{terms_at(groups[t], b, first).cost:.4f}"[:6]
        for d in b["date"][first - 1:-1]:
            want.setdefault(int(d), set()).add(t)
    log.info("EVEDAILY %d stocks, %d bots, %d evenings", len(tickers), len(bots), len(want))
    got = await evening.prices(folder / "prices.json", want)
    log.info("EVEDAILY prices ready: %.3f of stock-evenings could fill", np.mean([x is not None and x[1] >= evening.ENOUGH for x in got.values()]))
    spread = {}
    for c in sorted(set(tier.values())):
        orders = [(d, s) for (d, s), x in sorted(got.items()) if tier.get(s) == c and x is not None and x[1] >= evening.ENOUGH]
        if len(orders) > 200:
            q = await evening.half_spreads(folder / f"spread_{c}.json", orders)
            spread[c] = q["mean"] / 1e4
            log.info("EVEDAILY evening half gap where regular cost is %s: %s", c, json.dumps(q))
    by = {}
    for (d, s), x in got.items():
        by.setdefault(s, {})[d] = x
    line = np.array([falls._ordinal(d) for d in raw["SPY"]["date"]]), np.asarray(raw["SPY"]["c"], float)
    jobs = [(t, groups[t], raw[t], list(g[["rule", "book"]].itertuples(index=False, name=None)), by.get(t, {}), spread, line) for t, g in bots.groupby("ticker") if t in raw]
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
