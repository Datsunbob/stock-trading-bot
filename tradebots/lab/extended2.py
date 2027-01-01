"""The early and after-hours test of the 45-minute to 4-hour bots, run minute by minute.

It replaces the candle-by-candle version in extended.py, which ChatGPT rejected on 2027-01-01 for acting on prices sooner than a
live bot could. Here, for both the regular and the longer day:
  - A minute is known when it ends. Outside 8:00 to 17:00 New York (14:00 on half days) it is known 15 minutes later still.
  - A signal becomes an order when its candle's last minute is known, or at the next day's first minute if trading has ended.
  - Outside regular hours an order rests until $20,000 has traded since it was sent, and fills at the next minute's first price.
    This models when an order already resting at the exchange fills. The bot does not read that money, and learns of the fill
    when the feed shows it. A buy or short not filled within five minutes of its signal is dropped, even if it was sent later
    because the account was not flat yet. An exit stays until it fills.
  - When two candles end after trading has, both are read in order at the next day's first minute: an exit
    from either one is sent, and only the newer one's entry is.
  - In regular hours a stop or target fills at its level, or at the minute's first price if that is worse. Outside them, touching
    it only sends an exit order, once the minute is known.
  - Bots that do not hold overnight send their exit one minute before the regular close, or 15 minutes before 20:00.
  - Orders are for a dollar amount, as Alpaca's fractional orders are, so the shares follow from the fill price.
    Simplification, as in every paper bot here: shorts may be fractions of a share too, which Alpaca does not allow.
  - Each fill pays the spread measured at its own time of day. A missing quote counts as the stock's widest measured time."""
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context

import numpy as np
import pandas as pd
from numba import njit

from .. import falls, fast
from ..config import NY
from ..engine import LEVERAGED_BOOK, LONG_BOOK, liquidation_price
from ..strategies import Bars
from . import extended
from .extended import EARLY, ENOUGH, IMPACT, LATE, LIMIT, SIZES, regular_only

log = logging.getLogger("lab")
FEED_LAG, PATIENCE, LAST_CALL = 15 * 60, 5 * 60, 15 * 60


def cost_table(root) -> dict:
    """{symbol: (minutes after 9:30, cost per side)}, with every missing quote counted at the stock's widest time."""
    q = pd.concat([pd.read_csv(root / "costs" / "spreads.csv"), pd.read_csv(root / "extended_spreads.csv")])
    return {s: table(g) for s, g in q.groupby("ticker")}


def table(g) -> tuple:
    widest = g.groupby("minute").half_bp.mean().max()
    if not np.isfinite(widest):
        raise ValueError("no spreads measured")
    m = g.half_bp.fillna(widest).groupby(g.minute).mean().sort_index()
    return m.index.to_numpy(float), m.to_numpy() / 1e4 + IMPACT


def known_at(end, sec_end, shut):
    """When a minute ending at `end` is known. sec_end: that moment in seconds after 9:30. shut: that day's closing second."""
    live = (sec_end > -90 * 60) & (sec_end <= shut + 3600)
    return end + np.where(live, 0, FEED_LAG)


@njit(cache=True)
def simulate(t, day, o, h, l, c, regular, known, cost, money, final_call, sig_at, sig_close, sig_atr, sig_first, sig_last, el, xl, es, xs, k_stop, k_target, max_hold, lev_l, lev_s, slip, ml, ms, hold, begins, cut, off):
    """One account over every minute. Returns (trades, wins) before and from `cut`, the account's value at each day's end, and
    where it stands now: side, entry, shares, cash, first fill, last fill. off: minutes in which the bot is paused."""
    n, m = len(t), len(sig_at)
    out, path, days = np.zeros((2, 2)), np.ones(n), 0
    cash, side, entry, qty, base, stop, target, held, blocked = 1.0, 0, 0.0, 0.0, 1.0, 0.0, 0.0, 0, 0
    leave_at, leave_from = np.inf, -1.0    # when an exit order was sent, and the money traded by its first minute
    touched = np.inf                       # when a stop or target touched outside regular hours becomes known
    want, want_at, want_from, want_j = 0, 0.0, -1.0, 0
    free_at = own_at = 0.0                 # when the bot knows its last exit, and its last entry, filled
    j, began, latest = 0, 0.0, 0.0
    for i in range(n):
        w = 1 if day[i] >= cut else 0
        if i and day[i] != day[i - 1] and side != 0:
            cash -= fast.financing(side, qty, c[i - 1], cash + side * qty * (c[i - 1] - entry), day[i] - day[i - 1])
            if not hold and leave_at == np.inf:   # yesterday's last exit order was sent, though no minute traded after it
                leave_at, leave_from = t[i], -1.0
        while j < m and sig_at[j] <= t[i]:   # candles whose end is known by now
            if touched <= sig_at[j]:
                blocked = side
                if leave_at == np.inf:
                    leave_at, leave_from = touched, -1.0
                touched = np.inf
            if (blocked == 1 and not el[j]) or (blocked == -1 and not es[j]):
                blocked = 0
            if side != 0:
                held += 1
                if ((xl[j] if side > 0 else xs[j]) or (max_hold > 0 and held >= max_hold)) and leave_at == np.inf:
                    leave_at, leave_from = max(sig_at[j], own_at), -1.0
            want = 0
            if sig_at[j] >= begins and sig_atr[j] > 0 and (hold or not (sig_first[j] or sig_last[j])):
                want = 1 if (lev_l > 0 and el[j] and blocked != 1) else -1 if (lev_s > 0 and es[j] and blocked != -1) else 0
                want_at, want_from, want_j = sig_at[j], -1.0, j
            j += 1
        if touched <= t[i]:
            blocked = side
            if leave_at == np.inf:
                leave_at, leave_from = touched, -1.0
            touched = np.inf
        if not hold and side != 0 and final_call[i] and leave_at == np.inf:
            leave_at, leave_from = max(t[i], own_at), -1.0
        if not hold and final_call[i]:
            want = 0
        if off[i]:
            want = 0
            if side != 0 and leave_at == np.inf:
                leave_at, leave_from = max(t[i], own_at), -1.0
        fill = 0.0
        if side != 0 and leave_at <= t[i]:
            if leave_from < 0:
                leave_from = money[i]
            if regular[i] or money[i] - leave_from >= ENOUGH:
                fill = o[i]
        new = False
        for phase in range(2):
            if fill > 0:
                cash = max(cash + side * qty * (fill - entry) - qty * fill * cost[i], 0.0)
                out[w, 0] += 1
                latest = t[i]
                out[w, 1] += cash > base
                side, fill, leave_at, leave_from, touched = 0, 0.0, np.inf, -1.0, np.inf
                free_at = 0.0 if regular[i] else known[i]
            if phase == 1:
                break
            if want != 0 and want_at <= t[i]:
                if want_from < 0 and side == 0 and t[i] >= free_at:  # the order goes out once the account is known to be flat
                    want_from = money[i]
                if t[i] > want_at + PATIENCE:
                    want = 0
                elif side == 0 and want_from >= 0 and cash > 0.02 and want != blocked and (regular[i] or money[i] - want_from >= ENOUGH):
                    if regular[i] or want * (o[i] - sig_close[want_j]) <= LIMIT * sig_close[want_j]:
                        side, entry, base, held, new = want, o[i], cash, 0, True
                        own_at = 0.0 if regular[i] else known[i]
                        lev = lev_l if side > 0 else lev_s
                        qty = lev * cash / (entry * (1 + lev * cost[i]))
                        cash -= qty * entry * cost[i]
                        stop = entry - side * k_stop * sig_atr[want_j]
                        target = entry + side * k_target * sig_atr[want_j] if k_target > 0 else 0.0
                        latest = t[i]
                        began = began or latest
                        want = 0                          # beyond its limit an order goes on resting until it expires
            if side != 0:
                liq = liquidation_price(entry, side, qty, cash, ml, ms)
                level = max(stop, liq) if side > 0 else min(stop, liq)
                worst, best = (l[i], h[i]) if side > 0 else (h[i], l[i])
                if regular[i] and not new and target > 0 and side * (o[i] - target) >= 0 and side * (o[i] - level) > 0:
                    worst = o[i]                          # it opened beyond the target, so the target came first
                hit = 1 if side * (worst - level) <= 0 else 2 if target > 0 and side * (best - target) >= 0 else 0
                if hit and regular[i]:
                    if hit == 1:                          # a minute that opens beyond the level fills there
                        fill = (o[i] if side * (o[i] - level) < 0 and not new else level) * (1 - side * slip)
                    else:
                        fill = target
                    blocked = side
                elif hit:
                    touched = min(touched, max(known[i], own_at))
        if i == n - 1 or day[i + 1] != day[i]:
            path[days] = max(cash + side * qty * (c[i] - entry), 0.0) if side != 0 else cash
            days += 1
    return out, path[:days], np.array([side, entry, qty, cash, began, latest])


def prepare(raw, longer: bool) -> dict:
    """What the simulator needs to know about every minute."""
    day, sec = fast.session_seconds(raw["t"])
    shut = fast.closing_second(day).astype(float)
    last = np.where(longer, LATE - LAST_CALL, shut - 60)
    return raw | {"day": day, "sec": sec, "shut": shut, "regular": (sec >= 0) & (sec < shut), "known": known_at(raw["t"] + 60, sec + 60, shut), "final_call": sec >= last, "money": np.append(0, np.cumsum(raw["c"] * raw["v"]))[:-1]}


def minute_costs(m, tab, floor) -> np.ndarray:
    """The cost of a fill in each minute. Half days count their hours after 13:00 as after the close."""
    sec = np.where(m["sec"] >= m["shut"], m["sec"] - m["shut"] + 23400, m["sec"])
    return np.maximum(extended.cost_at(tab, sec), floor)


def signals_at(b, size, m, longer) -> tuple:
    """For each candle: when its signal can be acted on, and whether an order from it would fall in a day's first or last candle."""
    day, sec = fast.session_seconds(b["t"])
    shut = fast.closing_second(day).astype(float)
    first, end = (float(EARLY), np.full(len(sec), float(LATE))) if longer else (0.0, shut)
    close = np.minimum(sec + size, end)
    at = known_at(b["t"] - sec + close, close, shut) if longer else b["t"] - sec + close
    if longer:                                               # a candle with minutes from before 8:00 is whole at 8:15
        begun = b["t"] - sec
        at = np.where((sec < -90 * 60) & (close > -90 * 60), np.maximum(at, begun - 75 * 60), at)
    over = at - (b["t"] - sec) >= end                        # trading has ended: the next day's first minute
    days = np.unique(m["day"])
    k = np.searchsorted(days, day, "right")
    zero = dict(zip(*[x.tolist() for x in np.unique(m["day"], return_index=True)]))
    start = np.array([m["t"][zero[d]] - m["sec"][zero[d]] for d in days] + [np.inf])[k] + first
    at = np.where(over, start, at)
    return at, over, ~over & (close + size >= end)


def play(m, closes, atr, when, sig, rule, lev, tm, size, begins, cut, cost, off=None) -> tuple:
    """simulate for one bot. The live bots (longer_desk.py) call this too."""
    at, first, last = when
    return simulate(m["t"], m["day"], m["o"], m["h"], m["l"], m["c"], m["regular"], m["known"], cost, m["money"], m["final_call"], at, closes, atr, first, last, *sig, float(rule.stop_atr), float(rule.target_atr), int(rule.max_hold), float(lev[1]), float(lev[-1]), float(max(tm.slip, IMPACT)), tm.maint_long, tm.maint_short, size >= fast.HOLD, begins, cut, np.zeros(len(m["t"]), bool) if off is None else off)


def test_symbol(job) -> list:
    symbol, folder, tab, twice = job
    with np.load(folder / f"{symbol}.npz") as z:
        whole = {k: z[k].astype(np.float64) for k in z.files}
    with np.load(folder / "SPY.npz") as z:
        s = regular_only({k: z[k].astype(np.float64) for k in ("t", "o", "c")})
    sday, _ = fast.session_seconds(s["t"])
    ends = np.append(np.flatnonzero(np.diff(sday)), len(sday) - 1)
    spy = sday[ends] + 719163, s["c"][ends]
    day, sec = fast.session_seconds(whole["t"])
    days = np.intersect1d(np.unique(sday), np.unique(day[(sec >= 0) & (sec < fast.closing_second(day))]))  # both versions live on the same days
    missing = len(np.setdiff1d(np.unique(day[np.isin(day, sday)]), days))
    if missing:                                              # a day halted from the open on would be left out knowing the future
        raise RuntimeError(f"{symbol}: {missing} days traded only outside regular hours")
    whole = {k: x[np.isin(day, days) & (sec >= EARLY) & (sec < LATE)] for k, x in whole.items()}
    year = datetime.fromtimestamp(float(whole["t"][-1]), NY).year
    cut = datetime(year, 1, 1).toordinal() - 719163
    if len(days) < 250:
        cut = days[int(len(days) * .75)]
    rows, tm, begins = [], fast.terms(symbol), {}
    for longer in (False, True):
        raw = whole if longer else regular_only(whole)
        m = prepare(raw, longer)
        cost = minute_costs(m, tab, tm.cost) * (2 if twice else 1)
        for minutes in SIZES:
            size = 60 * minutes
            b = fast.resample(raw, size)
            at, first, last = signals_at(b, size, m, longer)
            if not longer:
                begins[minutes] = at[min(fast.WARMUP, len(at) - 1)]
            x = Bars(*(b[k] for k in "ohlcv"))
            atr = x.atr()
            for rule in fast.RULES:
                with np.errstate(all="ignore"):
                    sig = [np.asarray(y, bool) for y in rule.rule(x)]
                for book in (LONG_BOOK, LEVERAGED_BOOK):
                    lev = fast.exposure(book, symbol, size)
                    r, eq, _ = play(m, b["c"], atr, (at, first, last), sig, rule, lev, tm, size, begins[minutes], cut, cost)
                    assert len(eq) == len(days)
                    a = int(np.searchsorted(days, cut))
                    before = eq[a - 1] if a else 1.0
                    when = np.append(days[0] - 1, days) + 719163
                    j = falls.judge(when, np.append(1.0, eq), spy)
                    rows.append((symbol, minutes, book, rule.id, "extended" if longer else "regular", before - 1, eq[-1] / before - 1 if before > 0 else -1.0, *r[0], *r[1], j["pnl"], j["spy_pnl"], j["worst"], j["hold"], j["early"], json.dumps(falls.by_year(when, np.append(1.0, eq)))))
    return rows


COLUMNS = ["ticker", "minutes", "book", "strategy", "hours", "prior_ret", "recent_ret", "prior_trades", "prior_wins", "recent_trades", "recent_wins", "pnl", "spy_pnl", "worst", "hold", "early", "years"]


async def study(root):
    import asyncio
    folder = root / "extended"
    await extended.bars(folder)
    tables = cost_table(root)

    def run(twice):
        with ProcessPoolExecutor(4, get_context("spawn")) as pool:
            return pd.DataFrame([r for part in pool.map(test_symbol, [(s, folder, tables[s], twice) for s in fast.SYMBOLS]) for r in part], columns=COLUMNS)
    df, two = await asyncio.to_thread(run, False), await asyncio.to_thread(run, True)
    key = ["ticker", "minutes", "book", "strategy"]
    df = df.merge(two[[*key, "hours", "pnl"]].rename(columns={"pnl": "pnl_twice"}), on=[*key, "hours"])
    df.to_csv(root / "extended2.csv.gz", index=False)
    df["both"] = (df.prior_ret > 0) & (df.recent_ret > 0) & (df.prior_trades >= 10) & (df.recent_trades >= 5)
    for (h, m, k), g in df.groupby(["hours", "minutes", "book"]):
        log.info("EX2 candles %s", json.dumps({"hours": h, "minutes": int(m), "book": k, "tested": len(g), "profit": int((g.pnl > 0).sum()), "both": int(g.both.sum()), "beats_spy": int((g.both & (g.pnl > g.spy_pnl)).sum()), "on_hold": int((g.both & g.hold).sum()), "median": round(float(g.pnl.median()), 1), "trades": int((g.prior_trades + g.recent_trades).median())}))
    w = df.pivot_table(index=key, columns="hours", values="pnl")
    log.info("EX2 better with the longer day: %d of %d, median change $%.0f", int((w.extended > w.regular).sum()), len(w), float((w.extended - w.regular).median()))
    keep = df[(df.hours == "extended") & df.both]
    lines = ["|".join(map(str, (r.ticker, r.minutes, r.book, r.strategy, r.pnl, w.regular[r.ticker, r.minutes, r.book, r.strategy], r.spy_pnl, r.worst, int(r.hold), int(r.early), int(r.prior_trades + r.recent_trades), int(r.prior_wins + r.recent_wins), r.pnl_twice, ",".join(f"{y[2:]}:{v}" for y, v in json.loads(r.years).items())))) for r in keep.itertuples()]
    for i in range(0, len(lines), 80):
        log.info("EX2BOT %s", ";".join(lines[i:i + 80]))
        await asyncio.sleep(.1)
