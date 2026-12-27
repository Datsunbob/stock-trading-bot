"""Bar-by-bar simulator used for every backtest.

Where a daily bar cannot say which came first, the simulator picks the worse outcome:
  - stop and target both inside one bar: the stop fills
  - both breakout sides hit in one session: the losing side is taken
  - a breakout entry whose stop is inside the bar: the stop fills
Whatever the open already decides (a gap through a stop, target or trigger) fills at the open.
"""
from dataclasses import dataclass

import numpy as np
from numba import njit

from .strategies import Bars, Strategy

LONG_BOOK, LEVERAGED_BOOK = "long", "leveraged"
MARGIN_RATE, BORROW_RATE = 0.075, 0.03  # yearly, charged on positions held overnight
YEAR = 252


@dataclass(frozen=True)
class Terms:
    """What one instrument costs and how much leverage it may carry."""
    cost: float = 0.0005         # per side, fraction of price
    max_leverage: float = 3.0
    slip: float = 0.0005         # extra on fills a moving price sets off: stops and breakout entries
    maint_long: float = 0.25
    maint_short: float = 0.30


def terms_for(group: str, dollar_volume: float, price: float) -> Terms:
    bps = 2 if dollar_volume > 5e8 else 5 if dollar_volume > 5e7 else 10
    cost = max(bps / 1e4, 0.005 / max(price, 0.01))
    slip = max(cost, 0.0003)
    if group == "Leveraged ETF":  # brokers scale margin with the fund's own leverage
        return Terms(cost, 1.0, slip, 0.75, 0.90)
    return Terms(cost, slip=slip)


def leverage(strategy: Strategy, book: str, terms: Terms) -> tuple[float, float]:
    """Long and short exposure as a multiple of equity. Zero means that side is not traded."""
    if book == LONG_BOOK:
        return 1.0, 0.0
    if strategy.style == "day":
        return min(3.0, terms.max_leverage), min(2.0, terms.max_leverage)
    return min(2.0, terms.max_leverage), min(2.0, terms.max_leverage)


@njit(cache=True)
def liquidation_price(entry, side, qty, cash, ml, ms):
    """Price at which equity equals the maintenance requirement. `cash` is equity before open profit,
    so fees and interest already paid move the level closer."""
    if side > 0:
        return (entry - cash / qty) / (1 - ml)
    return (entry + cash / qty) / (1 + ms)


@njit(cache=True)
def run_swing(o, h, l, c, atr, el, xl, es, xs, k_stop, k_target, max_hold, lev_l, lev_s, cost, slip, ml, ms, margin, borrow):
    """Returns equity, side held, and up to two finished trades per session as
    (equity at entry, equity at exit, entry session, liquidated), plus the trade still open at each close."""
    n = len(c)
    eq, pos = np.ones(n), np.zeros(n)
    done = np.zeros((n, 2, 4))
    still = np.zeros((n, 2))
    cash, side, entry, qty, base, born = 1.0, 0, 0.0, 0.0, 1.0, 0
    stop, target, held, blocked = 0.0, 0.0, 0, 0
    for t in range(1, n):
        fill, was_liq, slot = 0.0, False, 0
        if (blocked == 1 and not el[t - 1]) or (blocked == -1 and not es[t - 1]):
            blocked = 0
        if side != 0:
            notional = qty * c[t - 1]
            equity = cash + side * qty * (c[t - 1] - entry)
            cash -= (max(notional - equity, 0.0) * margin if side > 0 else notional * borrow) / 252
            liq = liquidation_price(entry, side, qty, cash, ml, ms)
            if side * (o[t] - liq) <= 0:
                fill, was_liq, blocked = o[t], True, side
            elif side * (o[t] - stop) <= 0 or (target > 0 and side * (o[t] - target) >= 0):
                fill, blocked = o[t], side
            elif (xl[t - 1] if side > 0 else xs[t - 1]) or (max_hold > 0 and held >= max_hold):
                fill = o[t]
        for phase in range(2):
            if fill > 0:
                cash = max(cash + side * qty * (fill - entry) - qty * fill * cost, 0.0)
                done[t, slot] = (base, cash, float(born), 1.0 if was_liq else 0.0)
                slot += 1
                side, fill, was_liq = 0, 0.0, False
            if phase == 1:
                break
            if side == 0 and cash > 0.02 and atr[t - 1] > 0:
                want = 1 if (lev_l > 0 and el[t - 1] and blocked != 1) else -1 if (lev_s > 0 and es[t - 1] and blocked != -1) else 0
                if want != 0:
                    side, entry, base, held, born = want, o[t], cash, 0, t
                    lev = lev_l if side > 0 else lev_s
                    qty = lev * cash / (entry * (1 + lev * cost))  # leverage holds after the entry fee
                    cash -= qty * entry * cost
                    stop = entry - side * k_stop * atr[t - 1]
                    target = entry + side * k_target * atr[t - 1] if k_target > 0 else 0.0
            if side != 0:
                held += 1
                pos[t] = side
                liq = liquidation_price(entry, side, qty, cash, ml, ms)
                first = max(stop, liq) if side > 0 else min(stop, liq)
                worst, best = (l[t], h[t]) if side > 0 else (h[t], l[t])
                if side * (worst - first) <= 0:
                    fill, was_liq, blocked = first * (1 - side * slip), first == liq, side
                elif target > 0 and side * (best - target) >= 0:
                    fill, blocked = target, side
        eq[t] = max(cash + (side * qty * (c[t] - entry) if side != 0 else 0.0), 0.0)
        if side != 0:
            still[t] = (base, float(born))
    return eq, pos, done, still


@njit(cache=True)
def _day_trade(side, entry, h, l, c, dist, reach, lev, cost, slip, ml, ms):
    qty = lev / (entry * (1 + lev * cost))
    cash = 1 - qty * entry * cost
    liq = liquidation_price(entry, side, qty, cash, ml, ms)
    stop = entry - side * dist
    first = max(stop, liq) if side > 0 else min(stop, liq)
    worst, best = (l, h) if side > 0 else (h, l)
    out, was_liq = c, False
    if side * (worst - first) <= 0:
        out, was_liq = first * (1 - side * slip), first == liq
    elif reach > 0 and side * (best - entry) >= reach:
        out = entry + side * reach
    return cash + side * qty * (out - entry) - qty * out * cost - 1, was_liq


@njit(cache=True)
def run_day(o, h, l, c, atr, want_l, want_s, trig_l, trig_s, k_stop, k_target, lev_l, lev_s, cost, slip, ml, ms):
    """At most one trade a session, always flat by the close. Trigger 0 means trade the open."""
    n = len(c)
    eq, pos = np.ones(n), np.zeros(n)
    done = np.zeros((n, 2, 4))
    cash = 1.0
    for t in range(1, n):
        a = atr[t - 1]
        if cash > 0.02 and a > 0:
            go_l = lev_l > 0 and want_l[t] and (trig_l[t] == 0 or h[t] >= trig_l[t])
            go_s = lev_s > 0 and want_s[t] and (trig_s[t] == 0 or l[t] <= trig_s[t])
            if go_l and go_s:  # an order already through its level at the open fills first
                now_l, now_s = o[t] >= trig_l[t], trig_s[t] == 0 or o[t] <= trig_s[t]
                if now_l and not now_s:
                    go_s = False
                elif now_s and not now_l:
                    go_l = False
            r, side, liq = 0.0, 0, False
            if go_l:
                r, liq = _day_trade(1, o[t] if o[t] >= trig_l[t] else trig_l[t] * (1 + slip), h[t], l[t], c[t], k_stop * a, k_target * a, lev_l, cost, slip, ml, ms)
                side = 1
            if go_s:
                x, q = _day_trade(-1, o[t] if trig_s[t] == 0 or o[t] <= trig_s[t] else trig_s[t] * (1 - slip), h[t], l[t], c[t], k_stop * a, k_target * a, lev_s, cost, slip, ml, ms)
                if side == 0 or x < r:
                    r, side, liq = x, -1, q
            if side != 0:
                before = cash
                cash *= 1 + max(r, -1.0)
                pos[t] = side
                done[t, 0] = (before, cash, float(t), 1.0 if liq else 0.0)
        eq[t] = cash
    return eq, pos, done, np.zeros((n, 2))


@njit(cache=True)
def _five_trade(side, trig, i, last, o, h, l, c, w, close, dist, lev, cost, slip, ml, ms):
    """One trade entered in bar i. Returns the equity multiple and whether it was liquidated."""
    at_open = trig > 0 and side * (o[i] - trig) >= 0
    entry = w[i] if trig == 0 else o[i] if at_open else trig * (1 + side * slip)
    qty = lev / (entry * (1 + lev * cost))
    left = 1 - qty * entry * cost
    liq = liquidation_price(entry, side, qty, left, ml, ms)
    stop = entry - side * dist
    level = max(stop, liq) if side > 0 else min(stop, liq)
    hit = 0.0
    if not at_open and side * (c[i] - level) <= 0:  # only this bar's close surely came after the entry
        hit = c[i]
    else:
        for j in range(i if at_open else i + 1, last):
            if side * ((l[j] if side > 0 else h[j]) - level) <= 0:
                hit = o[j] if side * (o[j] - level) <= 0 else level
                break
    was_liq = hit > 0 and side * (hit - liq) <= 0
    out = hit * (1 - side * slip) if hit > 0 else close
    return max(left + side * qty * (out - entry) - qty * out * cost, 0.0), was_liq


@njit(cache=True)
def replay_day(day_start, day_end, o, h, l, c, w, close, atr, want_l, want_s, trig_l, trig_s, k_stop, lev_l, lev_s, cost, slip, ml, ms):
    """run_day on real 5-minute bars, which show the true order of moves. day_start/day_end index the bars of
    each session (equal when it cannot be tested). Entries at the open pay the average price of the first five
    minutes, because nobody can both read the opening price and trade at it."""
    n = len(close)
    eq, pos = np.ones(n), np.zeros(n)
    done = np.zeros((n, 2, 4))
    cash = 1.0
    for t in range(1, n):
        a, last = atr[t - 1], day_end[t]
        go_l, go_s = lev_l > 0 and want_l[t], lev_s > 0 and want_s[t]
        if cash > 0.02 and a > 0 and (go_l or go_s):
            for i in range(day_start[t], last):
                hit_l = go_l and (trig_l[t] == 0 or h[i] >= trig_l[t])
                hit_s = go_s and (trig_s[t] == 0 or l[i] <= trig_s[t])
                if hit_l and hit_s:
                    now_l, now_s = o[i] >= trig_l[t], trig_s[t] == 0 or o[i] <= trig_s[t]
                    if now_l != now_s:
                        hit_l, hit_s = now_l, now_s
                if not (hit_l or hit_s):
                    continue
                x, side, liq = np.inf, 0, False
                if hit_l:
                    x, liq = _five_trade(1, trig_l[t], i, last, o, h, l, c, w, close[t], k_stop * a, lev_l, cost, slip, ml, ms)
                    side = 1
                if hit_s:
                    y, q = _five_trade(-1, trig_s[t], i, last, o, h, l, c, w, close[t], k_stop * a, lev_s, cost, slip, ml, ms)
                    if y < x:  # both sides inside one bar: take the worse
                        x, side, liq = y, -1, q
                before = cash
                cash *= x
                pos[t] = side
                done[t, 0] = (before, cash, float(t), 1.0 if liq else 0.0)
                break
        eq[t] = cash
    return eq, pos, done, np.zeros((n, 2))


def sessions_in(five, dates):
    """First and last bar of each session. A session that does not start at 9:30 is left out."""
    a, z = np.searchsorted(five["date"], dates), np.searchsorted(five["date"], dates, "right")
    opened = (z > a) & (five["minute"][np.minimum(a, len(five["minute"]) - 1)] == 570)
    return a, np.where(opened, z, a)


def replay(strategy: Strategy, book: str, bars: Bars, terms: Terms, first: int, dates, five: dict):
    """Day trades again, on 5-minute bars."""
    lev_l, lev_s = leverage(strategy, book, terms)
    atr = np.where(np.arange(len(bars)) >= first - 1, bars.atr(), np.nan)
    with np.errstate(all="ignore"):
        wl, ws, tl, ts = strategy.rule(bars)
    a, z = sessions_in(five, dates)
    return replay_day(a, z, *(five[k] for k in "ohlcw"), bars.c, atr, wl, ws, np.nan_to_num(tl, nan=np.inf), np.nan_to_num(ts, nan=1e-12),
                      strategy.stop_atr, lev_l, lev_s, terms.cost, terms.slip, terms.maint_long, terms.maint_short)


def simulate(strategy: Strategy, book: str, bars: Bars, terms: Terms, first: int = 1, rates=(MARGIN_RATE, BORROW_RATE)):
    """Equity (starting at 1), side held, finished trades and the trade open at each close.
    Earlier bars than `first` only warm up the indicators."""
    lev_l, lev_s = leverage(strategy, book, terms)
    atr = bars.get(("atr from", first), lambda: np.where(np.arange(len(bars)) >= first - 1, bars.atr(), np.nan))
    with np.errstate(all="ignore"):
        sig = bars.get(("signals", strategy.id), lambda: strategy.rule(bars))
    if strategy.style == "day":
        wl, ws, tl, ts = sig
        return run_day(bars.o, bars.h, bars.l, bars.c, atr, wl, ws, np.nan_to_num(tl, nan=np.inf), np.nan_to_num(ts, nan=1e-12),
                       strategy.stop_atr, strategy.target_atr, lev_l, lev_s, terms.cost, terms.slip, terms.maint_long, terms.maint_short)
    return run_swing(bars.o, bars.h, bars.l, bars.c, atr, *sig, strategy.stop_atr, strategy.target_atr, strategy.max_hold,
                     lev_l, lev_s, terms.cost, terms.slip, terms.maint_long, terms.maint_short, *rates)


@njit(cache=True)
def window_stats(eq, done, still, a, b):
    """Stats for sessions a..b-1, in the order of STATS. A trade opened before the window counts only
    for what it earned inside it."""
    out = np.zeros(10)
    if b <= a or a < 1:
        return out
    start = eq[a - 1]
    peak, mdd, worst, total, sq, prev = start, 0.0, np.inf, 0.0, 0.0, start
    n = b - a
    wins, trades, gain, loss, best, liq = 0, 0, 0.0, 0.0, -1.0, 0
    for t in range(a, b):
        r = eq[t] / prev - 1 if prev > 0 else 0.0
        total += r
        sq += r * r
        worst = min(worst, r)
        peak = max(peak, eq[t])
        if peak > 0:
            mdd = max(mdd, 1 - eq[t] / peak)
        prev = eq[t]
        for k in range(2):
            base, end, born, was_liq = done[t, k]
            if base > 0:
                trades += 1
                liq += int(was_liq)
                inside = base if born >= a else start
                if end > inside:
                    wins += 1
                    gain += end - inside
                else:
                    loss += inside - end
                if inside > 0:
                    best = max(best, end / inside)
    if still[b - 1, 0] > 0:
        inside = still[b - 1, 0] if still[b - 1, 1] >= a else start
        if inside > 0:
            best = max(best, eq[b - 1] / inside)
    ret = eq[b - 1] / start - 1 if start > 0 else 0.0
    mean = total / n
    sd = np.sqrt(max(sq / n - mean * mean, 0.0))
    out[:] = np.array([ret, mean / sd * np.sqrt(252.0) if sd > 1e-12 else 0.0, mdd, sd * np.sqrt(252.0), worst, trades,
                       wins / trades if trades else 0.0, gain / loss if loss > 0 else (99.0 if gain > 0 else 0.0), liq, (1 + ret) / best - 1 if best > 0 else 0.0 if best == 0 else ret])
    return out


STATS = ["ret", "sharpe", "mdd", "vol", "worst", "trades", "win", "pf", "liq", "ret_ex_best"]
