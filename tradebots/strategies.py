"""100 rule sets. Each runs in two books:

  long book      long only, no leverage
  leveraged book long and short, up to 3x long / 2x short intraday and 2x overnight

50 are day trades that are always flat by the close, and 50 are swing trades.

Timing contract: a decision for session t may use bars up to t-1 plus the opening price of t.
tests/test_no_lookahead.py enforces it.
"""
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from . import indicators as ta


@dataclass(frozen=True)
class Strategy:
    id: str
    name: str
    family: str
    style: str               # "day" or "swing"
    rule: object = field(repr=False)
    stop_atr: float = 2.0
    target_atr: float = 0.0  # 0 = no target
    max_hold: int = 0        # sessions, 0 = no limit
    how: str = ""


class Bars:
    """Daily bars with cached indicators. The last bar may be today's, with only the open known."""

    def __init__(self, o, h, l, c, v):
        self.o, self.h, self.l, self.c, self.v = (np.asarray(x, dtype=np.float64) for x in (o, h, l, c, v))
        self._memo = {}

    def __len__(self):
        return len(self.c)

    def get(self, key, make):
        if key not in self._memo:
            self._memo[key] = make()
        return self._memo[key]

    def sma(self, n): return self.get(("sma", n), lambda: ta.sma(self.c, n))
    def ema(self, n): return self.get(("ema", n), lambda: ta.ema(self.c, n))
    def rsi(self, n): return self.get(("rsi", n), lambda: ta.rsi(self.c, n))
    def sd(self, n): return self.get(("sd", n), lambda: ta.rolling(self.c, n, 2))
    def atr(self, n=14): return self.get(("atr", n), lambda: ta.atr(self.h, self.l, self.c, n))
    def hi(self, n): return self.get(("hi", n), lambda: ta.highest(self.h, n))
    def lo(self, n): return self.get(("lo", n), lambda: ta.lowest(self.l, n))
    def adx(self): return self.get("adx", lambda: ta.adx(self.h, self.l, self.c))
    def supertrend(self, n, m): return self.get(("st", n, m), lambda: ta.supertrend(self.h, self.l, self.c, self.atr(n), m))

    @cached_property
    def patterns(self): return ta.candle_patterns(self.o, self.h, self.l, self.c)

    @cached_property
    def clv(self): return ta.close_location(self.h, self.l, self.c)

    @cached_property
    def rel_volume(self):
        base = ta.lag(ta.sma(self.v, 20))
        return np.where(base > 0, self.v / np.where(base > 0, base, 1), np.nan)


# ---------------------------------------------------------------- swing rules
# Return enter-long, exit-long, enter-short, exit-short judged at each close. The engine acts at the next open.

def _trend(up, down):
    return up, ~up, down, ~down


def _cross(kind, fast, slow):
    def rule(b):
        f, s = getattr(b, kind)(fast), getattr(b, kind)(slow)
        return _trend(f > s, f < s)
    return rule


def _macd(fast, slow, sig):
    def rule(b):
        line = b.ema(fast) - b.ema(slow)
        signal = ta.ema(line, sig)
        return _trend(line > signal, line < signal)
    return rule


def _donchian(n, m):
    def rule(b):
        return (b.c > ta.lag(b.hi(n)), b.c < ta.lag(b.lo(m)), b.c < ta.lag(b.lo(n)), b.c > ta.lag(b.hi(m)))
    return rule


def _rsi_revert(n, low, exit_at, trend=True):
    def rule(b):
        r, up = b.rsi(n), (b.c > b.sma(200)) if trend else np.ones(len(b), bool)
        dn = (b.c < b.sma(200)) if trend else up
        return (r < low) & up, r > exit_at, (r > 100 - low) & dn, r < 100 - exit_at
    return rule


def _boll_revert(n, k):
    def rule(b):
        m, s = b.sma(n), b.sd(n)
        return b.c < m - k * s, b.c > m, b.c > m + k * s, b.c < m
    return rule


def _boll_break(n, k):
    def rule(b):
        m, s = b.sma(n), b.sd(n)
        return b.c > m + k * s, b.c < m, b.c < m - k * s, b.c > m
    return rule


def _keltner(n, k):
    def rule(b):
        m, a = b.ema(n), b.atr()
        return b.c > m + k * a, b.c < m, b.c < m - k * a, b.c > m
    return rule


def _supertrend(n, m):
    def rule(b):
        d = b.supertrend(n, m)
        return _trend(d > 0, d < 0)
    return rule


def _adx(level):
    def rule(b):
        a, p, m = b.adx()
        return (a > level) & (p > m), p < m, (a > level) & (m > p), m < p
    return rule


def _stoch(n, d):
    def rule(b):
        k, sig = ta.stochastic(b.h, b.l, b.c, n, d)
        return (k < 20) & (k > sig), k > 80, (k > 80) & (k < sig), k < 20
    return rule


def _momentum(n):
    def rule(b):
        r = b.c / ta.lag(b.c, n) - 1
        return _trend(r > 0, r < 0)
    return rule


def _near_high(b):
    hi, lo = b.hi(250), b.lo(250)
    return b.c > 0.95 * hi, b.c < 0.85 * hi, b.c < 1.05 * lo, b.c > 1.15 * lo


def _cci(revert):
    def rule(b):
        tp = (b.h + b.l + b.c) / 3
        dev = ta.rolling(tp, 20, 3)
        x = np.where(dev > 0, (tp - ta.sma(tp, 20)) / (0.015 * np.where(dev > 0, dev, 1)), 0.0)
        if revert:
            return x < -150, x > 0, x > 150, x < 0
        return x > 100, x < 0, x < -100, x > 0
    return rule


def _obv(b):
    x = ta.obv(b.c, b.v)
    m = ta.sma(x, 20)
    return _trend((x > m) & (b.c > b.sma(20)), (x < m) & (b.c < b.sma(20)))


def _mfi(b):
    x = ta.mfi(b.h, b.l, b.c, b.v)
    return x < 20, x > 55, x > 80, x < 45


def _cmf(b):
    x = ta.cmf(b.h, b.l, b.c, b.v)
    return x > 0.1, x < 0, x < -0.1, x > 0


def _sar(b):
    d = ta.parabolic_sar(b.h, b.l)
    return _trend(d > 0, d < 0)


def _aroon(b):
    x = ta.aroon(b.h, b.l, 25)
    return x > 50, x < 0, x < -50, x > 0


def _pattern(name):
    def rule(b):
        p, never = b.patterns[name], np.zeros(len(b), bool)
        return p > 0, never, p < 0, never
    return rule


def _inside_break(b):
    inside = (ta.lag(b.h) < ta.lag(b.h, 2)) & (ta.lag(b.l) > ta.lag(b.l, 2))
    never = np.zeros(len(b), bool)
    return inside & (b.c > ta.lag(b.h, 2)), never, inside & (b.c < ta.lag(b.l, 2)), never


def _streak(n):
    def rule(b):
        d = np.sign(np.diff(b.c, prepend=np.nan))
        run = ta.sma(np.nan_to_num(d), n)
        return run <= -1 + 1e-9, d > 0, run >= 1 - 1e-9, d < 0
    return rule


def _ichimoku(b):
    conv, base = (b.hi(9) + b.lo(9)) / 2, (b.hi(26) + b.lo(26)) / 2
    a, z = ta.lag((conv + base) / 2, 26), ta.lag((b.hi(52) + b.lo(52)) / 2, 26)
    return ((b.c > np.maximum(a, z)) & (conv > base), b.c < base, (b.c < np.minimum(a, z)) & (conv < base), b.c > base)


# ---------------------------------------------------------------- day rules
# Return long[t], short[t], long trigger[t], short trigger[t] for session t. Trigger 0 = buy or sell the open.

def _prev(x):
    out = np.zeros(len(x), dtype=bool)
    out[1:] = x[:-1]
    return out


_FILTERS = {
    "": lambda b: (np.ones(len(b), bool), np.ones(len(b), bool)),
    "with the 20-day trend": lambda b: (_prev(b.c > b.sma(20)), _prev(b.c < b.sma(20))),
    "after a narrow day": lambda b: (_prev((b.h - b.l) <= ta.lowest(b.h - b.l, 7)),) * 2,
    "after an inside day": lambda b: (_prev((b.h < ta.lag(b.h)) & (b.l > ta.lag(b.l))),) * 2,
    "after heavy volume": lambda b: (_prev(b.rel_volume > 1.5),) * 2,
}


def _vol_break(k, filt):
    def rule(b):
        up, dn = _FILTERS[filt](b)
        r = ta.lag(b.h - b.l)
        low = b.o - k * r
        return up, dn & (low > 0), b.o + k * r, low
    return rule


def _gap(size, fade, filt):
    def rule(b):
        up, dn = _FILTERS[filt](b)
        g = (b.o - ta.lag(b.c)) / ta.lag(b.atr())
        hi, lo, zero = g > size, g < -size, np.zeros(len(b))
        return ((lo if fade else hi) & up, (hi if fade else lo) & dn, zero, zero)
    return rule


def _prior_level(filt):
    def rule(b):
        up, dn = _FILTERS[filt](b)
        return up, dn, ta.lag(b.h), ta.lag(b.l)
    return rule


def _open_to_close(make):
    def rule(b):
        up, dn = make(b)
        zero = np.zeros(len(b))
        return _prev(up), _prev(dn), zero, zero
    return rule


def _ret(b): return b.c / ta.lag(b.c) - 1


_PAT = lambda name: (lambda b: (b.patterns[name] > 0, b.patterns[name] < 0))


def _build():
    out = []

    def swing(name, family, rule, how, stop=2.5, target=0.0, hold=0):
        out.append(Strategy(f"S{sum(s.style == 'swing' for s in out) + 1:02d}", name, family, "swing", rule, stop, target, hold, how))

    def day(name, family, rule, how, stop=1.0, target=0.0):
        out.append(Strategy(f"D{sum(s.style == 'day' for s in out) + 1:02d}", name, family, "day", rule, stop, target, 1, how))

    for f, s in ((5, 20), (10, 30), (10, 50), (20, 100), (50, 200)):
        swing(f"SMA {f}/{s} trend", "Trend", _cross("sma", f, s), f"Holds while the {f}-day average is on the right side of the {s}-day.", 3)
    for f, s in ((8, 21), (12, 26), (20, 50)):
        swing(f"EMA {f}/{s} trend", "Trend", _cross("ema", f, s), f"Holds while the {f}-day EMA is on the right side of the {s}-day.", 3)
    for p in ((12, 26, 9), (5, 35, 5)):
        swing("MACD %d/%d/%d" % p, "Trend", _macd(*p), "Holds while MACD is on the right side of its signal line.", 3)
    for n, m in ((10, 5), (20, 10), (55, 20)):
        swing(f"Donchian {n}/{m} breakout", "Breakout", _donchian(n, m), f"Enters on a {n}-day breakout, exits on a {m}-day break the other way.", 2.5)
    for low in (5, 10, 20):
        swing(f"RSI(2) under {low} dip", "Mean reversion", _rsi_revert(2, low, 60), "Buys sharp dips in an uptrend; mirror image for shorts.", 3, 0, 10)
    for low in (30, 35):
        swing(f"RSI(14) under {low} rebound", "Mean reversion", _rsi_revert(14, low, 50, False), "Buys oversold readings and exits at neutral.", 3, 0, 20)
    for n, k in ((20, 2), (20, 2.5), (10, 1.5)):
        swing(f"Bollinger {n}/{k} rebound", "Mean reversion", _boll_revert(n, k), "Enters outside the band, exits at the middle.", 3, 0, 15)
    for k in (1, 2):
        swing(f"Bollinger 20/{k} breakout", "Breakout", _boll_break(20, k), "Enters outside the band and rides it back to the middle.", 2.5)
    for k in (1.5, 2):
        swing(f"Keltner 20/{k} breakout", "Breakout", _keltner(20, k), "Enters beyond the ATR channel, exits at the 20-day EMA.", 2.5)
    for n, m in ((10, 3), (7, 2), (14, 4)):
        swing(f"Supertrend {n}/{m}", "Trend", _supertrend(n, m), "Follows the ATR trailing trend line.", 4)
    swing("ADX over 25 trend", "Trend", _adx(25), "Trades only when the trend is strong.", 3)
    for n in (5, 14):
        swing(f"Stochastic {n} turn", "Mean reversion", _stoch(n, 3), "Enters when an extreme reading turns.", 2.5, 0, 15)
    for n in (10, 20, 60, 120):
        swing(f"{n}-day momentum", "Momentum", _momentum(n), f"Holds in the direction of the last {n} days.", 4)
    swing("52-week high momentum", "Momentum", _near_high, "Holds near the yearly high; shorts near the yearly low.", 4)
    swing("CCI breakout", "Momentum", _cci(False), "Enters beyond ±100, exits at zero.", 2.5)
    swing("CCI rebound", "Mean reversion", _cci(True), "Fades readings beyond ±150.", 3, 0, 15)
    swing("On-balance volume trend", "Volume", _obv, "Price and volume flow must agree.", 3)
    swing("Money flow rebound", "Volume", _mfi, "Fades extreme money flow.", 3, 0, 15)
    swing("Chaikin money flow", "Volume", _cmf, "Follows steady buying or selling pressure.", 3)
    swing("Parabolic SAR", "Trend", _sar, "Follows the SAR flip.", 4)
    swing("Aroon 25", "Trend", _aroon, "Follows whichever extreme is more recent.", 3)
    for p in ("Engulfing", "Hammer / shooting star", "Morning / evening star", "Three soldiers / crows"):
        swing(f"{p} swing", "Candles", _pattern(p), "Enters after the candle pattern and holds up to 5 days.", 1.5, 3, 5)
    swing("Inside-bar breakout swing", "Candles", _inside_break, "Enters when an inside bar breaks.", 1.5, 3, 5)
    swing("3-day streak fade", "Mean reversion", _streak(3), "Fades three closes in a row.", 2.5, 0, 5)
    swing("Ichimoku cloud", "Trend", _ichimoku, "Trades outside the cloud.", 3)

    names = list(_FILTERS)
    for k in (0.3, 0.5, 0.7, 1.0):
        for f in names[:3]:
            day(f"Range breakout {k}x {f}".strip(), "Intraday breakout", _vol_break(k, f), f"Enters when price moves {k}x yesterday's range from the open.", 1 + k)  # a stop back at the open would sit inside almost every bar
    for size in (0.25, 0.5, 1.0):
        for f in names[:2]:
            day(f"Gap fade {size} ATR {f}".strip(), "Gap", _gap(size, True, f), "Trades against the opening gap.")
    for size in (0.25, 0.5, 1.0):
        for f in names[:2]:
            day(f"Gap and go {size} ATR {f}".strip(), "Gap", _gap(size, False, f), "Trades with the opening gap.")
    for f in names:
        day(f"Prior high/low break {f}".strip(), "Intraday breakout", _prior_level(f), "Enters when yesterday's high or low breaks.")
    otc = lambda name, fam, make, how: day(name, fam, _open_to_close(make), how)
    otc("Follow yesterday", "Open to close", lambda b: (_ret(b) > 0, _ret(b) < 0), "Trades in yesterday's direction.")
    otc("Fade yesterday", "Open to close", lambda b: (_ret(b) < 0, _ret(b) > 0), "Trades against yesterday's direction.")
    otc("Fade a 1 ATR move", "Open to close", lambda b: (b.c - ta.lag(b.c) < -b.atr(), b.c - ta.lag(b.c) > b.atr()), "Fades an unusually big day.")
    otc("Strong close follow", "Open to close", lambda b: (b.clv > 0.6, b.clv < -0.6), "Follows a close near the day's extreme.")
    otc("Strong close fade", "Open to close", lambda b: (b.clv < -0.6, b.clv > 0.6), "Fades a close near the day's extreme.")
    for low in (5, 10, 20):
        otc(f"RSI(2) under {low} day trade", "Open to close", lambda b, low=low: (b.rsi(2) < low, b.rsi(2) > 100 - low), "Buys a sharp dip for one session.")
    for p in ("Engulfing", "Hammer / shooting star", "Morning / evening star", "Three soldiers / crows", "Marubozu", "Outside bar", "Doji reversal"):
        otc(f"{p} day trade", "Candles", _PAT(p), "Trades the session after the candle pattern.")
    otc("20-day trend, day only", "Open to close", lambda b: (b.c > b.sma(20), b.c < b.sma(20)), "Holds the trend but only during market hours.")
    otc("EMA 8/21 trend, day only", "Open to close", lambda b: (b.ema(8) > b.ema(21), b.ema(8) < b.ema(21)), "Holds the trend but only during market hours.")
    otc("Supertrend, day only", "Open to close", lambda b: (b.supertrend(10, 3) > 0, b.supertrend(10, 3) < 0), "Holds the trend but only during market hours.")
    otc("Volume spike follow", "Volume", lambda b: ((b.rel_volume > 2) & (_ret(b) > 0), (b.rel_volume > 2) & (_ret(b) < 0)), "Follows a heavy-volume day.")
    otc("Volume spike fade", "Volume", lambda b: ((b.rel_volume > 2) & (_ret(b) < 0), (b.rel_volume > 2) & (_ret(b) > 0)), "Fades a heavy-volume day.")
    otc("Quiet uptrend, day only", "Open to close", lambda b: ((b.c > b.sma(50)) & (b.atr(5) < b.atr(20)), (b.c < b.sma(50)) & (b.atr(5) < b.atr(20))), "Trades the trend while volatility is falling.")
    return out


STRATEGIES = _build()
BY_ID = {s.id: s for s in STRATEGIES}
