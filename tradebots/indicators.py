"""Indicators on daily bars. Value i uses bars 0..i only, so nothing here can see the future."""
import numpy as np
from numba import njit


@njit(cache=True)
def sma(x, n):
    out = np.full(len(x), np.nan)
    total = 0.0
    for i in range(len(x)):
        total += x[i]
        if i >= n:
            total -= x[i - n]
        if i >= n - 1:
            out[i] = total / n
    return out


@njit(cache=True)
def _smooth(x, alpha, n):
    """Exponential smoothing seeded with the mean of the first n valid values."""
    out = np.full(len(x), np.nan)
    count, total, prev = 0, 0.0, np.nan
    for i in range(len(x)):
        if np.isnan(x[i]):
            continue
        count += 1
        if count < n:
            total += x[i]
        elif count == n:
            prev = (total + x[i]) / n
            out[i] = prev
        else:
            prev += alpha * (x[i] - prev)
            out[i] = prev
    return out


def ema(x, n):
    return _smooth(x, 2.0 / (n + 1), n)


def wilder(x, n):
    return _smooth(x, 1.0 / n, n)


@njit(cache=True)
def rolling(x, n, mode):
    """mode 0 = max, 1 = min, 2 = population standard deviation, 3 = mean absolute deviation."""
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        if mode == 0:
            out[i] = w.max()
        elif mode == 1:
            out[i] = w.min()
        elif mode == 2:
            out[i] = w.std()
        else:
            out[i] = np.abs(w - w.mean()).mean()
    return out


def highest(x, n):
    return rolling(x, n, 0)


def lowest(x, n):
    return rolling(x, n, 1)


def lag(x, n=1):
    out = np.full(len(x), np.nan)
    out[n:] = x[:-n]
    return out


def true_range(h, l, c):
    pc = lag(c)
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
    return tr


def atr(h, l, c, n=14):
    return wilder(true_range(h, l, c), n)


def rsi(c, n):
    d = np.diff(c, prepend=np.nan)
    up = wilder(np.where(np.isnan(d), np.nan, np.maximum(d, 0)), n)
    dn = wilder(np.where(np.isnan(d), np.nan, np.maximum(-d, 0)), n)
    total = up + dn
    return np.where(total > 0, 100 * up / np.where(total > 0, total, 1), np.where(np.isnan(total), np.nan, 50.0))


def adx(h, l, c, n=14):
    up, dn = h - lag(h), lag(l) - l
    plus = np.where(np.isnan(up), np.nan, np.where((up > dn) & (up > 0), up, 0.0))
    minus = np.where(np.isnan(dn), np.nan, np.where((dn > up) & (dn > 0), dn, 0.0))
    tr = true_range(h, l, c)
    tr[0] = np.nan
    a = wilder(tr, n)
    a = np.where(a > 0, a, np.nan)
    pdi, mdi = 100 * wilder(plus, n) / a, 100 * wilder(minus, n) / a
    s = pdi + mdi
    dx = np.where(s > 0, 100 * np.abs(pdi - mdi) / np.where(s > 0, s, 1), np.where(np.isnan(s), np.nan, 0.0))
    return wilder(dx, n), pdi, mdi


def stochastic(h, l, c, n, d):
    hi, lo = highest(h, n), lowest(l, n)
    span = hi - lo
    k = np.where(span > 0, 100 * (c - lo) / np.where(span > 0, span, 1), np.where(np.isnan(span), np.nan, 50.0))
    return k, _sma_nan(k, d)


def _sma_nan(x, n):
    first = int(np.argmax(~np.isnan(x))) if (~np.isnan(x)).any() else len(x)
    out = np.full(len(x), np.nan)
    if len(x) - first >= n:
        out[first:] = sma(x[first:], n)
    return out


@njit(cache=True)
def supertrend(h, l, c, a, mult):
    """+1 up-trend, -1 down-trend, 0 before enough data."""
    out = np.zeros(len(c))
    up = dn = np.nan
    d = 0
    for i in range(1, len(c)):
        if np.isnan(a[i]):
            continue
        mid = (h[i] + l[i]) / 2
        nu, nd = mid + mult * a[i], mid - mult * a[i]
        if d == 0:
            up, dn, d = nu, nd, 1
        else:
            up2 = nu if (nu < up or c[i - 1] > up) else up
            dn2 = nd if (nd > dn or c[i - 1] < dn) else dn
            if d == 1 and c[i] < dn2:
                d = -1
            elif d == -1 and c[i] > up2:
                d = 1
            up, dn = up2, dn2
        out[i] = d
    return out


@njit(cache=True)
def parabolic_sar(h, l, step=0.02, cap=0.2):
    """+1 when SAR is below price, -1 when above."""
    n = len(h)
    out = np.zeros(n)
    if n < 2:
        return out
    d, sar, ep, af = 1, l[0], h[0], step
    for i in range(1, n):
        sar += af * (ep - sar)
        if d == 1:
            sar = min(sar, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < sar:
                d, sar, ep, af = -1, ep, l[i], step
            elif h[i] > ep:
                ep, af = h[i], min(af + step, cap)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > sar:
                d, sar, ep, af = 1, ep, h[i], step
            elif l[i] < ep:
                ep, af = l[i], min(af + step, cap)
        out[i] = d
    return out


@njit(cache=True)
def aroon(h, l, n):
    osc = np.full(len(h), np.nan)
    for i in range(n, len(h)):
        hi, lo = i - n, i - n
        for j in range(i - n, i + 1):
            if h[j] >= h[hi]:
                hi = j
            if l[j] <= l[lo]:
                lo = j
        osc[i] = 100.0 * (hi - lo) / n
    return osc


def mfi(h, l, c, v, n=14):
    tp = (h + l + c) / 3
    d = np.diff(tp, prepend=tp[0])
    pos, neg = sma(np.where(d > 0, tp * v, 0.0), n), sma(np.where(d < 0, tp * v, 0.0), n)
    total = pos + neg
    total[:n] = np.nan  # the first bar has no prior close, so n changes need n + 1 bars
    return np.where(total > 0, 100 * pos / np.where(total > 0, total, 1), np.where(np.isnan(total), np.nan, 50.0))


def close_location(h, l, c):
    """-1 = closed on the low, +1 = closed on the high."""
    span = h - l
    return np.where(span > 0, (2 * c - h - l) / np.where(span > 0, span, 1), 0.0)


def cmf(h, l, c, v, n=20):
    vol = sma(v, n)
    return np.where(vol > 0, sma(close_location(h, l, c) * v, n) / np.where(vol > 0, vol, 1), 0.0)


def obv(c, v):
    return np.cumsum(np.sign(np.diff(c, prepend=c[0])) * v)


def candle_patterns(o, h, l, c):
    """Direction of each classic pattern on its completing bar: +1 bullish, -1 bearish, 0 none."""
    body, span = c - o, np.maximum(h - l, 1e-12)
    size = np.abs(body)
    upper, lower = h - np.maximum(o, c), np.minimum(o, c) - l
    o1, c1, h1, l1, b1 = lag(o), lag(c), lag(h), lag(l), lag(body)
    b2, o2, c2 = lag(body, 2), lag(o, 2), lag(c, 2)
    avg = lag(_sma_nan(size, 10))
    fall, rise = c1 < lag(c, 5), c1 > lag(c, 5)

    def pick(bull, bear):
        return np.where(bull, 1, np.where(bear, -1, 0)).astype(np.int8)

    return {
        "Engulfing": pick((b1 < 0) & (body > 0) & (o <= c1) & (c >= o1) & (size > np.abs(b1)),
                          (b1 > 0) & (body < 0) & (o >= c1) & (c <= o1) & (size > np.abs(b1))),
        "Hammer / shooting star": pick((lower >= 2 * size) & (upper <= 0.25 * span) & (size > 0.05 * span) & fall,
                                       (upper >= 2 * size) & (lower <= 0.25 * span) & (size > 0.05 * span) & rise),
        "Morning / evening star": pick((b2 < 0) & (np.abs(b2) > lag(avg)) & (np.abs(b1) < 0.5 * np.abs(b2)) & (c > (o2 + c2) / 2) & (body > 0),
                                       (b2 > 0) & (np.abs(b2) > lag(avg)) & (np.abs(b1) < 0.5 * np.abs(b2)) & (c < (o2 + c2) / 2) & (body < 0)),
        "Three soldiers / crows": pick((body > 0) & (b1 > 0) & (b2 > 0) & (c > c1) & (c1 > c2) & (size > 0.5 * span),
                                       (body < 0) & (b1 < 0) & (b2 < 0) & (c < c1) & (c1 < c2) & (size > 0.5 * span)),
        "Marubozu": pick((body > 0.9 * span) & (size > avg), (-body > 0.9 * span) & (size > avg)),
        "Outside bar": pick((h > h1) & (l < l1) & (c > h1), (h > h1) & (l < l1) & (c < l1)),
        "Doji reversal": pick((size <= 0.1 * span) & (h > l) & fall, (size <= 0.1 * span) & (h > l) & rise),
    }
