"""Fixes for known faults in daily price history, found by checking every instrument."""
import numpy as np

from . import indicators as ta

# Shares of a blank-check company before the real business merged into it.
REAL_START = {"LUNR": 20230214, "OKLO": 20240510, "QBTS": 20220808, "RGTI": 20220302, "SMR": 20220503, "USAR": 20250314}
# The NYSE opening auction failed and many opening trades were cancelled afterwards.
FAILED_OPEN = 20230124


def from_real_start(ticker: str, b: dict) -> dict:
    return {k: x[b["date"] >= REAL_START[ticker]] for k, x in b.items()} if ticker in REAL_START else b


def suspicious_wicks(b: dict):
    """Highs and lows far outside anything recent that the close did not confirm. Returns the bars and the usual range."""
    o, h, l, c = (b[k] for k in "ohlc")
    usual = ta.lag(np.array([np.median(x) for x in np.lib.stride_tricks.sliding_window_view(np.r_[np.full(19, np.nan), ta.true_range(h, l, c)], 20)]))
    limit = np.maximum(0.08 * c, 3.5 * usual)
    top, bottom = np.maximum(o, c), np.minimum(o, c)
    return (h - top > limit), (bottom - l > limit), usual


def repair(data: dict, open_ratio: dict) -> tuple[dict, list]:
    """Returns repaired history and a list of what changed.

    The day's open becomes the average price of the first five minutes. A single opening print can be wrong, and
    nobody can both read it and trade at it."""
    out, log, wicks = {}, [], {}
    for t, b in data.items():
        b = {k: x.copy() for k, x in b.items()}
        known = open_ratio.get(t, {})
        k = np.array([known.get(int(d), 1.0) for d in b["date"]])
        b["o"] = np.clip(b["o"] * k, b["l"], b["h"])
        out[t] = b
        if len(b["c"]) > 40:
            wicks[t] = suspicious_wicks(b)
    crowd = {}
    for t, (up, dn, _) in wicks.items():
        for d in out[t]["date"][up | dn]:
            crowd[int(d)] = crowd.get(int(d), 0) + 1
    for t, (up, dn, usual) in wicks.items():
        b = out[t]
        gap = np.abs(b["o"] / ta.lag(b["c"]) - 1)
        wick = np.maximum(b["h"] / np.maximum(b["o"], b["c"]), np.minimum(b["o"], b["c"]) / b["l"]) - 1
        for i in np.flatnonzero((b["date"] == FAILED_OPEN) & ((gap > 0.04) | (wick > 0.04))):
            b["o"][i] = b["h"][i] = b["l"][i] = b["c"][i]
            log.append([t, FAILED_OPEN, "NYSE opening failure: only the close is kept"])
        for i in np.flatnonzero(up | dn):
            d = int(b["date"][i])
            if d == FAILED_OPEN or crowd[d] > 0.05 * len(wicks):  # many names at once is a real market move
                continue
            if up[i]:
                b["h"][i] = max(b["o"][i], b["c"][i]) + usual[i]
            if dn[i]:
                b["l"][i] = min(b["o"][i], b["c"][i]) - usual[i]
            log.append([t, d, "high or low far from any other price"])
    return out, log
