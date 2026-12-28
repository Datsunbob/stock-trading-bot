"""Exchange hours and candle reading."""
from datetime import date, datetime, time, timedelta

import numpy as np

from . import indicators as ta
from .config import NY

# nyse.com/markets/hours-calendars. Add a year here before it starts; is_session refuses to guess.
HOLIDAYS = {date(*map(int, d.split("-"))) for d in """
    2026-01-01 2026-01-19 2026-02-16 2026-04-03 2026-05-25 2026-06-19 2026-07-03 2026-09-07 2026-11-26 2026-12-25
    2027-01-01 2027-01-18 2027-02-15 2027-03-26 2027-05-31 2027-06-18 2027-07-05 2027-09-06 2027-11-25 2027-12-24
    2028-01-17 2028-02-21 2028-04-14 2028-05-29 2028-06-19 2028-07-04 2028-09-04 2028-11-23 2028-12-25""".split()}
HALF_DAYS = {date(2019, 7, 3), date(2019, 11, 29), date(2019, 12, 24), date(2020, 11, 27), date(2020, 12, 24), date(2021, 11, 26), date(2022, 11, 25), date(2023, 7, 3), date(2023, 11, 24), date(2024, 7, 3), date(2024, 11, 29), date(2024, 12, 24),
             date(2025, 7, 3), date(2025, 11, 28), date(2025, 12, 24), date(2026, 11, 27), date(2026, 12, 24), date(2027, 11, 26), date(2028, 7, 3), date(2028, 11, 24)}
TIERS = {"1m": 1, "2m": 2, "3m": 3, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "45m": 45, "1h": 60, "2h": 120, "3h": 180, "4h": 240, "1D": 0, "1W": 0}


def is_session(d: date) -> bool:
    if not 2026 <= d.year <= 2028:
        raise ValueError(f"No exchange calendar for {d.year}")
    return d.weekday() < 5 and d not in HOLIDAYS


def hours(d: date) -> tuple[datetime, datetime]:
    return datetime.combine(d, time(9, 30), NY), datetime.combine(d, time(13 if d in HALF_DAYS else 16), NY)


def in_session(ts: float) -> bool:
    d = datetime.fromtimestamp(ts, NY)
    return is_session(d.date()) and hours(d.date())[0] <= d < hours(d.date())[1]


def next_open(now: datetime) -> datetime:
    d = now.date()
    while not is_session(d) or hours(d)[0] <= now:
        d += timedelta(days=1)
    return hours(d)[0]


def as_int(d: date) -> int:
    return d.year * 10000 + d.month * 100 + d.day


def previous_session(d: date) -> date:
    d -= timedelta(days=1)
    while not is_session(d):
        d -= timedelta(days=1)
    return d


def group_bars(b: dict, tier: str) -> dict:
    """Combine one-minute bars, or daily bars for 1W, into bigger candles. Times are candle starts."""
    if tier == "1W":
        days = [datetime.strptime(str(int(x)), "%Y%m%d") for x in b["date"]]
        key = np.array([(d - timedelta(days=d.weekday())).toordinal() for d in days])
    else:
        t = [datetime.fromtimestamp(x, NY) for x in b["date"]]
        key = np.array([d.toordinal() * 1440 + 570 + (d.hour * 60 + d.minute - 570) // TIERS[tier] * TIERS[tier] for d in t])
    edge = np.flatnonzero(np.diff(key, prepend=-1))
    last = np.append(edge[1:], len(key)) - 1
    starts = b["date"][edge]
    if tier != "1W":  # a quiet first minute must not shift the candle's label
        starts = np.array([datetime.combine(t[i].date(), time(0), NY).timestamp() + 60 * (key[i] % 1440) for i in edge])
    return {"date": starts, "o": b["o"][edge], "h": np.maximum.reduceat(b["h"], edge), "l": np.minimum.reduceat(b["l"], edge),
            "c": b["c"][last], "v": np.add.reduceat(b["v"], edge)}


def read_candles(b: dict) -> dict:
    """Plain-language reading of the most recent finished candles."""
    n = len(b["c"])
    if n < 25:
        return {"bias": 0, "text": "Not enough candles to read yet.", "marks": []}
    o, h, l, c, v = (b[k] for k in "ohlcv")
    marks = []
    with np.errstate(invalid="ignore"):
        for name, p in ta.candle_patterns(o, h, l, c).items():
            marks += [{"i": int(i), "name": name, "side": int(p[i])} for i in np.flatnonzero(p[-60:]) + max(n - 60, 0)]
    marks.sort(key=lambda m: m["i"])
    fast, slow, rsi, atr = ta.ema(c, 8)[-1], ta.ema(c, 21)[-1], ta.rsi(c, 14)[-1], ta.atr(h, l, c)[-1]
    trend = 0 if abs(fast - slow) <= 0.1 * atr else 1 if fast > slow else -1
    base = v[-21:-1].mean()
    rel = v[-1] / base if base > 0 else 1
    recent = [m for m in marks if m["i"] >= n - 3]
    bias = float(np.clip(0.4 * trend + 0.3 * sum(m["side"] for m in recent[-2:]) + 0.3 * np.clip((rsi - 50) / 25, -1, 1), -1, 1))
    words = [{1: "Uptrend: the 8-candle average is above the 21.", -1: "Downtrend: the 8-candle average is below the 21.", 0: "Sideways: the averages are together."}[trend]]
    if recent:
        m = recent[-1]
        words.append(f"{m['name']} {['just now', 'one candle ago', 'two candles ago'][n - 1 - m['i']]}, usually {'bullish' if m['side'] > 0 else 'bearish'}.")
    words.append(f"RSI is {rsi:.0f}{', overbought' if rsi > 70 else ', oversold' if rsi < 30 else ''}, and volume is {rel:.1f}x normal.")
    return {"bias": round(bias, 2), "text": " ".join(words), "marks": marks[-5:], "rsi": round(float(rsi), 1), "atr": float(atr)}
