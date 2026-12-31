"""Early and after-hours trading of the 30 streamed names: what it costs, and whether it helps.

BOBBY's rule since 2026-12-31: every bot also trades early (4:00 to 9:30 New York) and late (16:00 to 20:00), and only when the
stock could really be traded. Prices are the consolidated ones. Two tests:
  candles  the 50 fast rules on 45m to 4h candles, with and without those hours, at costs measured by time of day
  nights   ten portfolios fixed with ChatGPT before the test: buy after the close, sell at the next open
Live, whole-market prices come 15 minutes late, and the one live exchange covers 8:00 to 17:00. So an order decided outside
8:00 to 17:00 fills 16 minutes later. It needs $20,000 traded in the five minutes from then, or it does not fill. Not modelled: stops, targets and the 45-minute and 1-hour bots' last exit of the day fill
whenever the stock trades at that price, without the $20,000 check. A stop gapped through when nothing could be sold fills at the candle's worst price, on purpose."""
import asyncio
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from multiprocessing import get_context

import numpy as np
import pandas as pd

from .. import config, data, falls, fast, market
from ..config import NY
from ..engine import LEVERAGED_BOOK, LONG_BOOK
from ..strategies import Bars
from . import costs

log = logging.getLogger("lab")
EARLY, LATE = -330 * 60, 630 * 60                       # 4:00 and 20:00, in seconds after 9:30
TIMES = [-325, -265, -205, -145, -88, -58, -28, -8, 391, 396, 406, 421, 451, 481, 541, 601]  # minutes after 9:30
SIZES = [45, 60, 120, 180, 240]
ENOUGH, LIMIT, IMPACT = 20000.0, .005, .0002


async def bars(folder):
    """One-minute bars from 4:00 to 20:00 for the whole test."""
    folder.mkdir(parents=True, exist_ok=True)
    gate, left = asyncio.Semaphore(5), [len(fast.SYMBOLS)]
    last = market.previous_session(datetime.now(NY).date())
    async with data.new_client(90) as client:
        async def one(s):
            path = folder / f"{s}.npz"
            if not path.exists():
                async with gate:
                    rows, start = [], datetime.now(NY) - timedelta(days=int(365.25 * config.YEARS))
                    async for body in fast._pages(client, f"{data._ALPACA}/{s}/bars", {"timeframe": "1Min", "start": start.isoformat(), "end": (market.hours(last)[1] + timedelta(hours=4)).isoformat(), "limit": 10000, "adjustment": "all", "feed": "sip"}):
                        rows += [(x["t"], x["o"], x["h"], x["l"], x["c"], x["v"]) for x in body.get("bars") or []]
                    a = np.array([r[1:] for r in rows], float)
                    await asyncio.to_thread(np.savez, path, t=fast._epoch([r[0] for r in rows]), **dict(zip("ohlcv", a.T)))
            left[0] -= 1
            log.info("EXT bars %s, %d left", s, left[0])
        await asyncio.gather(*(one(s) for s in fast.SYMBOLS))


async def spreads(root) -> pd.DataFrame:
    """Half the quoted gap in basis points, for the extended hours. The regular session comes from the cost study."""
    path = root / "extended_spreads.csv"
    if path.exists():
        return pd.read_csv(path)
    with np.load(root / "costs" / f"SPY.{fast.MINUTE_FILE}.npz") as z:
        days = costs.sessions(fast.session_seconds(z["t"])[0])
    days = sorted({*days[::2], days[-1]})
    rows, gate = [], asyncio.Semaphore(12)
    async with data.new_client(60) as client:
        async def one(s, d, m):
            a = datetime(d.year, d.month, d.day, 9, 30, tzinfo=NY) + timedelta(minutes=m)
            async with gate:
                body = await anext(fast._pages(client, f"{data._ALPACA}/{s}/quotes", {"start": a.isoformat(), "end": (a + timedelta(minutes=2)).isoformat(), "limit": 2000, "feed": "sip"}))
            q = body.get("quotes") or []
            rows.append((s, d.isoformat(), m, costs.half_spread(q, a.timestamp(), a.timestamp() + 120) if q else np.nan, len(q)))
        await asyncio.gather(*(one(s, d, m) for s in fast.SYMBOLS for d in days for m in TIMES))
    df = pd.DataFrame(rows, columns=["ticker", "day", "minute", "half_bp", "quotes"])
    df.to_csv(path, index=False)
    return df


def cost_table(root) -> dict:
    """{symbol: (minutes after 9:30, cost per side)}: the average half gap at each time of day, plus a little impact. Where a
    stock had no quote, the worst of its other times is used."""
    q = pd.concat([pd.read_csv(root / "costs" / "spreads.csv"), pd.read_csv(root / "extended_spreads.csv")])
    out = {}
    for s, g in q.groupby("ticker"):
        m = g.groupby("minute").half_bp.mean().sort_index()
        m = m.fillna(m.max())
        out[s] = m.index.to_numpy(float), m.to_numpy() / 1e4 + IMPACT
    return out


def cost_at(table, sec) -> np.ndarray:
    """The nearest measured time on the same side of the open and of the close."""
    at, cost = table
    part = lambda x: np.where(x < 0, 0, np.where(x < 390, 1, 2))
    far = np.abs(np.asarray(sec)[:, None] / 60 - at) + 1e5 * (part(np.asarray(sec) / 60)[:, None] != part(at))
    return cost[far.argmin(1)]


def orders(raw, start) -> tuple:
    """For orders wanted at `start` (epoch seconds): fill price, whether it can fill, whether that is in regular hours, and the
    second of the day it fills at. Regular hours fill at once. Otherwise the order waits until $20,000 has traded in at most
    five minutes, so it is known by then, and fills at the open of the next minute with a trade."""
    day, sec = fast.session_seconds(start)
    shut = fast.closing_second(day)
    regular = (sec >= 0) & (sec < shut)
    live = (sec >= -90 * 60) & (sec < shut + 3600)        # the live exchange is open: 8:00 to one hour after the close
    at = start + np.where(live, 0, 16 * 60)
    n, money = len(raw["t"]), np.append(0, np.cumsum(raw["c"] * raw["v"]))
    i = np.searchsorted(raw["t"], at)
    enough = np.searchsorted(money, money[i] + ENOUGH)      # money[k] is known once minute k-1 is over
    k = np.where(regular, i, np.maximum(enough, i + 1))
    inside = np.minimum(k, n - 1)
    ok = (k < n) & (raw["t"][inside] <= at + 300) & (sec >= EARLY) & (sec < LATE)
    return raw["o"][inside], ok, regular, sec + raw["t"][inside] - start


def sec_of(t):
    return fast.session_seconds(t)[1]


def after_fill(raw, b, when, late) -> tuple:
    """High and low of each candle from the fill on, and before it, where the fill came later than the candle's start."""
    h, l = b["h"].copy(), b["l"].copy()
    h_pre, l_pre = np.full(len(h), -np.inf), np.full(len(h), np.inf)
    ends = np.append(b["t"][1:], np.inf)
    for k in np.flatnonzero(late):
        a, i, j = np.searchsorted(raw["t"], b["t"][k]), np.searchsorted(raw["t"], when[k]), np.searchsorted(raw["t"], ends[k])
        if j > i:
            h[k], l[k] = raw["h"][i:j].max(), raw["l"][i:j].min()
        if i > a:
            h_pre[k], l_pre[k] = raw["h"][a:i].max(), raw["l"][a:i].min()
    return h, l, h_pre, l_pre


def regular_only(raw) -> dict:
    day, sec = fast.session_seconds(raw["t"])
    keep = (sec >= 0) & (sec < fast.closing_second(day))
    return {k: x[keep] for k, x in raw.items()}


def test_symbol(job) -> list:
    symbol, folder, table = job
    with np.load(folder / f"{symbol}.npz") as z:
        whole = {k: z[k].astype(np.float64) for k in z.files}
    with np.load(folder / "SPY.npz") as z:
        s = regular_only({k: z[k].astype(np.float64) for k in ("t", "o", "c")})
    sday, _ = fast.session_seconds(s["t"])
    ends = np.append(np.flatnonzero(np.diff(sday)), len(sday) - 1)
    spy = sday[ends] + 719163, s["c"][ends]
    day, sec = fast.session_seconds(whole["t"])
    sessions = np.isin(day, sday)                          # holidays have stray prints
    whole = {k: x[sessions & (sec >= EARLY) & (sec < LATE)] for k, x in whole.items()}
    rows, tm, begins = [], fast.terms(symbol), {}
    for hours, raw in (("regular", regular_only(whole)), ("extended", whole)):
        for m in SIZES:
            size = 60 * m
            b = fast.resample(raw, size)
            day, sec = fast.session_seconds(b["t"])
            days = np.unique(day)
            year = datetime.fromtimestamp(float(b["t"][-1]), NY).year
            cut = datetime(year, 1, 1).toordinal() - 719163
            if len(days) < 250:
                cut = days[int(len(days) * .75)]
            begin = np.maximum(b["t"], b["t"] - sec + EARLY)  # the first early candle starts before trading does
            fills, ok, regular, when = orders(raw, begin)
            stop = np.append(b["t"][1:], b["t"][-1] + size)
            ok &= begin - sec_of(begin) + when < np.minimum(b["t"] + size, stop)
            o = np.where(ok, fills, b["o"])
            h, l = np.maximum(b["h"], o), np.minimum(b["l"], o)
            h_new, l_new, h_pre, l_pre = after_fill(raw, b, begin - sec_of(begin) + when, ok & ~regular)
            ends = np.minimum(sec + size, np.append(np.where(day[1:] == day[:-1], sec[1:], LATE), LATE)) - 60
            if hours == "regular":
                ends = np.minimum(ends, fast.closing_second(day) - 60)
            # the dearer of the fill's time and the candle's last minute, because a stop or target may fill late in the candle
            cost = np.maximum(np.maximum(cost_at(table, np.where(ok, when, sec)), cost_at(table, ends)), tm.cost)
            slip, limit = np.full(len(cost), max(tm.slip, IMPACT)), np.where(regular, np.inf, LIMIT)
            if hours == "regular":
                begins[m] = b["t"][min(fast.WARMUP, len(b["t"]) - 1)]
            warm = int(np.searchsorted(b["t"], begins[m]))    # both versions start trading on the same day
            x = Bars(*(b[k] for k in "ohlcv"))
            atr = x.atr()
            for rule in fast.RULES:
                with np.errstate(all="ignore"):
                    signals = rule.rule(x)
                for book in (LONG_BOOK, LEVERAGED_BOOK):
                    lev = fast.exposure(book, symbol, size)
                    r, eq = fast._curve(day, o, h, l, b["c"], b["v"], ok, limit, h_new, l_new, h_pre, l_pre, b["o"], atr, *signals, rule.stop_atr, rule.target_atr, rule.max_hold, lev[1], lev[-1], cost, slip, tm.maint_long, tm.maint_short, cut, size >= fast.HOLD, warm)
                    j = falls.judge(np.append(days[0] - 1, days) + 719163, np.append(1.0, eq), spy)
                    rows.append((symbol, m, book, rule.id, hours, len(days), *r[0], *r[1], j["pnl"], j["spy_pnl"], j["worst"], j["hold"], j["early"]))
    return rows


COLUMNS = ["ticker", "minutes", "book", "strategy", "hours", "days"] + [f"{w}_{k}" for w in ("prior", "recent") for k in ("ret", "sharpe", "mdd", "trades", "wins")] + ["pnl", "spy_pnl", "worst", "hold", "early"]


NIGHTS = [("premium", at, 0.0) for at in (390, 600)] + [(kind, at, x) for kind in ("continue", "reverse") for at in (420, 600) for x in (.02, .05)]


def nights(folder, tables) -> tuple:
    """{configuration: daily returns of 30 equal sleeves}. Each sleeve buys once an evening at most and sells at the next open."""
    out, trades, held = {}, {}, {}
    for s in fast.SYMBOLS:
        with np.load(folder / f"{s}.npz") as z:
            raw = {k: z[k].astype(np.float64) for k in z.files}
        day, sec = fast.session_seconds(raw["t"])
        base = raw["t"] - sec                               # 9:30 of each bar's day
        reg = (sec >= 0) & (sec < fast.closing_second(day))
        d, first = np.unique(day[reg], return_index=True)
        at = np.flatnonzero(reg)
        last = at[np.append(first[1:], len(at)) - 1]
        first = at[first]
        half = np.isin(d, [x.toordinal() - 719163 for x in market.HALF_DAYS])
        close, opens, start = raw["c"][last], raw["o"][first], base[first]
        held[s] = pd.Series(close, d)
        for name in NIGHTS:
            kind, m, x = name
            t = start[:-1] + 60 * m
            i = np.searchsorted(raw["t"], t, "left") - 1    # last finished minute
            seen = (raw["t"][i] >= t - 120) if m > 390 else np.ones(len(i), bool)
            price = raw["c"][i]
            move = price / close[:-1] - 1
            want = seen & ~half[:-1] & (np.ones(len(i), bool) if kind == "premium" else move >= x if kind == "continue" else move <= -x)
            fill, can, _, when = orders(raw, t)
            ok = want & can & (fill <= price * (1 + LIMIT))
            buy = fill * (1 + cost_at(tables[s], when))
            sell = opens[1:] * (1 - cost_at(tables[s], np.zeros(1))[0])
            out.setdefault(name, {})[s] = pd.Series(np.where(ok, sell / buy, 1.0), d[1:])
            trades[name] = trades.get(name, pd.Series(dtype=float)).add(pd.Series(ok.astype(int), d[1:]), fill_value=0)
    return out, trades, held


def show_nights(folder, tables):
    out, trades, held = nights(folder, tables)
    hold = pd.DataFrame(held).sort_index()
    spy = hold.SPY
    grow = (hold / hold.bfill().iloc[0]).fillna(1.0).mean(axis=1)
    year = pd.Series([datetime.fromordinal(int(x) + 719163).year for x in hold.index], hold.index)
    for name, x in out.items():
        eq = pd.DataFrame(x).reindex(hold.index).fillna(1.0).cumprod().mean(axis=1)
        n, res = trades[name], {}
        for label, on in (("all", year > 0), ("2020-23", (year >= 2020) & (year <= 2023)), ("2024-26", year >= 2024)):
            k = np.flatnonzero(on.to_numpy())
            if not len(k):
                continue
            a = max(k[0] - 1, 0)
            r = eq.iloc[a:k[-1] + 1].pct_change().dropna()
            res[label] = {"pnl": round(1000 * float(eq.iloc[k[-1]] / eq.iloc[a] - 1), 1), "spy": round(1000 * float(spy.iloc[k[-1]] / spy.iloc[a] - 1), 1), "hold30": round(1000 * float(grow.iloc[k[-1]] / grow.iloc[a] - 1), 1),
                          "sharpe": round(float(r.mean() / r.std() * 252 ** .5), 2) if r.std() > 0 else 0.0, "drop": round(float((1 - eq.iloc[a:k[-1] + 1] / eq.iloc[a:k[-1] + 1].cummax()).max()), 3), "trades": int(n[n.index.isin(hold.index[k])].sum())}
        j = falls.judge(hold.index.to_numpy() + 719163, eq.to_numpy(), (spy.index.to_numpy() + 719163, spy.to_numpy()))
        log.info("EXT night %s", json.dumps({"rule": "-".join(map(str, name)), "hold": j["hold"]} | res))


def thin(root, folder):
    """How often each stock could have been bought, by hour, over the last year."""
    for s in fast.SYMBOLS:
        with np.load(folder / f"{s}.npz") as z:
            raw = {k: z[k].astype(np.float64) for k in z.files}
        day, _ = fast.session_seconds(raw["t"])
        d = np.unique(day)[-250:]
        zero = {int(x): t for x, t in zip(day, raw["t"] - fast.session_seconds(raw["t"])[1])}
        row = {}
        for m in TIMES:
            t = np.array([zero[int(x)] for x in d]) + 60 * m
            i, j = np.searchsorted(raw["t"], t), np.searchsorted(raw["t"], t + 300)
            money = np.append(0, np.cumsum(raw["c"] * raw["v"]))
            row[m] = round(float((money[j] - money[i] >= ENOUGH).mean()), 2)
        log.info("EXT tradable %s %s", s, json.dumps(row))


async def study(root):
    folder = root / "extended"
    if not (root / "costs" / "spreads.csv").exists():
        await costs.minutes(root / "costs")
        await costs.spreads(root / "costs")
    q = await spreads(root)
    log.info("EXT spread by minute %s", json.dumps(q.groupby("minute").half_bp.agg(["median", "mean"]).round(1).T.to_dict()))
    for s, g in q.groupby("ticker"):
        log.info("EXT spread %s %s", s, json.dumps({int(m): None if np.isnan(x) else round(float(x), 1) for m, x in g.groupby("minute").half_bp.mean().items()}))
    await bars(folder)
    tables = cost_table(root)
    await asyncio.to_thread(thin, root, folder)
    await asyncio.to_thread(show_nights, folder, tables)
    with ProcessPoolExecutor(4, get_context("spawn")) as pool:
        rows = [r for part in await asyncio.to_thread(lambda: list(pool.map(test_symbol, [(s, folder, tables[s]) for s in fast.SYMBOLS]))) for r in part]
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.to_csv(root / "extended.csv.gz", index=False)
    df["both"] = (df.prior_ret > 0) & (df.recent_ret > 0) & (df.prior_trades >= 10) & (df.recent_trades >= 5)
    df["beats"] = df.pnl > df.spy_pnl
    for (h, m, k), g in df.groupby(["hours", "minutes", "book"]):
        log.info("EXT candles %s", json.dumps({"hours": h, "minutes": int(m), "book": k, "tested": len(g), "profit": int((g.pnl > 0).sum()), "both": int(g.both.sum()), "beats_spy": int((g.both & g.beats).sum()), "on_hold": int((g.both & g.hold).sum()), "median": round(float(g.pnl.median()), 1), "trades": int((g.prior_trades + g.recent_trades).median())}))
    w = df.pivot_table(index=["ticker", "minutes", "book", "strategy"], columns="hours", values="pnl")
    log.info("EXT better with the longer day: %d of %d, median change $%.0f", int((w.extended > w.regular).sum()), len(w), float((w.extended - w.regular).median()))
    keep = df[(df.hours == "extended") & df.both]
    lines = ["|".join(map(str, (r.ticker, r.minutes, r.book, r.strategy, r.pnl, w.regular[r.ticker, r.minutes, r.book, r.strategy], r.spy_pnl, r.worst, int(r.hold), int(r.early), int(r.prior_trades + r.recent_trades)))) for r in keep.itertuples()]
    for i in range(0, len(lines), 150):
        log.info("EXTBOT %s", ";".join(lines[i:i + 150]))
        await asyncio.sleep(.1)
