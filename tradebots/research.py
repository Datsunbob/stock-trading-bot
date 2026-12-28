"""Backtest every strategy on every instrument, then pick winners.

A winner has to do well in the years before this one, do well again this year (which played no part
in the first check), and score well on next-year prospects.
"""
import csv
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .engine import LEVERAGED_BOOK, LONG_BOOK, STATS, replay, sessions_in, simulate, terms_for, window_stats
from .strategies import BY_ID, STRATEGIES, Bars

log = logging.getLogger("research")
WINDOWS = ("full", "prior", "recent")
SEED = 20261227
VERSION = 7  # raise when rules, costs or checks change, so the service runs everything again


def _date(yyyymmdd):
    return datetime.strptime(str(int(yyyymmdd)), "%Y%m%d")


def choose_universe(data: dict, meta: list[dict], size: int) -> pd.DataFrame:
    """Rank candidates on dollars traded and daily range, the two things a day trader needs."""
    rows = []
    newest = max(_date(b["date"][-1]) for b in data.values())
    for m in meta:
        b = data.get(m["ticker"])
        if b is None or len(b["c"]) < 300 or (newest - _date(b["date"][-1])).days > 7:
            continue
        c, w = b["c"], slice(-60, None)
        rows.append(m | {"price": c[-1], "dollar_volume": float(np.median(c[w] * b["v"][w])),
                         "range_pct": float(np.median((b["h"][w] - b["l"][w]) / c[w]) * 100), "bars": len(c)})
    df = pd.DataFrame(rows)
    df = df[(df.price >= 2) & (df.dollar_volume >= 5e6)].copy()
    df["daytrade_score"] = 100 * (0.6 * df.dollar_volume.rank(pct=True) + 0.4 * df.range_pct.rank(pct=True))
    return df.sort_values("daytrade_score", ascending=False).head(size).reset_index(drop=True)


def periods(dates: np.ndarray, years: int):
    """Index of the first tested session and of the first 'recent' session. Recent starts on 1 January of
    this year, or of last year while this year has under 120 sessions."""
    last = int(dates[-1])
    year = last // 10000
    if (dates >= year * 10000).sum() < 120:
        year -= 1
    first = int(np.searchsorted(dates, last - years * 10000, "right"))
    return max(first, min(210, len(dates) // 3)), int(np.searchsorted(dates, year * 10000))


def shuffled(b: dict, edges: tuple, rng) -> dict:
    """The same overnight and daytime moves in random order. Drift and volatility survive in every block,
    while anything a rule could learn from the past, including the opening gap, is destroyed."""
    pc = np.concatenate([[b["o"][0]], b["c"][:-1]])
    blocks = [np.arange(x, y) for x, y in zip((0, *edges), (*edges, len(pc)))]
    night, day = (np.concatenate([rng.permutation(k) for k in blocks]) for _ in range(2))
    gap, body = (b["o"] / pc)[night], {k: (b[k] / b["o"])[day] for k in "hlc"}
    close = b["o"][0] * np.cumprod(gap * body["c"])
    o = np.concatenate([[b["o"][0]], close[:-1]]) * gap
    return {"date": b["date"], "v": b["v"][day], "o": o} | {k: body[k] * o for k in "hlc"}


def index_return(spy: dict, start: int, end: int) -> tuple:
    """Return and worst drop of buying and holding the S&P 500 fund, dividends included, from the close of one date to another."""
    a, z = np.searchsorted(spy["date"], start, "right") - 1, np.searchsorted(spy["date"], end, "right")
    c = spy["c"][max(a, 0):z]
    return (float(c[-1] / c[0] - 1), float((1 - c / np.maximum.accumulate(c)).max())) if len(c) else (np.nan, np.nan)


def terms_at(group: str, b: dict, first: int):
    """Trading costs from what was known just before the test starts, so later years cannot leak in."""
    w = slice(max(0, first - 60), first)
    return terms_for(group, float(np.median(b["c"][w] * b["v"][w])), float(b["c"][first - 1]))


def _test_one(job):
    ticker, group, b, years, seed, spy = job
    first, cut = periods(b["date"], years)
    cut = max(cut, first)  # a stock listed this year has no prior window and cannot pass
    if seed is not None:
        b = shuffled(b, (first, max(first, cut)), np.random.default_rng(seed))
    bars = Bars(*(b[k] for k in "ohlcv"))
    terms = terms_at(group, job[2], first)
    n, rows = len(bars), []
    year_of = (b["date"] // 10000).astype(int)
    edges = [(max(first, int(np.argmax(year_of == y))), int(n - np.argmax(year_of[::-1] == y))) for y in np.unique(year_of[first:])]
    for book in (LONG_BOOK, LEVERAGED_BOOK):
        for s in STRATEGIES:
            eq, _, done, still = simulate(s, book, bars, terms, first)
            st = [window_stats(eq, done, still, *w) for w in ((first, n), (first, cut), (cut, n))]
            good = [eq[z - 1] > eq[a - 1] for a, z in edges if z - a >= 40]
            rows.append(np.concatenate([*st, [np.mean(good) if good else 0.0, cut - first, n - first]]))
    hold = [b["c"][z - 1] / b["c"][a - 1] - 1 if z > a else np.nan for a, z in ((first, n), (first, cut), (cut, n))]
    days = b["date"]
    index = [index_return(spy, days[a - 1], days[z - 1]) if z > a else (np.nan, np.nan) for a, z in ((first, n), (first, cut), (cut, n))]
    return ticker, np.array(rows), hold, index


COLUMNS = [f"{w}_{s}" for w in WINDOWS for s in STATS] + ["years_up", "prior_days", "days"]


def backtest(universe: pd.DataFrame, data: dict, seed=None, workers=None) -> pd.DataFrame:
    jobs = [(r.ticker, r.group, data[r.ticker], config.YEARS, seed, {k: data["SPY"][k] for k in ("date", "c")}) for r in universe.itertuples()]
    ids = [(b, s.id) for b in (LONG_BOOK, LEVERAGED_BOOK) for s in STRATEGIES]
    frames = []
    with ProcessPoolExecutor(workers or min(os.cpu_count() or 1, 8), get_context("spawn")) as pool:
        for ticker, rows, hold, index in pool.map(_test_one, jobs, chunksize=4):
            df = pd.DataFrame(rows, columns=COLUMNS)
            df.insert(0, "strategy", [i[1] for i in ids])
            df.insert(0, "book", [i[0] for i in ids])
            df.insert(0, "ticker", ticker)
            df["hold_full"], df["hold_prior"], df["hold_recent"] = hold
            for w, (ret, drop) in zip(WINDOWS, index):
                df[f"spy_{w}"], df[f"spy_{w}_mdd"] = ret, drop
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["risk"] = risk_factor(df)
    df["passed"] = passes(df)
    df["beats_spy"] = beats_index(df)
    return df


def risk_factor(df) -> pd.Series:
    """1 (calm) to 10 (can lose most of the money). Fixed scale, so a score means the same every run."""
    x = (0.45 * (df.full_mdd / 0.7).clip(0, 1) + 0.25 * (df.full_vol / 0.9).clip(0, 1)
         + 0.20 * (-df.full_worst / 0.25).clip(0, 1) + 0.10 * (df.full_liq / 3).clip(0, 1))
    return (1 + 9 * x).round(1)


def profitable(df) -> pd.Series:
    """Made money before this year and this year. Five trades in each period keeps one-off flukes out."""
    return (df.prior_days >= 252) & (df.prior_ret > 0) & (df.recent_ret > 0) & (df.prior_trades >= 5) & (df.recent_trades >= 5)


def beats_index(df) -> pd.Series:
    """BOBBY's mark: ahead of holding the S&P 500 over the same dates, both before this year and this year."""
    return profitable(df) & (df.prior_ret > df.spy_prior) & (df.recent_ret > df.spy_recent)


def passes_prior(df) -> pd.Series:
    return ((df.prior_days >= 252) & (df.prior_ret > 0) & (df.prior_sharpe >= 0.7) & (df.prior_trades >= 30)
            & (df.prior_ret_ex_best > 0) & (df.prior_mdd <= 0.5) & (df.prior_liq == 0))


def passes(df) -> pd.Series:
    """The backtest checks. 'recent' is this calendar year, 'prior' the years before it."""
    return (passes_prior(df) & (df.recent_ret > 0) & (df.recent_sharpe >= 0.7) & (df.recent_trades >= 5)
            & (df.recent_ret_ex_best > 0) & (df.full_mdd <= 0.5) & (df.full_liq == 0))


def load_outlook() -> pd.DataFrame | None:
    """Scores from the market research, if the file is there. A blank score means unknown."""
    path = config.DATA_DIR / "ticker_research.csv"
    if not path.exists():
        path = Path(__file__).parent.parent / "outlook" / "ticker_research.csv"
    if not path.exists():
        return None
    with open(path, newline="") as f:
        rows = [{"ticker": r["ticker"].strip().upper(), **{k: _num(r.get(k)) for k in ("daytrade_score", "outlook_2027_score")},
                 "weight": 0.125 if r.get("confidence") == "low" else 0.25}
                for r in csv.DictReader(f) if r.get("ticker")]
    return pd.DataFrame(rows).drop_duplicates("ticker").set_index("ticker") if rows else None


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def add_prospects(df: pd.DataFrame, data: dict) -> pd.DataFrame:
    """0-100 estimate of how likely an edge is to carry on. It is a filter, not a forecast."""
    df = df.copy()
    both = (df.prior_ret > 0) & (df.recent_ret > 0)
    breadth = both.groupby([df.book, df.strategy]).transform("mean")
    # Sharpe pulled toward zero as if we had also seen six years of nothing.
    years = df.days / 252
    shrunk = df.full_sharpe * years / (years + 6)
    trend = df.ticker.map({t: _trend_score(b["c"]) for t, b in data.items()})
    trend = np.where(df.book == LONG_BOOK, trend, 0.5)
    df["breadth"] = breadth
    base = (0.35 * breadth.groupby(df.book).rank(pct=True) + 0.35 * (shrunk / 0.8).clip(0, 1) + 0.2 * df.years_up + 0.1 * trend) * 100
    outlook = load_outlook()
    if outlook is not None:
        view = np.where(df.book == LONG_BOOK, df.ticker.map(outlook.outlook_2027_score), df.ticker.map(outlook.daytrade_score))
        df["outlook"] = view
        weight = df.ticker.map(outlook.weight)  # low-confidence views, often from one source, count half
        base = np.where(np.isnan(view), base, (1 - weight) * base + weight * view)
    else:
        df["outlook"] = np.nan
    df["prospects"] = np.round(base, 1)
    df["score"] = np.round(100 * (0.35 * df.groupby("book").full_ret.rank(pct=True) + 0.15 * df.groupby("book").recent_sharpe.rank(pct=True)
                                  + 0.15 * (1 - df.risk / 10)) + 0.35 * df.prospects, 1)
    df["winner"] = df.passed & (df.prospects >= 60)
    df["pnl_rank"] = df.groupby("book").full_ret.rank(ascending=False, method="first").astype(int)
    return df


def _trend_score(c):
    if len(c) < 200:
        return 0.5
    return float(np.mean([c[-1] > c[-200:].mean(), c[-1] > c[-50:].mean(), c[-1] > c[-126]]))


def confirm_on_five_minutes(df: pd.DataFrame, data: dict, groups: dict, five: dict) -> pd.DataFrame:
    """Replay day-trade winners on 5-minute bars. One keeps its place only if it still makes money both before
    and during this year. Swing trades enter once and are held, so they are left as they are."""
    df = df.copy()
    df["five_ret"], df["five_recent"], df["confirmed"] = np.nan, np.nan, ~df.strategy.str.startswith("D")
    for t, part in df[df.winner & df.strategy.str.startswith("D")].groupby("ticker"):
        if t not in five or not len(five[t]["date"]):
            continue
        b = data[t]
        bars, n = Bars(*(b[k] for k in "ohlcv")), len(b["c"])
        first, cut = periods(b["date"], config.YEARS)
        a, z = sessions_in(five[t], b["date"])
        if np.mean((z > a)[first:cut]) < 0.97 or np.mean((z > a)[cut:]) < 0.97:
            continue  # too many missing sessions to confirm anything
        for r in part.itertuples():
            eq, _, done, still = replay(BY_ID[r.strategy], r.book, bars, terms_at(groups[t], b, first), first, b["date"], five[t])
            prior, recent = window_stats(eq, done, still, first, cut), window_stats(eq, done, still, cut, n)
            df.loc[r.Index, ["five_ret", "five_recent"]] = eq[n - 1] / eq[first - 1] - 1, recent[0]
            df.loc[r.Index, "confirmed"] = bool(min(prior[1], recent[1]) >= 0.5 and min(prior[0], recent[0]) > 0)
    return df


def pick_bots(df: pd.DataFrame) -> pd.DataFrame:
    """Every pair that made money both before this year and this year goes live on paper. `core` marks the ones
    that also passed every check, and `beats_spy` the ones that beat the index both times."""
    bots = df[profitable(df) | (df.winner & df.confirmed)].copy()
    bots["core"] = bots.winner & bots.confirmed
    return bots.sort_values(["core", "score"], ascending=False)


def selection_edge(df: pd.DataFrame) -> dict:
    """What choosing on the years before this one adds this year, against the S&P 500: the share of chosen pairs that beat it,
    less the share of all pairs that did. Run on shuffled prices too, it shows how much of that is only strong stocks."""
    out = {}
    for book, r in df.groupby("book"):
        won, chosen = r.recent_ret > r.spy_recent, r[passes_prior(r)].nlargest(500, "prior_sharpe").index
        out[book] = float(won.loc[chosen].mean() - won.mean()) if len(chosen) else 0.0
    return out


def research(data: dict, universe: pd.DataFrame, progress=lambda msg: None) -> dict:
    progress(f"Testing {len(universe) * 2 * len(STRATEGIES):,} pairs")
    real = backtest(universe, data)
    noise, edges = [], []
    for k in range(config.LUCK_RUNS):
        progress(f"Running the same tests on shuffled prices, {k + 1} of {config.LUCK_RUNS}")
        fake = backtest(universe, data, seed=SEED + k)
        noise.append(fake.groupby("book")[["passed", "beats_spy"]].sum())
        edges.append(selection_edge(fake))
    full = add_prospects(real, data)
    edge = selection_edge(real)
    longest = real.loc[real.days.idxmax()]
    summary = {"years": config.YEARS, "spy": {w: [float(longest[f"spy_{w}"]), float(longest[f"spy_{w}_mdd"])] for w in WINDOWS}, "made": datetime.now().isoformat(timespec="seconds"), "instruments": len(universe), "pairs": len(full),
               "last_session": int(max(b["date"][-1] for b in data.values())), "short_history": int((universe.bars < 252 * config.YEARS).sum())}
    for book in (LONG_BOOK, LEVERAGED_BOOK):
        r, luck = full[full.book == book], [int(k.passed[book]) for k in noise]
        # Chosen on the years before this one only, so this year is an honest test of the method.
        blind = r[passes_prior(r)].nlargest(500, "prior_sharpe")
        # The same for the index: chosen on beating it before this year, how many beat it this year?
        ahead = r[(r.prior_days >= 252) & (r.prior_trades >= 5) & (r.prior_ret > r.spy_prior)]
        lucky = [int(k.beats_spy[book]) for k in noise]
        chance = [e[book] for e in edges]
        summary[book] = {"edge": edge[book], "edge_by_luck": float(np.mean(chance)), "edge_luck_range": [min(chance), max(chance)], "beats_spy": int(r.beats_spy.sum()), "beats_spy_by_luck": float(np.mean(lucky)), "beats_spy_luck_range": [min(lucky), max(lucky)], "ahead_before": len(ahead), "ahead_again": float((ahead.recent_ret > ahead.spy_recent).mean()) if len(ahead) else None,
                         "any_ahead_this_year": float((r.recent_ret > r.spy_recent).mean()), "blind_beat_spy": float((blind.recent_ret > blind.spy_recent).mean()) if len(blind) else None,
                         "profitable": int((r.full_ret > 0).sum()), "passed": int(r.passed.sum()), "passed_by_luck": float(np.mean(luck)), "luck_range": [min(luck), max(luck)],
                         "blind_count": len(blind), "blind_profitable": float((blind.recent_ret > 0).mean()), "blind_median": float(blind.recent_ret.median()),
                         "blind_hold_median": float(blind.hold_recent.median()), "all_profitable": float((r.recent_ret > 0).mean()), "all_median": float(r.recent_ret.median()),
                         "winners": int(r.winner.sum()), "beat_holding": int((r.full_ret > r.hold_full).sum()), "pairs": len(r),
                         "median_pnl": float(r.full_ret.median() * config.BOT_CASH)}
    return {"universe": universe, "results": full, "summary": summary}
