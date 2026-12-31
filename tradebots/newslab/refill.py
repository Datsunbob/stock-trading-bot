"""The insider test again with the companies Alpaca's list of assets had dropped, mostly ones taken over or delisted since 2023."""
import asyncio
import gzip
import json
import pickle
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np

from ..config import NY
from . import portfolio, study
from .audit import SIGNAL
from .prices import Slow, liquid, seconds
from .run import clean, table
from .study import GRID, once_a_day, within


async def main(root):
    x, spy5, closes = await asyncio.to_thread(table, root)
    clock, first = x["clock"], once_a_day(x)
    c = x["names"].index(SIGNAL)
    a, z = portfolio.bounds(clock, "full")
    rule = next(r for r in json.loads((root / "result.json").read_text())["signals"] if r["signal"] == SIGNAL)
    i = within(x, first[(x["fake"][first] == 0) & (x["sig"][first] == c)], "full", rule["hold"])
    orders = portfolio.signal_trades(x, i, rule)
    with open(root / "daily.pkl", "rb") as f:
        spy = pickle.load(f)["bars"]["SPY"]
    spy = study.prepare(spy, spy)
    with open(root / "daily_extra.pkl", "rb") as f:
        extra = pickle.load(f)
    with gzip.open(root / "sec_events.json.gz", "rt") as f:
        events = [e for e in json.load(f) if e[2] == "insider_buy_big" and e[1] in extra]
    todo = {}
    for t, s, *_ in events:
        day = datetime.fromtimestamp(t, NY).date().toordinal()
        n = int(np.searchsorted(extra[s]["day"], day))
        ok = liquid(extra[s])
        if any(ok[q] for q in (n, n + 1) if q < len(ok)):
            todo.setdefault(s, []).append(t)
    count, base, more, col, lost = len(x["symbols"]), {}, {}, {}, 0
    async with httpx.AsyncClient(timeout=60) as client:
        slow = Slow(client)
        for s, times in sorted(todo.items()):
            b, rows = extra[s], []
            for t in times:
                when = datetime.fromtimestamp(t, timezone.utc)
                async for _, r in slow.bars([s], "5Min", when - timedelta(days=5), min(when + timedelta(days=6), datetime.now(timezone.utc) - timedelta(minutes=16)), "all"):
                    rows += [(seconds(v["t"]) // 300, v["c"], v["vw"]) for v in r]
            if not rows:
                lost += len(times)
                continue
            m = np.array(sorted(set(rows)), float)
            k = np.clip(np.searchsorted(clock.open, m[:, 0], side="right") - 1, 0, None)
            off = m[:, 0] - clock.open[k]
            m = m[np.isin(off, [*GRID, *(GRID - 1)])]  # only what the main test looks at
            q = np.searchsorted(clock.day, b["day"])
            fits = (q < len(clock.day)) & (clock.day[np.minimum(q, len(clock.day) - 1)] == b["day"])
            m = np.concatenate([m, np.stack([clock.close[q[fits]] - 1, b["c"][fits], np.full(fits.sum(), np.nan)], axis=1)])
            _, at = np.unique(m[:, 0], return_index=True)
            cand = {"t": m[at, 0].astype(np.int64), "c": m[at, 1], "w": m[at, 2]}
            y = study.measure(np.array(times), cand, spy5, clock, study.prepare(b, spy), spy)
            sym = count + len(base)
            base[sym] = s
            row = np.full(len(clock.day), np.nan)
            row[q[fits]] = b["c"][fits]
            col[sym] = row
            for j in np.flatnonzero(y["good"] & np.isfinite(y["price"]) & (y["react"] != 0) & np.isfinite(y["react"])):
                o = (int(y["entry"][j]), int(y["k"][j]), sym, rule["sign"], rule["hold"], float(y["price"][j]))
                more[(o[1], sym)] = min(o, more.get((o[1], sym), o))
    both = lambda s, k: col[s][k] if s in col else closes(s, k)
    flat = spy5 | {"c": np.ones(len(spy5["c"])), "w": np.ones(len(spy5["w"]))}

    def say(name, o):
        r = [portfolio.account(o, clock, v, both, a, z) for v in (flat, spy5)]
        t = r[1][2]
        new = [v for v in t if v[0] in col]
        print("REFILL " + json.dumps(clean({name: {"alone": float(r[0][0][-1]), "money": float(r[1][0][-1]), "trades": len(t), "average": float(np.mean([v[4] for v in t])), "added": len(new), "added_average": float(np.mean([v[4] for v in new])) if new else None,
                                                   "added_ends": sorted([(round(v[4], 3), base[v[0]]) for v in new])[:5] + sorted([(round(v[4], 3), base[v[0]]) for v in new])[-5:]}})), flush=True)
    whole = sorted([*orders, *more.values()])
    print(f"REFILL {len(orders)} orders before, {len(more)} added from {len(base)} companies, {lost} without intraday prices", flush=True)
    say("before", orders)
    say("all companies", whole)
    old = portfolio.COST, portfolio.SPY_COST
    portfolio.COST, portfolio.SPY_COST = 2 * old[0], 2 * old[1]
    say("all companies, double costs", whole)
    portfolio.COST, portfolio.SPY_COST = old
