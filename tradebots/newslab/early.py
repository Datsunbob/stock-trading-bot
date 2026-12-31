"""Would insider buying do better if it also bought before the open and after the close? One version, its rules fixed with
ChatGPT before any result: from 7:00 to 9:30 and from ten minutes after the close to 20:00, at the best ask, if the spread is
at most 1%, the quote is under 30 seconds old and $20,000 traded in the five minutes before. Twelve tries, then the usual
9:35 order. The sale stays where it was, so only the entry differs."""
import asyncio
import json
import pickle
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np

from .. import data
from ..config import NY
from ..market import HALF_DAYS
from . import portfolio
from .audit import SIGNAL
from .falls import falls
from .prices import Slow, seconds
from .run import clean, table
from .study import load_five, once_a_day, within

TRIES, MAX_SPREAD, MIN_BEFORE, MIN_SHOWN, MAX_AGE = 12, 0.01, 20_000, 1_000, 30
SHARES_SINCE = datetime(2025, 11, 3, tzinfo=NY).timestamp()  # quoted sizes are in shares from here, in lots of 100 before


def moments(readable: float, order: float, clock_days) -> list:
    """Up to twelve five-minute marks between the filing and the usual order, in the hours the rules allow."""
    out, t = [], (int(readable) // 300 + 1) * 300
    while t < order and len(out) < TRIES:
        d = datetime.fromtimestamp(t, NY)
        if d.date().toordinal() in clock_days:
            m, half = d.hour * 60 + d.minute, d.date() in HALF_DAYS
            shut, night = (780, 1020) if half else (960, 1200)
            if 420 <= m < 570 or shut + 10 <= m < night:
                out.append(t)
        t += 300
    return out


def usable(q, at, wide=1.0):
    """The price an order pays at this quote, or None. `wide` stretches the spread around its middle."""
    if not q or not q["bp"] or not q["ap"] or q["ap"] <= q["bp"] or at + 1 - seconds(q["t"][:26].rstrip("Z") + "+00:00") > MAX_AGE:
        return None
    mid, half = (q["ap"] + q["bp"]) / 2, (q["ap"] - q["bp"]) / 2 * wide
    shown = q["as"] * q["ap"] * (1 if at >= SHARES_SINCE else 100)
    return mid + half if 2 * half / mid <= MAX_SPREAD and shown >= MIN_SHOWN else None


def interval(gain, k, n=10_000, block=40):
    """Average gain and its 90% range when blocks of sessions are drawn, not single trades."""
    lo, m = int(k.min()), int(k.max() - k.min()) + 1
    total, count = np.bincount(k - lo, gain, m), np.bincount(k - lo, minlength=m)
    g, out = np.random.default_rng(9), []
    for _ in range(n):
        at = (g.integers(0, m, m // block + 1)[:, None] + np.arange(block)).ravel() % m
        c = count[at].sum()
        out.append(total[at].sum() / c if c else 0.0)
    return float(gain.mean()), float(np.quantile(out, 0.05)), float(np.quantile(out, 0.95))


async def main(root):
    new = root / "whole"
    x, spy5, closes = await asyncio.to_thread(table, new)
    clock, first, c = x["clock"], once_a_day(x), x["names"].index(SIGNAL)
    rule = next(r for r in json.loads((new / "result.json").read_text())["signals"] if r["signal"] == SIGNAL)
    with open(new / "daily.pkl", "rb") as f:
        bars = pickle.load(f)["bars"]
    a, z = portfolio.bounds(clock, "full")
    full = load_five(root, "SPY")  # before and after hours too
    days = [datetime.fromordinal(int(d)).date() for d in clock.day[a:z]]
    open_days = set(clock.day.tolist())
    keep = new / "early.json"
    seen = json.loads(keep.read_text()) if keep.exists() else {}

    async def look(slow, sym, readable, order):
        """What each try would have paid, at the real spread and at double."""
        key = f"{sym}|{int(readable)}"
        if key in seen:
            return seen[key]
        tries = moments(readable, order, open_days)
        out = {"tries": len(tries), "real": None, "double": None}
        if tries:
            before = {}
            async for _, rows in slow.bars([sym], "5Min", datetime.fromtimestamp(tries[0] - 300, timezone.utc), datetime.fromtimestamp(tries[-1], timezone.utc), "raw"):
                before |= {int(seconds(b["t"])): b["v"] * b["vw"] for b in rows}
            for t in tries:
                if before.get(t - 300, 0) < MIN_BEFORE:
                    continue
                iso = lambda s: datetime.fromtimestamp(s, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                r = await slow.get(f"{data._ALPACA}/{sym}/quotes", {"start": iso(t - MAX_AGE), "end": iso(t + 1), "limit": 1, "sort": "desc", "feed": "sip"})
                q = ((r or {}).get("quotes") or [None])[0]
                for name, wide in (("real", 1.0), ("double", 2.0)):
                    p = usable(q, t, wide)
                    if p and not out[name]:
                        out[name] = [t, p, (q["ap"] - q["bp"]) / ((q["ap"] + q["bp"]) / 2)]
                if out["real"] and out["double"]:
                    break
        seen[key] = out
        return out

    async def one_set(label, fake):
        i = within(x, first[(x["fake"][first] == fake) & (x["sig"][first] == c)], "full", rule["hold"])
        order = np.lexsort((x["t"][i], x["entry"][i]))
        i = i[order]
        i = i[(x["react"][i] != 0) & np.isfinite(x["react"][i])]
        left, gate = [len(i)], asyncio.Semaphore(6)
        async with httpx.AsyncClient(timeout=60) as client:
            slow = Slow(client)

            async def one(n):
                async with gate:
                    v = await look(slow, x["symbols"][x["sym"][n]], float(x["t"][n]), float(x["entry"][n]) * 300)
                left[0] -= 1
                if left[0] % 200 == 0:
                    keep.write_text(json.dumps(seen))
                    print(f"EARLY {label}: {left[0]} filings to go", flush=True)
                return v
            got = await asyncio.gather(*(one(n) for n in i))
        keep.write_text(json.dumps(seen))
        base = [(int(x["entry"][n]), int(x["k"][n]), int(x["sym"][n]), 1, rule["hold"], float(x["price"][n])) for n in i]
        flat = full | {"c": np.ones(len(full["c"])), "w": np.ones(len(full["w"]))}

        def result(orders):
            orders = sorted(orders, key=lambda o: o[0])  # equal times keep the order the news came in
            alone, _, t = portfolio.account(orders, clock, flat, closes, a, z)
            money, index, _ = portfolio.account(orders, clock, full, closes, a, z)
            top = lambda v: float((np.insert(v, 0, 1000.0) / np.maximum.accumulate(np.insert(v, 0, 1000.0)) - 1).min())
            return {"alone": float(alone[-1]), "money": float(money[-1]), "spy": float(index[-1]), "trades": len(t), "average": float(np.mean([v[4] for v in t])), "worst_alone": top(alone), "worst": top(money), "half_lost": [[str(d) for d in f[:3]] for f in falls(money, days)]}
        print("EARLY " + json.dumps(clean({f"{label}, usual bot": result(base)})), flush=True)
        for name in ("real", "double"):
            orders, gain, moved, spread = [], np.zeros(len(i)), 0, []
            for q, (o, v) in enumerate(zip(base, got)):
                if v[name]:
                    t, p, wide = v[name]
                    b = bars[x["symbols"][o[2]]]
                    d = int(np.searchsorted(b["day"], datetime.fromtimestamp(t, NY).date().toordinal()))
                    if d < len(b["day"]):
                        p *= b["c"][d] / b["raw"][d]  # quotes are as printed that day; the test's prices allow for later splits
                        gain[q], moved = 1e4 * (o[5] / p - 1), moved + 1
                        spread.append(wide)
                        o = (t // 300, *o[1:5], float(p))
                orders.append(o)
            mean, low, high = interval(gain, x["k"][i])
            some = gain[gain != 0]
            print("EARLY " + json.dumps(clean({f"{label}, early bot, {name} spread": result(orders) | {"filings": len(i), "could_try": sum(v["tries"] > 0 for v in got), "bought_early": moved, "middle_spread": float(np.median(spread)) if spread else None,
                                                "cheaper_by_bp": mean, "range_90": [low, high], "when_early_bp": float(some.mean()) if len(some) else None, "middle_when_early_bp": float(np.median(some)) if len(some) else None, "share_cheaper": float((some > 0).mean()) if len(some) else None, "widest_moves_bp": [float(some.min()), float(some.max())] if len(some) else None}})), flush=True)

    await one_set("filings", 0)
    await one_set("other dates", 1)
