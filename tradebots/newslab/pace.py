"""How fast prices react to each signal, and whether they had moved before it. Whole histories of 5-minute candles are out of
reach, so this looks at a random sample of each signal's events, after-hours trading included."""
import json
import pickle
from datetime import datetime, timedelta, timezone

import asyncio
import httpx
import numpy as np

from .prices import Slow, liquid, seconds
from .run import clean, load
from .study import SPLITS, Clock, load_five, measure, prepare, speed

SAMPLE = 150


async def main(root, only=None):
    result = json.loads((root / "result.json").read_text())
    with open(root / "daily.pkl", "rb") as f:
        bars = pickle.load(f)["bars"]
    spy, spy5 = bars["SPY"], load_five(root, "SPY")
    clock = Clock.build(spy["day"][spy["day"] >= SPLITS["train"][0].toordinal() - 20])
    by = {}
    for e in load(root):
        by.setdefault(e[2], []).append(e)
    rules = [r for r in result["signals"] if "mode" in r and (only is None or r["signal"] in only)]
    rules.sort(key=lambda r: r.get("rank") or 999)
    g, out, ready = np.random.default_rng(11), {}, {}
    ok = {s: set(x["day"][liquid(x)].tolist()) for s, x in bars.items()}
    async with httpx.AsyncClient(timeout=60) as client:
        slow, gate = Slow(client), asyncio.Semaphore(8)

        async def one(e):
            t, s = e[0], e[1]
            async with gate:
                when, rows = datetime.fromtimestamp(t, timezone.utc), []
                async for _, x in slow.bars([s], "5Min", when - timedelta(days=5), min(when + timedelta(days=4), datetime.now(timezone.utc) - timedelta(minutes=16)), "all"):
                    rows += [(seconds(b["t"]) // 300, b["c"], b["vw"]) for b in x]
            m = np.array(rows, float).reshape(-1, 3)
            if len(m) < 50:
                return None
            if s not in ready:
                ready[s] = prepare(bars[s], spy)
            x = measure([t], {"t": m[:, 0].astype(np.int64), "c": m[:, 1], "w": m[:, 2]}, spy5, clock, ready[s], spy)
            return x if x["good"][0] else None

        for r in rules:
            a, z = (datetime.combine(d, datetime.min.time(), timezone.utc).timestamp() for d in (SPLITS["train"][0], SPLITS["exam"][1]))
            if len(out) >= 40:
                break
            fit = [e for e in by[r["signal"]] if a < e[0] < min(z, datetime.now().timestamp() - 5 * 86400) and any(datetime.fromtimestamp(e[0], timezone.utc).toordinal() + n in ok.get(e[1], ()) for n in (0, 1))]
            pick = [fit[i] for i in g.permutation(len(fit))[:SAMPLE]]
            got = [x for x in await asyncio.gather(*(one(e) for e in pick)) if x]
            if len(got) < 20:
                continue
            x = {k: np.concatenate([v[k] for v in got]) for k in got[0]}
            out[r["signal"]] = clean(speed(x, np.arange(len(got)), r["mode"], r["sign"]) | {"n": len(got)})
            (root / ("pace_more.json" if only else "pace.json")).write_text(json.dumps(out))
            print("PACE " + json.dumps({r["signal"]: out[r["signal"]]}), flush=True)
