"""Which companies are missing from the insider test, why, and what their trades do to the result."""
import gzip
import json
import pickle
from collections import Counter
from datetime import date, datetime, timedelta, timezone

import httpx
import numpy as np

from ..config import NY
from .prices import FUNDS, START, Slow, liquid


async def main(root):
    say = lambda k, v: print("GAPS " + json.dumps({k: v}), flush=True)
    with open(root / "daily.pkl", "rb") as f:
        d = pickle.load(f)
    bars, names = d["bars"], d["names"]
    end = int(bars["SPY"]["day"][-1])
    last = {s: int(b["day"][-1]) for s, b in bars.items()}
    say("stocks whose prices stop early, by year", dict(sorted(Counter(date.fromordinal(v).year for v in last.values() if v < end - 10).items())))
    say("known companies", {s: s in bars for s in ("TWTR", "ATVI", "SIVB", "FRC", "SPLK", "VMW", "SGEN", "PXD", "HES", "XLNX", "CERN", "ABMD", "SBNY", "BBBY", "WE", "AZPN", "SWAV", "KSU", "TIF", "RTN")})
    say("names without prices", sum(s not in bars for s in names))
    with gzip.open(root / "sec_events.json.gz", "rt") as f:
        events = [e for e in json.load(f) if e[2] == "insider_buy_big"]
    miss = sorted({e[1] for e in events} - set(bars))
    async with httpx.AsyncClient(timeout=60) as client:
        slow, assets = Slow(client), {}
        for status in ("active", "inactive"):
            rows = await slow.get("https://paper-api.alpaca.markets/v2/assets", {"status": status, "asset_class": "us_equity"})
            say(f"{status} assets by exchange", dict(Counter(a["exchange"] for a in rows)))
            for a in rows:
                assets.setdefault(a["symbol"], []).append((status, a["exchange"], a.get("name") or ""))

        def why(s):
            x = assets.get(s)
            if not x:
                return "not in Alpaca's list"
            if any(FUNDS.search(n) for _, _, n in x):
                return "named like a fund"
            return "/".join(sorted({f"{a} {b or 'none'}" for a, b, _ in x}))
        reason = {s: why(s) for s in miss}
        say("missing tickers by reason", dict(Counter(reason.values())))
        say("missing buyings by reason", dict(Counter(reason[e[1]] for e in events if e[1] in reason)))
        found, stop = {}, datetime.now(timezone.utc) - timedelta(minutes=16)
        want = [s for s in miss if reason[s] != "named like a fund"]
        for i in range(0, len(want), 100):
            for adj in ("raw", "all"):
                async for s, rows in slow.bars(want[i:i + 100], "1Day", START, stop, adj):
                    found.setdefault(s, {}).setdefault(adj, []).extend((datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(NY).toordinal(), b["o"], b["h"], b["l"], b["c"], b["v"], b["vw"]) for b in rows)
    keep = {}
    for s, x in found.items():
        raw, adj = np.array(x.get("raw", []), float).reshape(-1, 7), np.array(x.get("all", []), float).reshape(-1, 7)
        if len(raw) and len(raw) == len(adj):
            keep[s] = {"day": raw[:, 0].astype(int), "raw": raw[:, 4], "dollars": raw[:, 5] * raw[:, 6], "o": adj[:, 1], "h": adj[:, 2], "l": adj[:, 3], "c": adj[:, 4]}
    with open(root / "daily_extra.pkl", "wb") as f:
        pickle.dump(keep, f)
    ready = []
    for t, s, *_ in events:
        if s in keep:
            day = datetime.fromtimestamp(t, NY).date().toordinal()
            n = int(np.searchsorted(keep[s]["day"], day))
            if n < len(keep[s]["day"]) and keep[s]["day"][n] - day <= 5 and liquid(keep[s])[n]:
                ready.append(s)
    say("missing tickers that do have prices", {"tickers": len(keep), "buyings_big_enough_to_trade": len(ready), "their_tickers": sorted(set(ready))[:80], "reasons": dict(Counter(reason[s] for s in ready))})
