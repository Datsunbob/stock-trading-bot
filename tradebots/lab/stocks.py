"""Daily prices of every US stock that was ever heavily traded since 2016, including those later delisted.

Testing only today's big names would hide the ones that failed, which flatters any stock-picking rule."""
import asyncio
import hashlib
import json
import logging
import re
from datetime import datetime

import httpx
import numpy as np
import pandas as pd

from .. import data
from ..catalyst_desk import FUNDS as FUND_WORDS
from ..config import NY

log = logging.getLogger("lab")
VERSION = 1
EXTRA = ("SPY", "QQQ", "BIL", "IEF", "GLD")
NOT_COMMON = re.compile(r"\bADRs?\b|\bADS\b|depositary|sponsored|preferred|warrant|\brights?\b|debenture|\bnotes?\b|\bbonds?\b|\bETNs?\b|\bindex\b|invesco (qqq|db|s&p|trust)|vaneck|vanguard|wisdomtree|global x|first trust [a-z&]+ .*(fund|index)|velocityshares|ipath|powershares|market vectors|united states (oil|natural|gasoline|brent)|\bvix\b|etracs|microsectors|select sector|select spdr|\bspdr\b|\bark .*(innovation|genomic|etf)|closed.end|\btrust units\b|physical (gold|silver|swiss)|bitcoin (fund|etf|trust)|ether(eum)? (fund|etf|trust)", re.I)
FLOOR = 25e6  # a stock never above this daily dollar volume cannot reach the top 500


async def _json(client, url, params):
    while True:
        try:
            r = await client.get(url, params=params, headers=data._alpaca_headers())
        except httpx.TransportError:
            await asyncio.sleep(3)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            await asyncio.sleep(5)
            continue
        if r.status_code in (400, 422):
            return None
        r.raise_for_status()
        return await asyncio.to_thread(json.loads, r.content)


async def _bars(client, symbols, start, end, adjustment) -> dict:
    """{symbol: [[day, o, h, l, c, v], ...]}. A batch holding a symbol Alpaca rejects is split until the bad one is alone."""
    out, token = {}, None
    while True:
        body = await _json(client, f"{data._ALPACA}/bars", {"symbols": ",".join(symbols), "timeframe": "1Day", "start": start, "end": end, "limit": 10000, "adjustment": adjustment, "feed": "sip"} | ({"page_token": token} if token else {}))
        if body is None:
            if len(symbols) == 1:
                return {}
            half = len(symbols) // 2
            return await _bars(client, symbols[:half], start, end, adjustment) | await _bars(client, symbols[half:], start, end, adjustment)
        for s, rows in (body.get("bars") or {}).items():
            out.setdefault(s, []).extend([int(b["t"][:10].replace("-", "")), b["o"], b["h"], b["l"], b["c"], b["v"]] for b in rows)
        token = body.get("next_page_token")
        if not token:
            return out


def pieces(day: np.ndarray, o, c) -> list:
    """Cut a ticker where it changed hands: a gap of more than 12 calendar days, or an overnight jump over fourfold.
    Collapses stay, because a holder really would have lost that money."""
    n = np.array([datetime.strptime(str(int(d)), "%Y%m%d").toordinal() for d in day])
    cut = np.flatnonzero((np.diff(n) > 12) | (o[1:] / c[:-1] > 4)) + 1
    return [slice(a, b) for a, b in zip([0, *cut], [*cut, len(day)]) if b - a >= 60]


def spikes(c) -> np.ndarray:
    """Closes far from both neighbours that agree with each other: probably bad prints. Only counted, never repaired, since
    a repair would use the next day's price."""
    a, b, x = c[:-2], c[2:], c[1:-1]
    with np.errstate(invalid="ignore"):
        return ((x > 1.8 * np.maximum(a, b)) | (x < np.minimum(a, b) / 1.8))


async def download(folder, start="2016-01-01", end=None, path=None, more=None) -> dict:
    """Matrices with one row a session and one column a security: o, c (dividends reinvested), dollars traded, raw close.
    more: {ticker: name} of companies that Alpaca has prices for but leaves off its list."""
    path = path or folder / f"stocks_v{VERSION}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    end = end or datetime.now(NY).strftime("%Y-%m-%dT00:00:00Z")
    async with data.new_client(90) as client:
        names, active = {}, set()
        for status in ("active", "inactive"):
            for a in await _json(client, "https://paper-api.alpaca.markets/v2/assets", {"status": status, "asset_class": "us_equity"}):
                s = a["symbol"]
                if re.fullmatch(r"[A-Z]{1,5}(\.[AB])?", s):
                    names.setdefault(s, a.get("name") or "")
                    if status == "active":
                        active.add(s)
        for s, n in (more or {}).items():
            names.setdefault(s, n)
        want = sorted(s for s, n in names.items() if not FUND_WORDS.search(n) and not NOT_COMMON.search(n) and s not in EXTRA)
        log.info("%s symbols, %s of them look like common stock", f"{len(names):,}", f"{len(want):,}")
        kept, gate, left = {}, asyncio.Semaphore(6), [0]
        batches = [want[i:i + 50] for i in range(0, len(want), 50)] + [list(EXTRA)]

        async def one(batch):
            async with gate:
                got = await _bars(client, batch, start, end, "all")
            for s, rows in got.items():
                a = np.array(rows, float)
                a = a[(a[:, 1:5] > 0).all(1)]
                if len(a) >= 60 and (s in EXTRA or pd.Series(a[:, 4] * a[:, 5]).rolling(60).median().max() > FLOOR):
                    kept[s] = a
            left[0] += 1
            if left[0] % 40 == 0:
                log.info("prices: %d of %d batches, %d stocks kept", left[0], len(batches), len(kept))

        await asyncio.gather(*(one(b) for b in batches))
        raw, stocks = {}, sorted(set(kept) - set(EXTRA))

        async def raws(batch):
            async with gate:
                for s, rows in (await _bars(client, batch, start, end, "raw")).items():
                    raw[s] = {r[0]: (r[4], r[5]) for r in rows}
        await asyncio.gather(*(raws(x) for x in [stocks[i:i + 50] for i in range(0, len(stocks), 50)] + [list(EXTRA)]))
    dates = kept["SPY"][:, 0]
    row = {int(d): i for i, d in enumerate(dates)}
    cols, seen = [], {}
    for s in [*EXTRA, *sorted(stocks, key=lambda s: (s not in active, s))]:
        a = kept[s]
        a = a[[int(d) in row for d in a[:, 0]]]
        for k, cut in enumerate(pieces(a[:, 0], a[:, 1], a[:, 4]) if len(a) else []):
            b = a[cut]
            key = (int(b[-1, 0]), round(b[-1, 5]), round(b[-30, 5]))  # a renamed company can appear under both tickers
            if key in seen and s not in EXTRA:
                continue
            seen[key] = s
            cols.append((s if k == 0 else f"{s}#{k}", s, b))
    # ties are broken by column, so the order must say nothing about how a company fared
    cols[len(EXTRA):] = sorted(cols[len(EXTRA):], key=lambda c: hashlib.md5(c[0].encode()).hexdigest())
    out = {k: np.full((len(dates), len(cols)), np.nan) for k in ("o", "c", "dollars", "raw", "v")}
    for j, (_, s, b) in enumerate(cols):
        i = [row[int(d)] for d in b[:, 0]]
        price, volume = np.array([raw.get(s, {}).get(int(d), (np.nan, np.nan)) for d in b[:, 0]]).T
        out["o"][i, j], out["c"][i, j], out["v"][i, j], out["raw"][i, j], out["dollars"][i, j] = b[:, 1], b[:, 4], b[:, 5], price, price * volume
    out |= {"dates": dates.astype(int), "ids": np.array([c[0] for c in cols]), "names": np.array([names.get(c[1], "")[:60] for c in cols]), "active": np.array([c[1] in active for c in cols])}
    log.info("%d securities kept, %d no longer trading", len(cols), sum(np.isnan(out["c"][-1])))
    big = pd.DataFrame(out["dollars"]).rolling(60).median().to_numpy()
    least = np.array([np.sort(x[np.isfinite(x)])[-500] if np.isfinite(x).sum() > 500 else np.nan for x in big[60:]])
    odd = spikes(out["c"]) & (big[1:-1] > FLOOR)
    log.info("the 500th most traded stock never fell under $%.0fM a day; %d closes look like bad prints: %s", np.nanmin(least) / 1e6, odd.sum(), [(str(out["ids"][j]), int(dates[i + 1])) for i, j in np.argwhere(odd)[:25]])
    np.savez_compressed(path, **out)
    return out
