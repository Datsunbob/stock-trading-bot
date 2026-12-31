"""Prices from Alpaca. A free account gets full-market history once it is 15 minutes old, and live
trades from the IEX exchange only."""
import asyncio
import heapq
import itertools
import time
from collections import deque
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np

from . import config
from .config import NY
from .market import HALF_DAYS

LIVE, RESEARCH, HISTORY = 0, 1, 2
PRIORITY = ContextVar("priority", default=LIVE)  # set once at the top of a background task; everything it starts inherits it


class Gate:
    """One queue for every request to Alpaca. The free plan allows 200 a minute for the whole account, so live prices go
    first, then the nightly backtests, then the long news download."""

    def __init__(self, per_minute=185, burst=8):
        self.rate, self.burst, self.tokens, self.at = per_minute / 60, burst, float(burst), time.monotonic()
        self.heap, self.order, self.task = [], itertools.count(), None
        self.log = deque()

    async def wait(self):
        turn = asyncio.get_running_loop().create_future()
        heapq.heappush(self.heap, (PRIORITY.get(), next(self.order), turn))
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._serve())
        await turn

    def note(self, outcome, began):
        """Keep the last ten minutes of requests: when, how it went, seconds taken, and for which kind of work."""
        now = time.monotonic()
        self.log.append((now, outcome, now - began, PRIORITY.get()))
        while self.log and self.log[0][0] < now - 600:
            self.log.popleft()

    def report(self) -> dict:
        out, now = {}, time.monotonic()
        for at, outcome, took, priority in self.log:
            k = out.setdefault(f"{('live', 'research', 'history')[priority]} {outcome}", [0, 0.0])
            k[0] += 1
            k[1] += took
        span = min(600, now - self.log[0][0]) / 60 if self.log else 1
        return {"waiting": len(self.heap), "minutes": round(span, 1), "requests": {k: {"count": n, "seconds": round(s / n, 2)} for k, (n, s) in out.items()}}

    async def _serve(self):
        while self.heap:
            now = time.monotonic()
            self.tokens, self.at = min(self.burst, self.tokens + (now - self.at) * self.rate), now
            if self.tokens < 1:
                await asyncio.sleep((1 - self.tokens) / self.rate)
                continue
            turn = heapq.heappop(self.heap)[2]
            if not turn.done():
                self.tokens -= 1
                turn.set_result(None)


GATE = Gate()


class _Gated(httpx.AsyncHTTPTransport):
    async def handle_async_request(self, request):
        await GATE.wait()
        began = time.monotonic()
        try:
            r = await super().handle_async_request(request)
        except httpx.TransportError as e:
            GATE.note(type(e).__name__, began)
            raise
        GATE.note(str(r.status_code), began)
        return r


def new_client(timeout=20) -> httpx.AsyncClient:
    """A client whose Alpaca requests wait their turn. Waiting does not count towards the timeout."""
    return httpx.AsyncClient(timeout=timeout, mounts={"all://data.alpaca.markets": _Gated()})


FIELDS = ("date", "o", "h", "l", "c", "v")
def _day(ts: float) -> int:
    d = datetime.fromtimestamp(ts, NY)
    return d.year * 10000 + d.month * 100 + d.day


def clean(rows) -> dict | None:
    """Sort, drop broken bars, and force high/low to contain open/close."""
    a = np.array([r for r in rows if None not in r and all(x > 0 for x in r[1:5])], dtype=np.float64)
    if len(a) == 0:
        return None
    _, last = np.unique(a[:, 0][::-1], return_index=True)
    a = a[len(a) - 1 - last]
    a[:, 2] = a[:, 1:5].max(axis=1)
    a[:, 3] = a[:, 1:5].min(axis=1)
    return {k: a[:, i] for i, k in enumerate(FIELDS)}


def one_company(b: dict) -> dict:
    """Keep only the newest unbroken stretch of daily history. A ticker can change hands or relist after
    bankruptcy, which shows up as a long gap or an overnight jump no real holder earned."""
    days = np.array([datetime.strptime(str(int(d)), "%Y%m%d").toordinal() for d in b["date"]])
    jump = b["o"][1:] / b["c"][:-1]
    cut = np.flatnonzero((np.diff(days) > 12) | (jump > 4) | (jump < 0.2))
    return {k: x[cut[-1] + 1:] for k, x in b.items()} if len(cut) else b


_ALPACA = "https://data.alpaca.markets/v2/stocks"


def _alpaca_headers():
    return {"APCA-API-KEY-ID": config.ALPACA_KEY, "APCA-API-SECRET-KEY": config.ALPACA_SECRET}


async def _alpaca_bars(client, tickers, timeframe, start, feed="sip"):
    """Bars for many tickers. Free accounts get full-market data once it is 15 minutes old."""
    out, token = {}, None
    end = datetime.now(timezone.utc) - timedelta(minutes=16 if feed == "sip" else 0)
    names = {t.replace("-", "."): t for t in tickers}
    params = {"symbols": ",".join(names), "timeframe": timeframe, "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
              "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": 10000, "adjustment": "all", "feed": feed}
    while True:
        r = await client.get(f"{_ALPACA}/bars", params=params | ({"page_token": token} if token else {}), headers=_alpaca_headers())
        if r.status_code == 429:
            await asyncio.sleep(5)
            continue
        r.raise_for_status()
        body = r.json()
        for s, bars in (body.get("bars") or {}).items():
            out.setdefault(names.get(s, s), []).extend((datetime.fromisoformat(b["t"].replace("Z", "+00:00")).timestamp(), b["o"], b["h"], b["l"], b["c"], b["v"]) for b in bars)
        token = body.get("next_page_token")
        if not token:
            return out


async def _alpaca_daily(client, tickers, start, progress):
    out = {}
    for i in range(0, len(tickers), 50):
        chunk = tickers[i:i + 50]
        for t, rows in (await _alpaca_bars(client, chunk, "1Day", start)).items():
            bars = clean([(_day(r[0]), *r[1:]) for r in rows])
            if bars:
                out[t] = one_company(bars)
        progress(len(chunk))
    return out


async def fetch_daily(tickers, start: datetime, progress=lambda n: None) -> dict:
    async with new_client(60) as client:
        return await _alpaca_daily(client, tickers, start, progress)


async def fetch_minutes(client, ticker, days=7) -> dict | None:
    """One-minute bars, newest last. All but the last 16 minutes are full-market."""
    start = datetime.now(timezone.utc) - timedelta(days=days)
    old = (await _alpaca_bars(client, [ticker], "1Min", start)).get(ticker, [])
    new = (await _alpaca_bars(client, [ticker], "1Min", datetime.now(timezone.utc) - timedelta(minutes=20), "iex")).get(ticker, [])
    last = old[-1][0] if old else 0
    return clean(old + [r for r in new if r[0] > last])


async def fetch_open_averages(client, tickers, day: int) -> dict:
    """{ticker: average price of 9:30 to 9:35} for one session, on the same adjustment as daily history."""
    d = datetime.strptime(str(day), "%Y%m%d").replace(hour=9, minute=30, tzinfo=NY)
    names = {t.replace("-", "."): t for t in tickers}
    params = {"symbols": ",".join(names), "timeframe": "5Min", "start": d.isoformat(), "end": (d + timedelta(minutes=4, seconds=59)).isoformat(),
              "limit": 10000, "adjustment": "all", "feed": "sip"}
    while True:
        r = await client.get(f"{_ALPACA}/bars", params=params, headers=_alpaca_headers())
        if r.status_code == 429 or r.status_code >= 500:
            await asyncio.sleep(3)
            continue
        r.raise_for_status()
        return {names[s]: bars[0]["vw"] for s, bars in (r.json().get("bars") or {}).items() if bars}


async def fetch_five_minutes(client, ticker, start: datetime) -> dict:
    """Years of 5-minute regular-hours bars. `w` is the volume-weighted price inside each bar."""
    rows, token = [], None
    params = {"timeframe": "5Min", "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": 10000, "adjustment": "all", "feed": "sip",
              "end": (datetime.now(timezone.utc) - timedelta(minutes=16)).strftime("%Y-%m-%dT%H:%M:%SZ")}
    while True:
        r = await client.get(f"{_ALPACA}/{ticker.replace('-', '.')}/bars", params=params | ({"page_token": token} if token else {}), headers=_alpaca_headers())
        if r.status_code == 429 or r.status_code >= 500:
            await asyncio.sleep(5)
            continue
        r.raise_for_status()
        for x in r.json().get("bars") or []:
            d = datetime.fromisoformat(x["t"].replace("Z", "+00:00")).astimezone(NY)
            minute = d.hour * 60 + d.minute
            if 570 <= minute < (780 if d.date() in HALF_DAYS else 960):
                rows.append((d.year * 10000 + d.month * 100 + d.day, minute, x["o"], x["h"], x["l"], x["c"], x["vw"]))
        token = r.json().get("next_page_token")
        if not token:
            a = np.array(rows, dtype=np.float64).reshape(-1, 7)
            return dict(zip(("date", "minute", "o", "h", "l", "c", "w"), a.T))


async def fetch_quotes(client, tickers) -> dict:
    """{ticker: {price, prev, time, and today's open, high, low once it has traded}}."""
    out = {}
    for i in range(0, len(tickers), 200):
        names = {t.replace("-", "."): t for t in tickers[i:i + 200]}
        r = await client.get(f"{_ALPACA}/snapshots", params={"symbols": ",".join(names), "feed": "iex"}, headers=_alpaca_headers())
        r.raise_for_status()
        for s, q in r.json().items():
            if q and q.get("latestTrade"):
                day, prev = q.get("dailyBar") or {}, q.get("prevDailyBar") or {}
                ts = datetime.fromisoformat(q["latestTrade"]["t"].replace("Z", "+00:00")).timestamp()
                same_day = day and _day(datetime.fromisoformat(day["t"].replace("Z", "+00:00")).timestamp()) == _day(ts)
                out[names.get(s, s)] = {"price": q["latestTrade"]["p"], "prev": prev.get("c") or q["latestTrade"]["p"], "time": ts,
                                        **({"open": day["o"], "high": day["h"], "low": day["l"]} if same_day else {})}
    return out


async def late_quotes(client, tickers, now=None) -> dict:
    """Today's newest whole-market price of each ticker, at least 16 minutes old, in the shape of fetch_quotes. The live feed
    is one exchange, where a quiet fund can go a whole day without a trade; the free plan gives all exchanges 15 minutes late."""
    now = now or datetime.now(NY)
    start, end, out = now.replace(hour=9, minute=30, second=0, microsecond=0), now - timedelta(minutes=16), {}
    if end <= start + timedelta(minutes=1):
        return out
    for i in range(0, len(tickers), 100):
        names = {t.replace("-", "."): t for t in tickers[i:i + 100]}
        q = {"symbols": ",".join(names), "timeframe": "1Min", "start": start.isoformat(), "end": end.isoformat(), "limit": 10000, "adjustment": "raw", "feed": "sip"}
        while True:
            r = await client.get(f"{_ALPACA}/bars", params=q, headers=_alpaca_headers())
            r.raise_for_status()
            body = r.json()
            for s, bars in (body.get("bars") or {}).items():
                old = out.get(names.get(s, s), {})
                out[names.get(s, s)] = {"price": bars[-1]["c"], "prev": bars[-1]["c"], "time": datetime.fromisoformat(bars[-1]["t"].replace("Z", "+00:00")).timestamp(), "open": old.get("open", bars[0]["o"]),
                                        "high": max(old.get("high", 0), *(b["h"] for b in bars)), "low": min(old.get("low", 1e18), *(b["l"] for b in bars)), "late": True}
            if not body.get("next_page_token"):
                break
            q["page_token"] = body["next_page_token"]
    return out


def save_daily(data: dict):
    path = config.DATA_DIR / "daily.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **{t: np.stack([b[k] for k in FIELDS]) for t, b in data.items()})
    tmp.replace(path)


def load_daily() -> dict:
    path = config.DATA_DIR / "daily.npz"
    if not path.exists():
        return {}
    with np.load(path) as z:
        return {t: dict(zip(FIELDS, z[t])) for t in z.files}


async def fetch_news(client, tickers, limit=30) -> list[dict]:
    r = await client.get("https://data.alpaca.markets/v1beta1/news", params={"symbols": ",".join(t.replace("-", ".") for t in tickers), "limit": limit, "sort": "desc"}, headers=_alpaca_headers())
    r.raise_for_status()
    return [{"time": n["created_at"], "title": n["headline"], "url": n.get("url"), "source": n.get("source"), "tickers": n.get("symbols", [])[:6]} for n in r.json().get("news", [])]
