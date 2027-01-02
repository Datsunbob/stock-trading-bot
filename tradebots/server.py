"""The always-on service: live prices, paper bots, nightly research and the dashboard."""
import asyncio
import hmac
import json
import logging
import secrets
import threading
import time
from base64 import b64decode
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response

from . import catalyst, config, data, falls, fast, feed, market, stops, watch
from .audit import audit
from .catalyst_desk import CatalystDesk
from .evening_desk import EveningDesk
from .evening_stocks import EveningStocks
from .catalyst_late import CatalystLate
from .longer_desk import LongerDesk
from .index_bots import IndexDesk
from .stock_desk import StockDesk
from .data import NY
from .engine import LEVERAGED_BOOK, LONG_BOOK
from .news_desk import NewsDesk
from .repair import from_real_start, open_ratios, repair
from .research import VERSION, choose_universe, confirm_on_five_minutes, load_outlook, pick_bots, research, terms_at
from .strategies import BY_ID, STRATEGIES
from .trader import Desk, Store
from .universe import candidates

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("server")
WEB = Path(__file__).parent / "web"


class Service:
    def __init__(self):
        self.store = Store(config.DATA_DIR / "bots.db")
        self.desk = Desk(self.store)
        self.index = IndexDesk(self.store)
        self.evening = EveningDesk(self.store, self.index)
        self.longer = LongerDesk(self.store)
        self.catalyst_late = CatalystLate(self.store)
        self.stocks = StockDesk(self.store, config.DATA_DIR / "stocks")
        self.evening_stocks = EveningStocks(self.store, self.stocks)
        self.signals = NewsDesk(self.store)
        self.catalyst = CatalystDesk(self.store, config.DATA_DIR / "catalyst")
        self.fast = fast.FastDesk(self.store, config.DATA_DIR / "fast")
        self.daily, self.results, self.universe = {}, None, None
        self.quotes, self.minutes, self.news = {}, {}, []
        self.status = {"data": "Starting", "job": "", "error": "", "quotes_at": 0, "news_at": 0}
        self.client = data.new_client()
        self.busy = asyncio.Lock()
        self.audit = None

    # ------------------------------------------------------------ research

    def load(self):
        self.daily = data.load_daily()
        self.fast.warm()
        path = config.DATA_DIR / "results.pkl"
        if path.exists():
            self.results, self.universe = pd.read_pickle(path)

    @staticmethod
    def _version():
        """Changes when the rules or the market research change, which calls for a fresh run."""
        outlook = load_outlook()
        return [VERSION, 0 if outlook is None else int(pd.util.hash_pandas_object(outlook).sum() % 2**53)]

    async def open_ratios(self, daily):
        return await open_ratios(self.client, daily, lambda job: self.status.update(job=job))

    async def five_minutes(self, tickers):
        """5-minute history for these tickers, kept on disk for a week."""
        out, folder, gate, left = {}, config.DATA_DIR / f"five{config.YEARS}", asyncio.Semaphore(4), [len(tickers)]
        folder.mkdir(exist_ok=True)

        async def one(t):
            path = folder / f"{t}.npz"
            if not path.exists() or time.time() - path.stat().st_mtime > 7 * 86400:
                async with gate:
                    b = await data.fetch_five_minutes(self.client, t, datetime.now(NY) - timedelta(days=int(365.25 * config.YEARS) + 5))
                    await asyncio.to_thread(np.savez_compressed, path, **b)
            with np.load(path) as z:
                out[t] = {k: z[k] for k in z.files}
            left[0] -= 1
            self.status["job"] = f"Rechecking day trades on 5-minute candles: {left[0]} stocks to go"

        await asyncio.gather(*(one(t) for t in tickers))
        return out

    def _stale(self, now):
        """True when the newest finished session is missing from the stored history."""
        done = self._last_done(now)
        return self.store.get("version") != self._version() or self.results is None or not self.daily or max(b["date"][-1] for b in self.daily.values()) < market.as_int(done)

    async def refresh(self):
        """Download history, test everything, and open the bots the first time winners exist."""
        async with self.busy:
            meta, got = candidates(), [0]

            def progress(n):
                got[0] += n
                self.status["job"] = f"Downloading history: {got[0]} of {len(meta)}"

            start = datetime.now(NY) - timedelta(days=int(365.25 * (config.YEARS + 1.2)))
            daily = await data.fetch_daily([m["ticker"] for m in meta], start, progress)
            now = datetime.now(NY)
            open_day = market.as_int(now.date()) if market.is_session(now.date()) and now < market.hours(now.date())[1] + timedelta(minutes=20) else None
            if open_day:  # never test on half a session
                daily = {t: {k: x[b["date"] < open_day] for k, x in b.items()} for t, b in daily.items()}
            daily = {t: b for t, b in daily.items() if len(b["c"])}
            if len(daily) < 300:
                raise RuntimeError(f"Only {len(daily)} instruments came back with prices")
            daily = {t: from_real_start(t, b) for t, b in daily.items()}
            every = daily
            universe = choose_universe(daily, meta, config.UNIVERSE_SIZE)
            daily = {t: daily[t] for t in universe.ticker} | {"SPY": daily["SPY"]}
            daily, fixes = repair(daily, await self.open_ratios(daily))
            # a bot whose stock left the list still needs its prices
            self.daily = daily | {t: every[t] for t in {b.ticker for b in self.desk.bots} if t in every and t not in daily}
            data.save_daily(self.daily)
            out = await asyncio.to_thread(research, daily, universe, lambda m: self.status.update(job=m))
            df, self.universe, summary = out["results"], out["universe"], out["summary"]
            self.audit = await asyncio.to_thread(audit, self.universe, daily, df) | {"repairs": fixes}
            summary["repairs"] = len(fixes)
            waiting = not self.desk.bots or all(b.s["sessions"] == 0 for b in self.desk.bots)
            day = df[df.winner & df.strategy.str.startswith("D")]
            five = await self.five_minutes(sorted(day.ticker.unique()))
            df = await asyncio.to_thread(confirm_on_five_minutes, df, daily, dict(zip(self.universe.ticker, self.universe.group)), five)
            for book in (LONG_BOOK, LEVERAGED_BOOK):
                k = df[(df.book == book) & df.winner & df.strategy.str.startswith("D")]
                summary[book] |= {"day_winners": len(k), "day_confirmed": int(k.confirmed.sum())}
            self.results = df
            tmp = config.DATA_DIR / "results.tmp"
            pd.to_pickle((self.results, self.universe), tmp)
            tmp.replace(config.DATA_DIR / "results.pkl")
            self.store.set("summary", summary)
            self.store.set("version", self._version())
            self.store.event("Scanner", f"Tested {summary['pairs']:,} pairs: {summary[LONG_BOOK]['winners'] + summary[LEVERAGED_BOOK]['winners']:,} winners")
            if waiting:  # bots that have never traded give way to the newest picks
                bots = pick_bots(df)
                self.desk.clear()
                self.desk.hire(bots, {t: self.terms(t) for t in bots.ticker.unique()})
                self.desk.save(datetime.now(NY))
                self.store.set("benchmark", {"start": float(daily["SPY"]["c"][-1])})
                self.store.event("Executor", f"{int(bots.core.sum()):,} core bots and {int((~bots.core).sum()):,} more on trial, ${config.BOT_CASH:,.0f} each")
            self.status.update(job="", error="")

    def terms(self, ticker):
        b = self.daily[ticker]
        group = self.universe.set_index("ticker").group[ticker]
        return terms_at(group, b, len(b["c"]))  # bots start now, so they pay today's costs

    # ------------------------------------------------------------ loops

    async def research_loop(self):
        data.PRIORITY.set(data.RESEARCH)
        while True:
            now = datetime.now(NY)
            try:
                if not config.ALPACA_KEY:
                    self.status["data"] = "Waiting for Alpaca keys"
                elif self._stale(now) and not self._in_session(now):
                    await self.refresh()
                elif self._fast_stale(now) and not self._in_session(now):
                    await self.fast.refresh(self.client, lambda m: self.status.update(job=m), self._last_done(now))
                    self.status["job"] = ""
            except Exception as e:
                log.exception("research failed")
                self.status.update(job="", error=f"Research run failed: {type(e).__name__}: {str(e)[:200]}")
                await asyncio.sleep(900)
            await asyncio.sleep(60)

    @staticmethod
    def _last_done(now):
        d = now.date()
        return d if market.is_session(d) and now > market.hours(d)[1] + timedelta(minutes=90) else market.previous_session(d)

    def _fast_stale(self, now):
        done = self._last_done(now)
        return self.store.get("fast_version") != fast.VERSION or self.store.get("fast_day") != done.isoformat()

    @staticmethod
    def _in_session(now):
        return market.is_session(now.date()) and market.hours(now.date())[0] - timedelta(minutes=10) <= now < market.hours(now.date())[1]

    async def live_loop(self):
        while True:
            now = datetime.now(NY)
            pause = 15 if self._in_session(now) else 120
            if config.ALPACA_KEY and self.universe is not None:
                try:
                    names = list(dict.fromkeys(list(self.universe.ticker) + ["SPY", "QQQ"] + [b.ticker for b in self.desk.bots]))
                    self.quotes.update(await data.fetch_quotes(self.client, names))
                    self.status.update(quotes_at=time.time(), data="Live" if self._in_session(now) else "Market closed")
                    today = market.as_int(now.date())
                    hist = {t: {k: x[self.daily[t]["date"] < today] for k, x in self.daily[t].items()} for t in {b.ticker for b in self.desk.bots} if t in self.daily}
                    await asyncio.to_thread(self.desk.step, self.quotes, hist, datetime.now(NY))
                    if time.time() - self.status["news_at"] > 300 and self.desk.bots:
                        self.status["news_at"] = time.time()
                        self.news = await data.fetch_news(self.client, list(dict.fromkeys(b.ticker for b in self.desk.bots if b.core))[:50])
                except Exception as e:
                    log.exception("live update failed")
                    code = getattr(getattr(e, "response", None), "status_code", "")
                    self.status["data"] = "Alpaca refused the keys" if code in (401, 403) else f"Price feed error {code}".strip()
            await asyncio.sleep(pause)

    async def candles(self, ticker, tier):
        if ticker not in self.daily:
            raise HTTPException(404)
        if tier in SECOND_TIERS:
            b = self.fast.bars.get((ticker, int(tier[:-1])))
            if b is None or not len(b["t"]):
                return {"bars": [], "read": {"text": "Second-level candles stream for 30 stocks only: " + ", ".join(fast.SYMBOLS), "bias": 0, "marks": []}}
            now = self.fast.building.get((ticker, int(tier[:-1])))
            b = {"date": b["t"][-400:]} | {k: b[k][-400:] for k in "ohlcv"}
            if now and now[0] > b["date"][-1]:
                b = {k: np.append(x, y) for (k, x), y in zip(b.items(), now)}
            times = [int(t) + int(datetime.fromtimestamp(t, NY).utcoffset().total_seconds()) for t in b["date"]]
        elif tier in ("1D", "1W"):
            b = self.daily[ticker]
            if tier == "1W":
                b = market.group_bars(b, "1W")
            b = {k: x[-300:] for k, x in b.items()}
            times = [datetime.strptime(str(int(d)), "%Y%m%d").strftime("%Y-%m-%d") for d in b["date"]]
        else:
            at, b = self.minutes.get(ticker, (0, None))
            if time.time() - at > (20 if self._in_session(datetime.now(NY)) else 600):
                b = await data.fetch_minutes(self.client, ticker)
                if b is not None:
                    keep = np.array([market.in_session(t) for t in b["date"]])
                    b = {k: x[keep] for k, x in b.items()} if keep.any() else None
                self.minutes[ticker] = (time.time(), b)
                if len(self.minutes) > 80:
                    self.minutes.pop(min(self.minutes, key=lambda t: self.minutes[t][0]))
            if b is None:
                return {"bars": [], "read": {"text": "No candles for this tier yet.", "bias": 0, "marks": []}}
            b = {k: x[-400:] for k, x in market.group_bars(b, tier).items()}
            times = [int(t) + int(datetime.fromtimestamp(t, NY).utcoffset().total_seconds()) for t in b["date"]]  # charts show New York time
        read = market.read_candles(b)
        for m in read["marks"]:
            m["time"] = times[m["i"]]
        bars = [{"time": t, "open": round(o, 4), "high": round(h, 4), "low": round(l, 4), "close": round(c, 4), "volume": v}
                for t, o, h, l, c, v in zip(times, *(b[k].tolist() for k in "ohlcv"))]
        return {"bars": bars, "read": read}


SECOND_TIERS = [fast.label(s) for s in fast.SECONDS]
service: Service | None = None


async def history(s):
    """The catalyst bots' test on past news. It takes hours, so it resumes after any failure or restart."""
    data.PRIORITY.set(data.HISTORY)
    while True:
        try:
            await s.catalyst.build_history()
            await asyncio.sleep(3600)
        except Exception as e:
            log.exception("catalyst history failed")
            s.catalyst.job = f"Test on past news will retry: {type(e).__name__}: {str(e)[:120]}"
            await asyncio.sleep(120)


async def watch_losses(s):
    """Once a minute in the session, compare every bot's drop with its long test. After hours, note what the new tests say."""
    with s.store.write() as db:
        db.executescript(watch.SCHEMA)
    while True:
        try:
            if s._in_session(datetime.now(NY)):
                await asyncio.to_thread(watch.check, s, _price)
            else:
                await asyncio.to_thread(watch.retest, s)
                await asyncio.to_thread(falls.nightly, s)
        except Exception:
            log.exception("loss watch failed")
        await asyncio.sleep(60 if s._in_session(datetime.now(NY)) else 600)


@asynccontextmanager
async def lifespan(_):
    global service
    service = Service()
    await asyncio.to_thread(service.load)
    stops.mark(service)
    tasks = [asyncio.create_task(service.research_loop()), asyncio.create_task(service.live_loop()), asyncio.create_task(service.fast.clock())]
    if config.ALPACA_KEY:
        tasks += [asyncio.create_task(service.fast.stream()), asyncio.create_task(service.catalyst.loop()), asyncio.create_task(service.index.loop()), asyncio.create_task(service.evening.loop()), asyncio.create_task(service.longer.loop()), asyncio.create_task(service.catalyst_late.loop()), asyncio.create_task(service.stocks.loop()), asyncio.create_task(service.evening_stocks.loop()), asyncio.create_task(watch_losses(service)), asyncio.create_task(service.signals.feed_loop()), asyncio.create_task(service.signals.loop()), asyncio.create_task(service.catalyst.news_loop()), asyncio.create_task(history(service))]
    yield
    for t in tasks:
        t.cancel()
    await service.client.aclose()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def _clean(typed: str) -> str:
    """Phones add spaces and quotes when pasting, and Railway's raw view copies NAME="value"."""
    return typed.strip().removeprefix("DASH_PASSWORD").strip(" \t\r\n=\"'")


def _right(typed: str) -> bool:
    return secrets.compare_digest(_clean(typed).encode(), config.DASH_PASSWORD.strip().encode())


def _pass() -> str:
    """Cookie value for a signed-in browser. Changing the password signs everyone out."""
    return hmac.new(config.DASH_PASSWORD.encode(), b"dashboard sign-in", "sha256").hexdigest()


def _login(note="", code=200):
    return HTMLResponse((WEB / "login.html").read_text().replace("<!--note-->", note), code, headers={"Cache-Control": "no-store"})


@app.middleware("http")
async def password(request: Request, call_next):
    if request.url.path == "/feed.json":  # has its own key, which opens nothing else
        key = request.query_params.get("key", "")
        if request.method != "GET" or not config.FEED_KEY or not secrets.compare_digest(key.encode(), config.FEED_KEY.encode()):
            return Response(status_code=401)
        return await call_next(request)
    if request.url.path in ("/health", "/login") or not config.DASH_PASSWORD:
        return await call_next(request)
    if secrets.compare_digest(request.cookies.get("signed_in", "").encode(), _pass().encode()):
        return await call_next(request)
    try:  # scripts sign in with a header
        user, _, pw = b64decode(request.headers["authorization"].removeprefix("Basic ")).decode().partition(":")
        if user.strip().lower() == config.DASH_USER.lower() and _right(pw):
            return await call_next(request)
    except (KeyError, ValueError):
        pass
    return _login() if request.url.path == "/" else Response(status_code=401)


@app.get("/login")
def login_page():
    return RedirectResponse("/", 303)


@app.post("/login")
async def login(request: Request):
    typed = parse_qs((await request.body())[:2000].decode("utf-8", "replace")).get("password", [""])[0]
    if not config.DASH_PASSWORD or not _right(typed):
        await asyncio.sleep(1)
        note = "That is the variable's name. Paste its value, the text hidden behind the dots in Railway." if typed.strip() == "DASH_PASSWORD" else "That password did not match. Copy the value of DASH_PASSWORD again."
        return _login(note, 401)
    out = RedirectResponse("/", 303)
    out.set_cookie("signed_in", _pass(), max_age=90 * 86400, httponly=True, secure=request.headers.get("x-forwarded-proto") == "https", samesite="lax")
    return out


@app.get("/health")
def health():
    return {"ok": True}


class _HideKeys(logging.Filter):
    """The feed's key is in its address, so requests for it stay out of the log."""
    def filter(self, record):
        return "/feed.json" not in record.getMessage()


logging.getLogger("uvicorn.access").addFilter(_HideKeys())
_feed, _feed_lock = {"at": 0.0, "body": None}, threading.Lock()


@app.get("/feed.json")
def ranking_feed():
    """Paper results for BOBBY's ranking page, at most one minute old."""
    with _feed_lock:
        if time.monotonic() - _feed["at"] > 60 or _feed["body"] is None:
            if not service.desk.bots:
                raise HTTPException(503, "Starting")
            _feed.update(body=json.dumps(feed.build(service, _price), separators=(",", ":"), allow_nan=False), at=time.monotonic())
        return Response(_feed["body"], media_type="application/json", headers={"Cache-Control": "private, max-age=60"})


@app.get("/")
def page():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/charts.js")
def charts():
    return FileResponse(WEB / "charts.js", media_type="text/javascript", headers={"Cache-Control": "max-age=86400"})


def _price(t):
    q = service.quotes.get(t)
    return q["price"] if q else (float(service.daily[t]["c"][-1]) if t in service.daily else None)


def _bot(b, verdict):
    p = _price(b.ticker)
    s, eq = b.s, b.equity(p)
    return {"id": b.id, "ticker": b.ticker, "book": b.book, "strategy": b.rule.name, "how": b.rule.how, "style": b.rule.style, "side": s["side"], "entry": s["entry"], "stop": s["stop"],
            "target": s["target"], "size": s["qty"] * (p or 0), "leverage": s["qty"] * (p or 0) / eq if s["side"] and eq else 0, "liquidation": b.liquidation() if s["side"] and b.book == LEVERAGED_BOOK else 0,
            "equity": eq, "open_pnl": eq - s["base"] if s["side"] else 0, "pnl": eq - config.BOT_CASH, "price": p, "opened": s["opened"] if s["side"] else "", "waiting": {k: v[0] for k, v in s["orders"].items()},
            "verdict": verdict, "sessions": s["sessions"], **b.info}


@app.get("/api/state")
def state():
    s, now = service, datetime.now(NY)
    verdicts = s.desk.verdicts()
    bots = [_bot(b, verdicts[b.id]) for b in s.desk.bots if b.core]
    trial = [b.equity(_price(b.ticker)) for b in s.desk.bots if not b.core]
    trades = s.store.rows("select t.*, b.strategy, b.book from trades t join bots b on b.id=t.bot where b.core=1 order by t.id desc limit 60")
    for t in trades:
        t["strategy"] = BY_ID[t["strategy"]].name
    totals = s.store.rows("select count(*) n, coalesce(sum(pnl>0),0) won, coalesce(sum(pnl),0) pnl from trades where bot in (select id from bots where core=1)")[0]
    curve = s.store.rows("select ts, value from equity where bot=0 order by ts")
    curve = curve[::max(1, len(curve) // 600)] + (curve[-1:] if len(curve) > 600 else [])
    heat = []
    if s.universe is not None:
        for r in s.universe.head(60).itertuples():
            q = s.quotes.get(r.ticker)
            if q:
                heat.append({"ticker": r.ticker, "change": q["price"] / q["prev"] - 1, "price": q["price"]})
    bench = s.store.get("benchmark")
    is_open = market.is_session(now.date()) and market.hours(now.date())[0] <= now < market.hours(now.date())[1]
    return JSONResponse({"now": now.isoformat(), "open": is_open, "next_open": market.next_open(now).isoformat(), "status": s.status, "cash": config.BOT_CASH, "bots": bots, "trades": trades,
                         "totals": totals, "trial": {"bots": len(trial), "pnl": sum(trial) - config.BOT_CASH * len(trial), "ahead": sum(e > config.BOT_CASH + 1e-6 for e in trial), "behind": sum(e < config.BOT_CASH - 1e-6 for e in trial)}, "curve": curve, "heat": heat, "benchmark": _price("SPY") / bench["start"] - 1 if bench and _price("SPY") else None,
                         "summary": s.store.get("summary"), "events": s.store.rows("select ts,kind,text from events order by id desc limit 30"), "news": s.news[:25]})


@app.get("/api/candles/{ticker}")
async def candles(ticker: str, tier: str = "5m"):
    if tier not in market.TIERS and tier not in SECOND_TIERS:
        raise HTTPException(400)
    return await service.candles(ticker.upper(), tier)


def _live_rows():
    trades = {r["bot"]: r for r in service.store.rows("select bot, count(*) n, sum(pnl>0) won from trades group by bot")}
    out = []
    for b in service.desk.bots:
        i, t = b.info, trades.get(b.id, {"n": 0, "won": 0})
        out.append({"ticker": b.ticker, "strategy": b.rule.name, "style": b.rule.style, "book": b.book, "stopped": b.stopped, "passed_all_checks": b.core, "beats_spy": bool(i.get("beats_spy")), "over_spy_pnl": round((i["full_ret"] - i.get("spy_full", 0)) * config.BOT_CASH), "over_spy_this_year": round((i["recent_ret"] - i.get("spy_recent", 0)) * config.BOT_CASH), "spy_max_drop_pct": round(i.get("spy_full_mdd", 0) * 100), "live_pnl": round(b.equity(_price(b.ticker)) - config.BOT_CASH, 2),
                    "live_trades": t["n"], "live_won": t["won"], "in_trade": {1: "long", -1: "short", 0: ""}[b.s["side"]], "test_pnl": round(i["full_ret"] * config.BOT_CASH), "this_year_pnl": round(i["recent_ret"] * config.BOT_CASH),
                    "holding_pnl": round(i["hold_full"] * config.BOT_CASH), "sharpe": i["full_sharpe"], "max_drop_pct": round(i["full_mdd"] * 100), "risk": i["risk"], "prospects": i["prospects"], "backtest_trades": int(i["full_trades"])})
    return out


@app.get("/api/live")
def live(sort: str = "live_pnl", q: str = "", group: str = "", offset: int = 0, limit: int = 50):
    """Every bot that made money in both periods, with its live paper result."""
    every = _live_rows()
    counts = {"all": len(every), "beats_spy": sum(r["beats_spy"] for r in every), "passed_all_checks": sum(r["passed_all_checks"] for r in every), "stopped": sum(bool(r["stopped"]) for r in every)}
    rows = [r for r in every if (group not in counts or group == "all" or r[group]) and (not q or q.upper() == r["ticker"] or q.lower() in r["strategy"].lower())]
    if rows and sort not in rows[0]:
        raise HTTPException(400)
    rows.sort(key=lambda r: (r[sort], r["test_pnl"]), reverse=sort != "risk")
    return {"total": len(rows), "rows": rows[offset:offset + min(limit, 200)], "counts": counts}


@app.get("/api/profitable.csv")
def profitable():
    return Response(pd.DataFrame(_live_rows()).sort_values(["beats_spy", "passed_all_checks", "test_pnl"], ascending=False).to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="profitable-bots.csv"'})


@app.get("/api/fast")
def fast_bots(sort: str = "live_pnl", q: str = "", candle: str = "", group: str = "", offset: int = 0, limit: int = 50):
    """Bots on 5-second to 4-hour candles that made money in both test periods, with live paper results."""
    rows = every = service.fast.rows()
    if rows and sort not in rows[0]:
        raise HTTPException(400)
    rows = [r for r in rows if (group not in ("beats_spy", "stopped", "running") or (not r["stopped"] if group == "running" else r[group])) and (not candle or r["candle"] == candle) and (not q or q.upper() == r["ticker"] or q.lower() in r["strategy"].lower())]
    rows.sort(key=lambda r: (r[sort], r["recent_pnl"]), reverse=True)
    live = {}
    for r in every:
        x = live.setdefault((r["candle"], r["book"]), {"bots": 0, "ahead": 0, "behind": 0, "pnl": 0.0, "trades": 0})
        x["bots"] += 1; x["ahead"] += r["live_pnl"] > 0; x["behind"] += r["live_pnl"] < 0; x["pnl"] += r["live_pnl"]; x["trades"] += r["live_trades"]
    sizes = [s | {"live": live.get((s["candle"], s["book"]))} for s in service.store.get("fast_summary", [])]
    return {"total": len(rows), "counts": {"all": len(every), "beats_spy": sum(r["beats_spy"] for r in every), "running": sum(not r["stopped"] for r in every), "stopped": sum(bool(r["stopped"]) for r in every)}, "rows": rows[offset:offset + min(limit, 200)], "sizes": sizes, "stream": service.fast.state, "latency": service.fast.latency}


@app.get("/api/fast.csv")
def fast_csv():
    return Response(pd.DataFrame(service.fast.rows()).to_csv(index=False), media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="fast-candle-bots.csv"'})


def _plain(x):
    """Numbers that do not exist, such as an average of nothing, become null. JSON has no other way to say so."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return None if isinstance(x, float) and not np.isfinite(x) else x


def _catalyst_rows():
    d = service.catalyst
    path = d.folder / "results.pkl"
    tested = pd.read_pickle(path).set_index("plan").to_dict("index") if path.exists() else {}
    out = []
    for k, b in d.bots.items():
        s, t = b.s, tested.get(k, {})
        out.append({"id": k, "name": b.plan.name, "live_pnl": round(b.equity(d.prices) - catalyst.CASH, 2), "live_trades": s["trades"], "live_won": s["won"], "open": [{"ticker": t, "qty": p["qty"], "entry": p["entry"], "stop": p["stop"], "target": None if p["half"] else p["target"], "why": p["why"]} for t, p in s["open"].items()],
                    "stopped": "in a review" if b.stopped else "until you restart it" if s["halted"] else "for today" if s["halted_day"] else "", "beats_spy": bool(t.get("beats_spy")), "profitable": bool(t.get("profitable")), "over_spy": (t["full_pnl"] - t["full_spy"]) if t.get("full_spy") is not None else None, "over_spy_this_year": (t["recent_pnl"] - t["recent_spy"]) if t.get("recent_spy") is not None else None, **{f"{w}_{f}": t.get(f"{w}_{f}") for w in ("prior", "recent", "full") for f in ("pnl", "trades", "win", "r", "mdd", "halted")}})
    return out


@app.get("/api/catalyst")
def catalyst_bots(sort: str = "live_pnl", group: str = "", offset: int = 0, limit: int = 25, q: str = ""):
    d, rows = service.catalyst, _catalyst_rows()
    if sort not in ("live_pnl", "live_trades", "prior_pnl", "recent_pnl", "full_pnl", "full_r"):
        raise HTTPException(400)
    choices = catalyst.by_choice([{k: r[k] for k in ("id", "live_pnl", "prior_pnl", "recent_pnl", "full_r", "full_trades")} for r in rows])
    total = {"bots": len(rows), "pnl": sum(r["live_pnl"] for r in rows), "ahead": sum(r["live_pnl"] > 0 for r in rows), "behind": sum(r["live_pnl"] < 0 for r in rows), "open": sum(len(r["open"]) for r in rows), "stopped": sum(bool(r["stopped"]) for r in rows)}
    total |= {"profitable": sum(r["profitable"] for r in rows), "beats_spy": sum(r["beats_spy"] for r in rows)}
    rows = [r for r in rows if group not in ("beats_spy", "profitable") or r[group]]
    rows = [r for r in rows if q.lower() in r["name"].lower() or any(q.upper() == p["ticker"] for p in r["open"])]
    rows.sort(key=lambda r: (r[sort] if r[sort] is not None else -1e9, r["full_pnl"] or 0), reverse=True)
    return _plain({"total": total, "matching": len(rows), "rows": rows[offset:offset + min(limit, 200)], "choices": choices, "watchlist": d.watchlist()[:40], "morning": service.store.get("cat_watchlist"), "alerts": service.store.rows("select ts, text from events where kind='Catalyst' order by id desc limit 40"),
            "days": service.store.rows("select * from cat_days order by day desc limit 30"), "status": d.status, "job": d.job, "weak": d.weak, "summary": service.store.get("cat_summary"), "tested": (service.store.get("cat_tested") or [0, 0])[1]})


_working = {}


def _overnight(key, tag, work):
    """A long calculation, done once per data version in the background and kept. Never while the market is open."""
    done = service.store.get(key)
    if done and done["tag"] == tag:
        return done
    task = _working.get(key)
    if task and not task.done():
        return {"status": "Working"}
    if task and task.exception():
        _working.pop(key)
        raise HTTPException(500, f"{type(task.exception()).__name__}: {str(task.exception())[:200]}")
    if service._in_session(datetime.now(NY)):
        raise HTTPException(409, "The market is open")

    async def run():
        service.store.set(key, {"tag": tag, "result": await asyncio.to_thread(work)})
    _working[key] = asyncio.create_task(run())
    return {"status": "Started"}


@app.get("/api/catalyst/anatomy")
async def catalyst_anatomy():
    """Where the catalyst trades make and lose money, beside random entry times."""
    from .anatomy import dissect
    from .catalyst_desk import _load

    def work():
        now, files = datetime.now(NY), []
        y, m = now.year, now.month
        for _ in range(84):
            path = service.catalyst._days_file(y, m)
            files += [path] if path.exists() else []
            y, m = (y, m - 1) if m > 1 else (y - 1, 12)
        return dissect(_load(files))
    return _plain(_overnight("cat_anatomy", service.store.get("cat_tested"), work))


@app.get("/api/fast/luck")
async def fast_luck():
    """The 45-minute to 4-hour bots' test on real and on scrambled prices."""
    return _plain(_overnight("fast_luck", "2026-12-30", lambda: fast.luck(service.fast.folder)))


@app.get("/api/news")
def news_bots():
    """One bot per news signal, the bot that needs sources to agree, and the one that buys at random times."""
    return _plain(service.signals.page())


@app.get("/api/stocks")
def stock_bots():
    """The stock portfolios, the one on trial, and the random portfolios it is measured against."""
    return _plain(service.stocks.page())


@app.get("/api/stocks/preview")
async def stock_preview():
    """What every portfolio would hold if it decided at the last close. Changes nothing. It downloads for some minutes."""
    async def run():
        from .stock_desk import VARIANTS, cut, prepare, weights
        now = datetime.now(NY)
        last = service._last_done(now)
        d = prepare(cut(await service.stocks.history(last), market.as_int(last)))
        out = {i: await asyncio.to_thread(lambda v=v: weights(d, v)[0]) for i, v in VARIANTS.items()}
        service.store.set("stocks_preview", {"tag": market.as_int(last), "result": out, "stocks": len(d["ids"])})
    done, task = service.store.get("stocks_preview"), _working.get("preview")
    if done and done["tag"] == market.as_int(service._last_done(datetime.now(NY))):
        return done
    if task and task.done() and task.exception():
        _working.pop("preview")
        raise HTTPException(500, str(task.exception())[:200])
    if not task or task.done():
        if service._in_session(datetime.now(NY)):
            raise HTTPException(409, "The market is open")
        _working["preview"] = asyncio.create_task(run())
    return {"status": "Working"}


@app.post("/api/index/start/{rule}")
def index_start(rule: str):
    try:
        service.index.start(rule)
    except KeyError:
        raise HTTPException(404)
    return {"ok": True}


@app.get("/api/requests")
def requests():
    """How the shared Alpaca queue is doing."""
    return data.GATE.report()


@app.get("/api/index")
def index_bots():
    """The fixed set of fund strategies meant to beat the S&P 500."""
    return service.index.page()


@app.get("/api/evening-stocks")
def evening_portfolios():
    """Stock portfolios that trade the evening they decide."""
    return _plain(service.evening_stocks.page())


@app.get("/api/catalyst-late")
def late_catalyst_bots():
    """Catalyst bots that also trade early and in the evening."""
    return _plain(service.catalyst_late.page())


@app.get("/api/longer")
def longer_bots():
    """Fast bots that also trade early and after hours."""
    return _plain(service.longer.page())


@app.get("/api/evening")
def evening_bots():
    """Evening copies of the fund strategies ChatGPT approved on 2027-01-01."""
    return _plain(service.evening.page())


@app.get("/api/catalyst.csv")
def catalyst_csv():
    return Response(pd.DataFrame([r | {"open": ", ".join(p["ticker"] for p in r["open"])} for r in _catalyst_rows()]).to_csv(index=False), media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="catalyst-bots.csv"'})


@app.get("/api/catalyst/news/{month}")
def catalyst_news(month: str, n: int = 200):
    """A sample of past headlines and how they were read, for checking the reader."""
    import gzip
    from .catalyst_desk import read_rows
    whole, raw = service.catalyst.folder / f"raw_{int(month)}.json.gz", []
    for path in [whole] if whole.exists() else sorted(service.catalyst.folder.glob(f"rawpart_{int(month)}*.json.gz")):
        with gzip.open(path, "rt") as f:
            x = json.load(f)
        raw += x["rows"] if path == whole else x[0]
    names = service.catalyst.names or {}
    if n < 0:  # a sample of everything, read or not, for grading the reader
        some = [r for r in raw if names.get(r[1])]
        return {"rows": [[ts, s, catalyst.read_headline(t, s, names[s]), t, names[s]] for ts, s, t in some[::max(1, len(some) // -n)]]}
    rows = read_rows(raw, names)
    return {"stories": len(raw), "kept": len(rows), "rows": rows[::max(1, len(rows) // n)]}


@app.get("/api/alerts")
def loss_alerts():
    """Bots that fell further live than in their long test, and what that test says when run again."""
    return _plain(watch.page(service))


@app.post("/api/falls")
async def fifty_percent_rule(stopped: str = "", all: bool = False):
    """Check long tests against the 50% rule: the bots stopped for one reason, or every bot (kept for GET /api/falls)."""
    ids = None if all else {f"{r['kind']}:{r['bot']}" for r in service.store.rows("select kind, bot from stops where reason=?", stopped)}
    out = await asyncio.to_thread(falls.run, service, ids)
    if all:
        falls.save(service, out)
        return {"checked": len(out)}
    names = {f"daily:{b.id}": f"{b.ticker} {b.rule.name} {b.book}" for b in service.desk.bots} | {f"fast:{b.id}": f"{b.ticker} {fast.label(b.size)} {b.rule.name.replace("-day", "-candle")} {b.book}" for b in service.fast.bots}
    return _plain({k: v | {"name": names[k]} for k, v in out.items()})


@app.get("/api/falls")
def falls_kept():
    return service.store.get("falls", {})


@app.get("/api/falls.csv")
def falls_list():
    """Every daily and fast bot against the 50% rule, with its slowest recovery."""
    kept, out, pc = service.store.get("falls", {}), [], lambda x: None if x is None else round(100 * x, 1)
    for kind, bots in (("daily", service.desk.bots), ("fast", service.fast.bots)):
        for b in bots:
            r = kept.get(f"{kind}:{b.id}")
            if r:
                p, f = _price(b.ticker) if kind == "daily" else service.fast.last.get(b.ticker, (None,))[0], r.get("slowest") or {}
                out.append({"group": kind, "id": b.id, "ticker": b.ticker, "candle": "daily" if kind == "daily" else fast.label(b.size), "strategy": b.rule.name if kind == "daily" else b.rule.name.replace("-day", "-candle"), "book": b.book, "result": "on hold, too early to say" if r["early"] else "on hold" if r["hold"] else "passes by the S&P 500 exception" if r["excepted"] else "passes",
                            "worst_fall_pct": round(100 * r["worst"], 1), "times_down_50": r["falls"], "slowest_fell_50_on": f.get("hit"), "back_at_high_on": f.get("back"), "days_to_recover": f.get("days") if f.get("back") else None, "that_fall_pct": pc(f.get("fall")), "sp500_fall_pct": pc(f.get("spy_fall")), "return_at_one_year_pct": pc(f.get("year")), "sp500_return_at_one_year_pct": pc(f.get("spy_year")), "near_miss": "briefly ahead" if f.get("briefly") else "", "return_a_year_after_50_mark_pct": pc(f.get("year_hit")), "sp500_same_year_pct": pc(f.get("spy_year_hit")), "test_pnl": r["pnl"], "sp500_pnl_same_dates": r.get("spy_pnl"), "live_pnl": round(b.equity(p) - config.BOT_CASH, 2), "holding": bool(b.s["side"]), "stopped": b.stopped})
    return Response(pd.DataFrame(out).to_csv(index=False), media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="fifty-percent-rule.csv"'})


@app.get("/api/stops")
def stopped_bots():
    """Figures per group, for stopped and running bots, with bots that missed a session."""
    return _plain(stops.report(service, _price))


@app.post("/api/stops/apply")
def stop_bots():
    return {"stopped": stops.apply(service, _price)}


@app.post("/api/stops/hold")
def hold_bot(kind: str, bot: str, reason: str):
    """Keep one bot, or a fund or stock portfolio by its id, from trading."""
    try:
        return {"held": stops.hold(service, kind, bot, reason)}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/stops/undo")
def undo_stop(reason: str = "", kind: str = "", bot: str = ""):
    """Let a whole group, named by its reason, or one bot trade again."""
    try:
        return {"restarted": stops.undo(service, reason, kind, bot)}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/catalyst/resume/{plan}")
def catalyst_resume(plan: str):
    """The manual green light after a bot is down 67% from its best value."""
    if plan not in service.catalyst.bots:
        raise HTTPException(404)
    service.catalyst.resume(plan)
    return {"ok": True}


@app.get("/api/audit")
def data_audit():
    """Price-history digest and result checks from the latest run."""
    if service.audit is None:
        if service.results is None:
            raise HTTPException(404)
        service.audit = audit(service.universe, service.daily, service.results)
    return service.audit


SORTS = {"full_ret", "recent_ret", "full_sharpe", "full_mdd", "risk", "prospects", "score", "full_trades"}


@app.get("/api/rank")
def rank(book: str = LONG_BOOK, sort: str = "full_ret", winners: bool = False, q: str = "", style: str = "", offset: int = 0, limit: int = 50):
    df = service.results
    if df is None or "confirmed" not in df:
        return {"total": 0, "rows": []}
    if sort not in SORTS:
        raise HTTPException(400)
    df = df[df.book == book]
    if winners:
        df = df[df.winner]
    if style:
        df = df[df.strategy.str.startswith("D" if style == "day" else "S")]
    if q:
        names = [s.id for s in STRATEGIES if q.lower() in s.name.lower()]
        df = df[(df.ticker == q.upper()) | df.strategy.isin(names)]
    total = len(df)
    df = df.sort_values(sort, ascending=sort in ("risk", "full_mdd")).iloc[offset:offset + min(limit, 200)]
    cols = ["ticker", "strategy", "pnl_rank", "full_ret", "recent_ret", "full_sharpe", "full_mdd", "full_trades", "full_win", "risk", "prospects", "score", "winner", "hold_full", "five_ret", "confirmed"]
    rows = df[cols].replace({np.nan: None}).to_dict("records")
    for r in rows:
        r["name"], r["style"] = BY_ID[r["strategy"]].name, BY_ID[r["strategy"]].style
    return {"total": total, "rows": rows}
