"""Runs the catalyst bots: news sweeps, the morning watchlist, live 5-minute checks, and the test on past news."""
import asyncio
import gzip
import json
import logging
import pickle
import re
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from multiprocessing import get_context

import httpx
import numpy as np
import pandas as pd

from . import catalyst as cat, falls, filings
from . import config, data, market
from .config import NY

log = logging.getLogger("catalyst")
VERSION = 2
NEWS_FROM = (2026, 5)  # the first full month our news feed covers; before it, earnings dates come from the SEC
IEX_FROM = (2020, 9)  # the live feed has no complete month before this
MONTHS = 84
NEWS = "https://data.alpaca.markets/v1beta1/news"
FUNDS = re.compile(r"\b(ETF|ETN|ETNs|ProShares|Direxion|2X|3X|1\.5X|Leveraged|iShares|SPDR|Fund|Warrants?|Preferred|Units?|Rights?|Notes|Bitcoin Trust|Ethereum Trust|Grayscale|Tradr|GraniteShares|Defiance|YieldMax|T-Rex)\b", re.I)
SCHEMA = """
create table if not exists cat_bots(plan text primary key, state text);
create table if not exists cat_trades(id integer primary key, plan text, ticker text, qty real, entry real, exit real, opened text, closed text, pnl real, reason text, why text, r real);
create table if not exists cat_days(day text primary key, pnl real, up integer, down integer, trades integer, spy real, qqq real);
"""


def bars_by_slot(rows, n, scale=1.0, opens=570) -> dict | None:
    """Alpaca 5-minute rows as n slots from `opens` (minutes after midnight, New York; 9:30 unless told otherwise). A slot without a trade repeats the last price with no volume."""
    x = {k: np.full(n, np.nan) for k in "ohlcw"} | {"v": np.zeros(n)}
    for r in rows:
        t = datetime.fromisoformat(r["t"].replace("Z", "+00:00")).astimezone(NY)
        i = (t.hour * 60 + t.minute - opens) // 5
        if 0 <= i < n:
            for k, f in zip("ohlcw", ("o", "h", "l", "c", "vw")):
                x[k][i] = r[f] * scale
            x["v"][i] = r["v"] / scale
    if np.isnan(x["c"]).all():
        return None
    c = pd.Series(x["c"]).ffill().bfill().to_numpy(copy=True)
    first = np.flatnonzero(~np.isnan(x["o"]))[0]
    c[:first] = x["o"][first]
    return {k: np.where(np.isnan(x[k]), c, x[k]) for k in "ohlcw"} | {"v": x["v"], "first": int(first)}


class Pace:
    """Patient requests: waits out rate limits and network trouble. The shared queue in data.py spaces them."""

    async def get(self, client, url, params):
        while True:
            try:
                r = await client.get(url, params=params, headers=data._alpaca_headers(), timeout=60)
            except httpx.TransportError:
                await asyncio.sleep(3)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                await asyncio.sleep(5)
                continue
            r.raise_for_status()
            return await asyncio.to_thread(json.loads, r.content)

    async def pages(self, client, url, params):
        token = None
        while True:
            body = await self.get(client, url, params | ({"page_token": token} if token else {}))
            yield body
            token = body.get("next_page_token")
            if not token:
                return


def read_rows(raw, names) -> list:
    """[time, symbol, reading, headline] for the headlines that say something about a listed company."""
    return [[ts, s, reading, title] for ts, s, title in raw if names.get(s) and (reading := cat.read_headline(title, s, names[s]))]


async def fetch_news(pace, client, start, end) -> tuple:
    """Every headline about a single stock in a time range, [time, symbol, headline], and how many stories there were."""
    out, seen = [], 0
    async for body in pace.pages(client, NEWS, {"start": start.isoformat(), "end": end.isoformat(), "limit": 50, "sort": "asc"}):
        for n in body.get("news") or []:
            seen += 1
            names = [s for s in n.get("symbols") or [] if s != "GOOG"]
            if len(names) != 1:  # with two or more it is unclear whose good news it is
                continue
            if n.get("headline"):
                ts = datetime.fromisoformat(max(n["created_at"], n.get("updated_at") or "").replace("Z", "+00:00")).timestamp()  # a revised story counts from its revision
                out.append([ts, names[0], n["headline"][:200]])
    return out, seen


async def fetch_bars(pace, client, symbols, timeframe, start, end, adjustment="raw", feed="sip") -> dict:
    out = {}
    for i in range(0, len(symbols), 100):
        async for body in pace.pages(client, f"{data._ALPACA}/bars", {"symbols": ",".join(symbols[i:i + 100]), "timeframe": timeframe, "start": start.isoformat(), "end": end.isoformat(), "limit": 10000, "adjustment": adjustment, "feed": feed}):
            for s, rows in (body.get("bars") or {}).items():
                out.setdefault(s, []).extend(rows)
    return out


# ---------------------------------------------------------------- the test on past news

def _load(files):
    days = []
    for f in files:
        with gzip.open(f, "rb") as z:
            days += pickle.load(z)
    days.sort(key=lambda d: d["day"])
    by = {d["day"]: d for d in days}
    for d in days:  # hand each later session the candles of stocks bought earlier
        for (later, s), b in d.pop("follow_out").items():
            if later in by:
                by[later]["follow"][d["day"], s] = b
    return days


def _test(job):
    files, plans, this_year, seed, spy = job
    days = _load(files)
    setups = {d["day"]: d["setups"] for d in days}
    if seed is not None:
        setups = cat.random_entries(days, setups, seed)
    when, out = np.array([falls._ordinal(d["day"]) for d in days]), []
    for p in plans:
        plan, row = cat.BY_ID[p], {"plan": p}
        for name, part in (("full", days), ("prior", [d for d in days if d["day"] < this_year]), ("recent", [d for d in days if d["day"] >= this_year])):
            r = cat.run(plan, part, setups)
            c = np.concatenate([[cat.CASH], r["curve"]])
            if name == "full":
                whole = c
            rs = [x[9] for x in r["log"]]
            row |= {f"{name}_pnl": c[-1] - cat.CASH, f"{name}_trades": len(rs), f"{name}_win": float(np.mean([x[6] > 0 for x in r["log"]])) if rs else 0.0, f"{name}_r": float(np.mean(rs)) if rs else 0.0,
                    f"{name}_rsd": float(np.std(rs)) if rs else 0.0, f"{name}_mdd": float((1 - c / np.maximum.accumulate(c)).max()), f"{name}_halted": r["halted"]}
        if spy is not None and row["full_trades"]:
            r = falls.judge(np.append(when[0] - 1, when), whole, spy)
            row |= {"rule": "too early to say" if r["early"] else "on hold" if r["hold"] else "passes", "slowest": falls.key(r)}
        out.append(row)
    return out


def _every_trade(job):
    """[plan, year, day, R] of every trade with the account topped up daily, so later years count as much as early ones."""
    files, plans, seed = job
    days = _load(files)
    setups = {d["day"]: d["setups"] for d in days}
    if seed is not None:
        setups = cat.random_entries(days, setups, seed)
    out = []
    for p in plans:
        for x in cat.run(cat.BY_ID[p], days, setups, refill=True)["log"]:
            day = x[4][0]
            out.append([p, day // 10000, day, x[9]])
    return out


def trade_quality(real: pd.DataFrame, luck: list) -> list:
    """Average result per trade in units of risk, by year and catalyst. The error treats each day as one observation,
    because the bots trade the same stocks. luck: the same table for random entries, one a seed."""
    out = []

    def row(kind, label, r, l):
        by = r.groupby("day").r.agg(["sum", "count"])
        mean = by["sum"].sum() / by["count"].sum()
        error = float(np.sqrt(((by["sum"] - mean * by["count"]) ** 2).sum()) / by["count"].sum())
        chance = [float(x.r.mean()) for x in l if len(x)]
        out.append({"kind": kind, "label": label, "r": float(mean), "error": error, "days": len(by), "trades": len(r) / r.plan.nunique(), "random": float(np.mean(chance)) if chance else None, "random_range": [min(chance), max(chance)] if chance else None})
    kind = real.plan.map(lambda p: cat.BY_ID[p].catalyst)
    main = real[(kind == "any") & real.plan.isin(luck[0].plan.unique())]
    row("all", "All years", main, luck)
    for y in sorted(main.year.unique()):
        row("year", str(y), main[main.year == y], [x[x.year == y] for x in luck])
    for k in cat.KINDS | {"aplus": "A+ only"}:
        if (kind == k).any():
            row("catalyst", (cat.KINDS | {"aplus": "A+ only"})[k], real[kind == k], [])
    return out


def test_plans(files, workers=4) -> tuple:
    this_year = int(sorted(f.name for f in files)[-1][5:9]) * 10000
    ids = [p.id for p in cat.PLANS]
    spy = data.load_daily()["SPY"]
    index_line = np.array([falls._ordinal(d) for d in spy["date"]]), np.asarray(spy["c"], float)
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        df = pd.DataFrame([r for part in pool.map(_test, [(files, ids[i::workers * 2], this_year, None, index_line) for i in range(workers * 2)]) for r in part])
        few = [p.id for p in cat.PLANS if p.entry == "both" and p.catalyst == "any" and p.size == 1.0]
        luck = [pd.DataFrame(r) for r in pool.map(_test, [(files, few, this_year, seed, None) for seed in range(20)])]
        cols = ["plan", "year", "day", "r"]
        whole = pd.DataFrame([r for part in pool.map(_every_trade, [(files, ids[i::workers * 2], None) for i in range(workers * 2)]) for r in part], columns=cols)
        chance = [pd.DataFrame(r, columns=cols) for r in pool.map(_every_trade, [(files, few, seed) for seed in range(20)])]
    spy, index = data.load_daily()["SPY"], {}
    days = [d["day"] for d in _load(files)]
    for name, part in (("full", days), ("prior", [d for d in days if d < this_year]), ("recent", [d for d in days if d >= this_year])):
        if part:
            a, z = np.searchsorted(spy["date"], part[0]), np.searchsorted(spy["date"], part[-1], "right")
            c = spy["c"][max(a - 1, 0):z]
            index[name] = [float(c[-1] / c[0] - 1), float((1 - c / np.maximum.accumulate(c)).max())]
            df[f"{name}_spy"] = index[name][0] * cat.CASH
        else:
            df[f"{name}_spy"] = np.nan
    df["beats_spy"] = (df.prior_pnl > df.prior_spy) & (df.recent_pnl > df.recent_spy) & (df.prior_trades >= 5) & (df.recent_trades >= 5)
    df["profitable"] = (df.prior_pnl > 0) & (df.recent_pnl > 0)
    real = df[df.plan.isin(few)]
    best = df[df.prior_trades >= 30].nlargest(20, "prior_pnl")
    return df, {"per_trade": trade_quality(whole, chance), "spy": index, "beats_spy": int(df.beats_spy.sum()), "profitable": int(df.profitable.sum()), "signal_r": float(real.full_r.mean()), "random_r": [float(x.full_r.mean()) for x in luck], "signal_pnl": float(real.full_pnl.mean()), "random_pnl": [float(x.full_pnl.mean()) for x in luck],
                "best_before": float(best.prior_pnl.mean()), "best_after": float(best.recent_pnl.mean()), "best_after_up": float((best.recent_pnl > 0).mean()), "all_after": float(df.recent_pnl.mean()), "all_after_up": float((df.recent_pnl > 0).mean())}


# ---------------------------------------------------------------- live

class CatalystDesk:
    def __init__(self, store, folder):
        self.store, self.folder = store, folder
        with store.write() as db:
            db.executescript(SCHEMA)
        saved = {r["plan"]: json.loads(r["state"]) for r in store.rows("select * from cat_bots")}
        self.bots = {p.id: cat.Account(p, saved.get(p.id)) for p in cat.PLANS}
        self.saved = {k: json.dumps(v) for k, v in saved.items()}
        self.news, self.swept, self.stats, self.prices = {}, None, {}, {}
        self.bars, self.bar_done, self.looked, self.names = {}, -1, -1, None
        self.seen = store.get("cat_seen", 0.0)  # every trade up to this moment has reached the bots
        self.status, self.job = "Starting", ""
        self.pace = self.slow = Pace()
        self.weak = self.filings = None
        self.test_feed, self.curves = "sip", {}  # the research run uses the live feed (iex) and the volume pattern of the year before
        self.archive = lambda start, end: []  # published headlines from before our own feed, [time, symbol, headline]

    # ---- information

    async def sweep(self, client, now):
        """Read every headline since yesterday's close, then only new ones."""
        d = now.date()
        today = d if market.is_session(d) and now < market.hours(d)[1] else market.next_open(now).date()
        since = market.hours(market.previous_session(today))[1]
        if self.swept is None or self.swept < since:
            self.swept, self.news, self.stats = since, {}, {}
        end = datetime.now(NY)
        rows, _ = await fetch_news(self.pace, client, self.swept - timedelta(minutes=2), end)
        for ts, s, reading, title in read_rows(rows, await self._asset_names(client)):
            if ts >= since.timestamp() and [ts, title] not in [x[:1] + x[2:] for x in self.news.get(s, [])]:
                self.news.setdefault(s, []).append([ts, reading, title])
        self.swept = end
        want = [s for s, x in self.news.items() if s not in self.stats and cat.catalysts([y[:2] for y in x], end.timestamp())]
        if want:
            await self._add_stats(client, want, today)

    async def _asset_names(self, client):
        if self.names is None:
            out = {}
            for status in ("active", "inactive"):
                for a in await self.pace.get(client, "https://paper-api.alpaca.markets/v2/assets", {"status": status, "asset_class": "us_equity"}):
                    out.setdefault(a["symbol"], a.get("name") or "")
            self.names = out
        return self.names

    async def _add_stats(self, client, symbols, today):
        """Yesterday's close, 20-day average price and volume, and the last earnings report, for stocks that qualify."""
        names = await self._asset_names(client)
        done = dict.fromkeys(symbols)  # None marks a stock that does not qualify
        symbols = [s for s in symbols if s in names and not FUNDS.search(names[s])]
        if not symbols:
            self.stats |= done
            return
        begin, end = datetime.combine(today - timedelta(days=45), datetime.min.time(), NY), min(datetime.combine(today, datetime.min.time(), NY), datetime.now(NY)) - timedelta(minutes=16)
        full = await fetch_bars(self.pace, client, symbols, "1Day", begin, end, "split")
        good = [s for s, r in full.items() if len(r) >= 20 and r[-1]["c"] >= cat.MIN_PRICE and np.mean([x["v"] for x in r[-20:]]) >= cat.MIN_VOLUME]
        if not good:
            self.stats |= done
            return
        sessions, d = set(), today
        for _ in range(20):
            d = market.previous_session(d)
            sessions.add(d.isoformat())
        iex = await fetch_bars(self.pace, client, good, "1Day", begin, end, "split", "iex")
        for s in good:
            if {x["t"][:10] for x in full[s][-20:]} != sessions:  # suspended or newly listed
                continue
            r, e = full[s][-20:], [x["v"] for x in iex.get(s, [])[-20:]]
            if len(e) < 15:
                continue
            old = 999
            async for body in self.pace.pages(client, NEWS, {"symbols": s, "start": (begin - timedelta(days=15)).isoformat(), "end": end.isoformat(), "limit": 50, "sort": "desc"}):
                hit = [n for n in body.get("news") or [] if len(set(n["symbols"]) - {"GOOG"}) == 1 and "report" in cat.read_headline(n["headline"], s, (self.names or {}).get(s, ""))]
                if hit:
                    old = (today - datetime.fromisoformat(hit[0]["created_at"].replace("Z", "+00:00")).astimezone(NY).date()).days
                    break
            done[s] = {"prev": r[-1]["c"], "sma20": float(np.mean([x["c"] for x in r])), "adv": float(np.mean([x["v"] for x in r])), "feed_adv": float(np.mean(e)), "last_report": old, "name": names[s]}
        self.stats |= done

    # ---- trading

    def held(self):
        return {t for b in self.bots.values() for t in b.s["open"]}

    async def _splits(self, client, d):
        """Rescale positions held into a split, using yesterday's close before and after Alpaca's adjustment."""
        held = sorted(self.held())
        if not held:
            return
        begin, end = datetime.combine(d - timedelta(days=6), datetime.min.time(), NY), datetime.combine(d, datetime.min.time(), NY) - timedelta(minutes=16)
        raw, adj = [await fetch_bars(self.pace, client, held, "1Day", begin, end, a) for a in ("raw", "split")]
        for t in held:
            k = raw[t][-1]["c"] / adj[t][-1]["c"] if raw.get(t) and adj.get(t) else 1
            k = next((r for r in (round(k), 1 / max(round(1 / k), 1), round(2 * k) / 2) if r and abs(k / r - 1) < 0.01), k)  # undo rounding in the prices
            if abs(k - 1) > 0.01:
                for b in self.bots.values():
                    if x := b.s["open"].get(t):
                        x.update({f: x[f] / k for f in ("entry", "stop", "risk", "target", "mark", "high")}, first=x["first"] * k)
                        whole = int(x["qty"] * k + 1e-6)
                        b.s["settled"] += (x["qty"] * k - whole) * x["mark"]  # brokers pay cash for the fraction
                        x["back"] += (x["qty"] * k - whole) * x["mark"]
                        x["qty"] = whole
                        if not whole:
                            del b.s["open"][t]

    async def _start_day(self, client, d):
        if self.store.get("cat_day") != d.isoformat():
            await self._splits(client, d)
            missed = self.store.get("cat_day") and self.store.get("cat_closed") != market.previous_session(d).isoformat()
            for b in self.bots.values():
                for x in b.s["open"].values() if missed else ():  # the service was down at the last close
                    x["sell"] = not (b.plan.hold and x["can_hold"] and x["nights"] < cat.MAX_NIGHTS and x["mark"] >= x["entry"] + x["risk"])
            self.bars, self.bar_done, self.looked = {}, -1, -1
            self.seen = market.hours(d)[0].timestamp()
            for b in self.bots.values():
                b.new_day()
            self.save()
            self.store.set("cat_seen", self.seen)
            self.store.set("cat_day", d.isoformat())
            self.store.set("cat_watchlist", {"made": datetime.now(NY).isoformat(timespec="minutes"), "rows": self.watchlist()})

    async def _quotes(self, client, names, since):
        """Latest trade of each stock, if it happened after `since`."""
        got = await data.fetch_quotes(client, sorted(names)) if names else {}
        fresh = {t: q["price"] for t, q in got.items() if q["time"] >= since}
        self.prices |= fresh
        return fresh

    async def _trades(self, client, until):
        """Every IEX trade of the held stocks since the last look, one at a time, so a stop or target is never skipped."""
        since, held = self.seen, sorted(self.held())
        if until <= since:
            return
        out = []
        for i in range(0, len(held), 50):
            async for body in self.pace.pages(client, f"{data._ALPACA}/trades", {"symbols": ",".join(held[i:i + 50]), "start": datetime.fromtimestamp(since, NY).isoformat(), "end": datetime.fromtimestamp(until, NY).isoformat(), "limit": 10000, "feed": "iex"}):
                for s, rows in (body.get("trades") or {}).items():
                    out += [(t, s, r["p"]) for r in rows if since <= (t := datetime.fromisoformat(r["t"].replace("Z", "+00:00")).timestamp()) < until]
        owners = {}
        for b in self.bots.values():
            for t in b.s["open"]:
                owners.setdefault(t, []).append(b)
        last = {}
        for ts, s, p in sorted(out):
            if last.get(s) == p:
                continue
            last[s] = p
            for b in owners[s]:
                x = b.s["open"].get(s)
                if x and ts > x.get("since", 0):
                    stamp = datetime.fromtimestamp(ts, NY).isoformat(timespec="seconds")
                    if x.pop("sell", False):
                        b._sell(s, x["qty"], p, stamp, "late close")
                    else:
                        b.touch(s, p, p, p, stamp)
                    b.check_limits()
        self.prices |= last
        self.seen = until

    async def step(self, client, now):
        """One pass of the monitor. Trades reach resting stops and targets in order, and each finished 5-minute bar moves the
        stops before later trades count. After downtime it replays what it missed the same way."""
        start, end = market.hours(now.date())
        await self._start_day(client, now.date())
        n = int((end - start).total_seconds() // 300)
        if self.bar_done < 0:
            self.bar_done = min(int(self.seen - start.timestamp()) // 300, n) - 1  # after a restart
        done = min(int((now - start).total_seconds() - 8) // 300, n) - 1  # the newest finished bar
        if done > self.bar_done or done > self.looked:
            watch = sorted({s for s, x in self.stats.items() if x} | self.held())
            rows = await fetch_bars(self.pace, client, ["SPY", "QQQ", *watch], "5Min", start, start + timedelta(minutes=5 * done + 4), "raw", "iex")
            self.bars = {s: b for s, r in rows.items() if (b := bars_by_slot(r, done + 1))}
            while self.bar_done < done:
                i = self.bar_done + 1
                await self._trades(client, start.timestamp() + 300 * (i + 1))
                for b in self.bots.values():
                    had = list(b.s["open"])
                    for t in had:
                        x = self.bars.get(t)
                        if x and i >= x["first"] and i >= b.s["open"][t].get("bar", 0):
                            b.manage(t, x["l"][max(i - 2, 0):i + 1], float(x["c"][i]))
                    if had:
                        b.check_limits()
                self.bar_done = i
            if "SPY" in self.bars and "QQQ" in self.bars and done < n - 1:
                await self._look_for_setups(client, start, done, n)
            self.looked = done
        await self._trades(client, min(now.timestamp() - 1, start.timestamp() + 300 * min(self.bar_done + 2, n)))
        if self.bar_done == n - 1:
            await self._finish_day(client, now.date(), end)
        self._alert()
        self.save()

    def _alert(self):
        """One line per event, however many bots it happened to."""
        groups = {}
        for b in self.bots.values():
            for t, what, price, pnl in b.notes:
                groups.setdefault((t, what), []).append((price, pnl))
            b.notes = []
        for (t, what), x in groups.items():
            bots = f"{len(x)} {'bot' if len(x) == 1 else 'bots'}"
            self.store.event("Catalyst", f"{t} {what}: {bots}, about ${np.mean([p for p, _ in x]):,.2f}, average result {'-' if np.mean([y for _, y in x]) < 0 else '+'}${abs(np.mean([y for _, y in x])):,.2f}" if t else f"{bots} {what}")

    async def _index(self, client):
        return await data.fetch_quotes(client, ["SPY", "QQQ"])

    async def _look_for_setups(self, client, start, done, n):
        index = await self._index(client)
        if len(index) < 2:
            raise RuntimeError("no index prices")
        weak = cat.market_weak(*({**self.bars[t], "prev": index[t]["prev"]} for t in ("SPY", "QQQ")))
        self.weak = bool(weak[-1])
        found = []
        for s, x in self.stats.items():
            if x and s in self.bars:
                found += cat.find_setups(s, self.bars[s] | x, [y[:2] for y in self.news[s]], weak, start.timestamp(), only=done, last_entry=min(cat.LAST_ENTRY, n - 18))
        found.sort(key=lambda x: -x.rel_volume)
        if not found:
            return
        fresh = await self._quotes(client, {x.symbol for x in found}, start.timestamp() + 300 * (done + 1))
        at = datetime.now(NY)
        if (at - start).total_seconds() >= 300 * (done + 2):  # the network was slow, and this bar is over
            return
        for x in found:
            if x.symbol in fresh:
                took = [b for b in self.bots.values() if b.wants(x) and b.enter(x, fresh[x.symbol], at.isoformat(timespec="seconds"))]
                for b in took:
                    b.s["open"][x.symbol].update(bar=done + 1, since=at.timestamp())
                if took:
                    self.store.event("Catalyst", f"{x.symbol} {x.entry} on {x.rel_volume:.1f}x volume ({', '.join(x.kinds)}{', A+' if x.aplus else ''}): {len(took)} bots bought at ${fresh[x.symbol]:,.2f}")

    async def _finish_day(self, client, day, end):
        key = day.isoformat()
        if self.store.get("cat_closed") == key:
            return
        index = await self._index(client)
        spy, qqq = (index[t]["price"] / index[t]["prev"] - 1 for t in ("SPY", "QQQ"))
        for b in self.bots.values():
            for t in list(b.s["open"]):
                x = self.bars.get(t)
                if x and x["v"][-6:].sum() > 0:  # a halted stock cannot be sold
                    b.close_day(t, float(x["c"][-1]), end.isoformat(), float(x["c"][-2]))
            b.check_limits()
        gains = [b.equity() - b.s["day_start"] for b in self.bots.values()]
        average = 100 * np.mean([g / b.s["day_start"] for g, b in zip(gains, self.bots.values())])
        self.save()
        trades = self.store.rows("select count(*) n from cat_trades where substr(closed,1,10)=?", key)[0]["n"]
        with self.store.write() as db:
            db.execute("insert or replace into cat_days values(?,?,?,?,?,?,?)", (key, sum(gains), sum(g > 0.005 for g in gains), sum(g < -0.005 for g in gains), trades, spy, qqq))
        self.store.set("cat_closed", key)
        self.store.event("Catalyst", f"Close-out: average {average:+.2f}% per bot, SPY {100 * spy:+.2f}%, QQQ {100 * qqq:+.2f}%")

    def save(self):
        changed = {}
        with self.store.write() as db:
            for k, b in self.bots.items():
                state = json.dumps(b.s, default=float)
                if state != self.saved.get(k):
                    db.execute("insert or replace into cat_bots values(?,?)", (k, state))
                    changed[k] = state
                for x in b.log:
                    db.execute("insert into cat_trades(plan,ticker,qty,entry,exit,opened,closed,pnl,reason,why,r) values(?,?,?,?,?,?,?,?,?,?,?)", (k, *x))
            db.execute("insert or replace into kv values('cat_seen',?)", (json.dumps(self.seen),))
        self.saved |= changed
        for b in self.bots.values():
            b.log = []

    def resume(self, plan):
        s = self.bots[plan].s
        s["halted"] = False
        s["best"] = self.bots[plan].equity(self.prices)  # the 67% counts afresh, or the bot would stop again at once
        self.save()

    async def news_loop(self):
        async with data.new_client() as client:
            while True:
                now, near = datetime.now(NY), False
                try:
                    near = market.is_session(now.date()) and now.hour >= 7 and now < market.hours(now.date())[1]
                    await self.sweep(client, now)
                    if near:
                        await self._quotes(client, {s for s, x in self.stats.items() if x} - self.held(), time.time() - 900)
                except Exception:
                    log.exception("news sweep failed")
                await asyncio.sleep(45 if near else 900)

    async def loop(self):
        async with data.new_client() as client:
            while True:
                now = datetime.now(NY)
                pause = 20
                try:
                    is_open = market.is_session(now.date()) and market.hours(now.date())[0] <= now < market.hours(now.date())[1] + timedelta(minutes=30)
                    if is_open:
                        pause = 10
                        await self.step(client, datetime.now(NY))
                    self.status = "Watching the market" if is_open else "Reading news for the next session"
                except Exception as e:
                    log.exception("catalyst desk failed")
                    self.status = f"Retrying after {type(e).__name__}"
                await asyncio.sleep(pause)

    # ---- history

    async def build_history(self):
        """Collect past headlines and candles month by month, newest first, then test every bot. Picks up where it stopped."""
        self.folder.mkdir(parents=True, exist_ok=True)
        last = datetime.now(NY).date()
        if not (market.is_session(last) and datetime.now(NY) > market.hours(last)[1] + timedelta(minutes=100)):
            last = market.previous_session(last)
        if self.store.get("cat_tested") == [VERSION, MONTHS, last.isoformat()]:
            return
        again = (self.store.get("cat_tested") or [0, 0])[:2] == [VERSION, MONTHS]  # only the newest month changes
        async with data.new_client(60) as client:
            names = await self._asset_names(client)
            today = last
            months, y, m = [], today.year, today.month
            for _ in range(MONTHS):
                months.append((y, m))
                y, m = (y, m - 1) if m > 1 else (y - 1, 12)
            for k, (y, m) in enumerate(months):
                while market.is_session(datetime.now(NY).date()) and 9 <= datetime.now(NY).hour < 16:
                    self.job = "History paused while the market is open"
                    await asyncio.sleep(300)
                self.job = f"Reading past news: month {k + 1} of {MONTHS}"
                path = self._days_file(y, m)
                old = self.folder / f"days_{y}{m:02d}_v1.pkl.gz"
                if (y, m) >= (2026, 7) and old.exists() and not path.exists():
                    old.rename(path)  # these months only ever used the news
                if (y, m) <= (2026, 6) and self.filings is None:
                    self.filings = await filings.fetch({s: x for s, x in names.items() if not FUNDS.search(x)}, self.folder / "filings.json.gz", progress=lambda text: setattr(self, "job", text))
                if k <= (last.day < 12) and path.exists() and self.store.get("cat_newest") != last.isoformat():
                    path.unlink()
                if not path.exists():
                    await self._month(client, names, y, m, path)
                if k == 1:
                    self.store.set("cat_newest", last.isoformat())
                if k + 1 == MONTHS or k + 1 in (12, 36, 60) and not again:
                    self.job = f"Testing {len(cat.PLANS)} catalyst bots on {k + 1} months"
                    files = [self._days_file(a, b) for a, b in months[:k + 1]]
                    df, summary = await asyncio.to_thread(test_plans, files)
                    df.to_pickle(self.folder / "results.pkl")
                    self.store.set("cat_summary", summary | {"months": k + 1})
                    self.store.set("cat_tested", [VERSION, k + 1, last.isoformat()])
        self.job = ""

    def _days_file(self, y, m):
        return self.folder / f"days_{y}{m:02d}_v{VERSION}.pkl.gz"

    async def _news_file(self, client, y, m):
        path, today = self.folder / f"raw_{y}{m:02d}.json.gz", datetime.now(NY)
        if path.exists() and (y, m) != (today.year, today.month) and path.stat().st_mtime > datetime(y + m // 12, m % 12 + 1, 1, tzinfo=NY).timestamp():
            with gzip.open(path, "rt") as f:
                return json.load(f)["rows"]
        first = datetime(y, m, 1, tzinfo=NY)
        last = min(datetime(y + m // 12, m % 12 + 1, 1, tzinfo=NY), datetime.now(NY))
        async def part(a, b):
            """Two days of news, kept on disk so a restart does not read them again."""
            f = self.folder / f"rawpart_{a:%Y%m%d}.json.gz"
            if f.exists() and f.stat().st_mtime > b.timestamp() + 3600:
                with gzip.open(f, "rt") as z:
                    return json.load(z)
            out = await fetch_news(self.slow, client, a, min(b, datetime.now(NY)) - timedelta(seconds=1))
            log.info("news from %s: %s stories read, %s about one stock", a.date(), f"{out[1]:,}", f"{len(out[0]):,}")
            with gzip.open(f, "wt") as z:
                json.dump(out, z)
            return out

        edges = []
        while first < last:
            edges.append((first, min(first + timedelta(days=2), datetime(y + m // 12, m % 12 + 1, 1, tzinfo=NY))))
            first = edges[-1][1]
        got = await asyncio.gather(*(part(a, b) for a, b in edges))
        rows = sorted((r for g, _ in got for r in g), key=lambda r: r[0])
        with gzip.open(path, "wt") as f:
            json.dump({"rows": rows, "read": sum(n for _, n in got)}, f)
        for a, _ in edges:
            (self.folder / f"rawpart_{a:%Y%m%d}.json.gz").unlink(missing_ok=True)
        return rows

    async def _month(self, client, names, y, m, path):
        before = (y, m - 1) if m > 1 else (y - 1, 12)
        older = (before[0], before[1] - 1) if before[1] > 1 else (before[0] - 1, 12)  # earnings reports up to 55 days back
        rows = []
        for a, b in (older, before, (y, m)):
            if (a, b) >= NEWS_FROM:
                rows += read_rows(await self._news_file(client, a, b), names)
            else:
                span = datetime(a, b, 1, tzinfo=NY), datetime(a + b // 12, b % 12 + 1, 1, tzinfo=NY)
                rows += filings.rows(self.filings, *span)
                rows += read_rows(self.archive(*(x.timestamp() for x in span)), names)
        rows.sort(key=lambda r: r[0])
        rows = [r for r in rows if not FUNDS.search(names[r[1]])]
        news = {}
        for ts, s, reading, _ in rows:
            news.setdefault(s, []).append((ts, reading))
        first, now = datetime(y, m, 1, tzinfo=NY), datetime.now(NY)
        last = min(datetime(y + m // 12, m % 12 + 1, 1, tzinfo=NY), now - timedelta(minutes=16))
        spy = await fetch_bars(self.slow, client, ["SPY", "QQQ"], "1Day", first - timedelta(days=45), last)
        sessions = [datetime.fromisoformat(r["t"].replace("Z", "+00:00")).astimezone(NY).date() for r in spy["SPY"]]
        sessions = [d for d in sessions if datetime.combine(d, datetime.min.time(), NY) + timedelta(hours=16, minutes=20) < now]
        symbols = sorted(s for s, x in news.items() if any(set(r) & set(cat.KINDS) for ts, r in x if ts >= first.timestamp() - 5 * 86400))
        daily = {}
        for adj in ("raw", "split"):
            for s, r in (await fetch_bars(self.slow, client, symbols, "1Day", first - timedelta(days=45), last, adj)).items():
                daily.setdefault(s, {})[adj] = {datetime.fromisoformat(x["t"].replace("Z", "+00:00")).astimezone(NY).date(): x for x in r}
        feed = self.test_feed if (y, m) >= IEX_FROM else "sip"
        if feed == "iex":
            for s, r in (await fetch_bars(self.slow, client, symbols, "1Day", first - timedelta(days=45), last, "split", "iex")).items():
                daily.setdefault(s, {})["iex"] = {datetime.fromisoformat(x["t"].replace("Z", "+00:00")).astimezone(NY).date(): x["v"] for x in r}

        async def one(d):
            i = sessions.index(d)
            n = 42 if d in market.HALF_DAYS else 78
            start = datetime.combine(d, datetime.min.time(), NY) + timedelta(hours=9, minutes=30)
            since = datetime.combine(sessions[i - 1], datetime.min.time(), NY) + timedelta(hours=13 if sessions[i - 1] in market.HALF_DAYS else 16)
            end = start + timedelta(minutes=5 * n)
            picks = {}
            for s in symbols:
                x = [e for e in news[s] if since.timestamp() <= e[0] < end.timestamp()]
                if not any(set(r) & set(cat.KINDS) for _, r in x):
                    continue
                raw, adj = daily.get(s, {}).get("raw", {}), daily.get(s, {}).get("split", {})
                past = [p for p in sessions[:i][-20:] if p in raw and p in adj]
                if d not in raw or d not in adj or len(past) < 20:
                    continue
                k = raw[d]["c"] / adj[d]["c"]  # today's price scale
                prev, sma = adj[past[-1]]["c"] * k, float(np.mean([adj[p]["c"] for p in past])) * k
                adv = float(np.mean([adj[p]["v"] for p in past])) / k
                if prev < cat.MIN_PRICE or adv < cat.MIN_VOLUME or raw[d]["h"] <= sma:
                    continue
                reports = [ts for ts, r in news[s] if "report" in r and ts < since.timestamp()]
                own = {"curve": self.curves[y]} if y in self.curves else {}
                if feed == "iex":  # volume is compared with this feed's own, as live
                    e = [daily[s].get("iex", {})[p] for p in past if p in daily[s].get("iex", {})]
                    if len(e) < 15:
                        continue
                    own["feed_adv"] = float(np.mean(e)) / k
                picks[s] = (own | {"prev": prev, "sma20": sma, "adv": adv, "last_report": (start.timestamp() - reports[-1]) / 86400 if reports else 999}, x, k)
            got = await fetch_bars(self.slow, client, ["SPY", "QQQ", *picks], "5Min", start, end - timedelta(seconds=1), feed=feed)
            if not (got.get("SPY") and got.get("QQQ")):  # a gap in the live exchange's own history
                got |= await fetch_bars(self.slow, client, ["SPY", "QQQ"], "5Min", start, end - timedelta(seconds=1), feed="sip")
                log.info("%s: no index prices on the live feed, whole-market ones used", d)
            index = []
            for t in ("SPY", "QQQ"):
                b, prev = bars_by_slot(got[t], n), {datetime.fromisoformat(x["t"].replace("Z", "+00:00")).astimezone(NY).date(): x["c"] for x in spy[t]}
                index.append(b | {"prev": prev[sessions[i - 1]]})
            weak = cat.market_weak(*index)
            setups, bars, follow = [], {}, {}
            for s, (stat, x, k) in picks.items():
                b = bars_by_slot(got.get(s, []), n)
                if b:
                    found = cat.find_setups(s, b | stat, x, weak, start.timestamp(), last_entry=min(cat.LAST_ENTRY, n - 18))
                    if found:
                        setups += found
                        bars[s] = b
            # the next three sessions, in case a winner is held
            stay = sorted({x.symbol for x in setups if x.can_hold})
            if stay:
                later = await fetch_bars(self.slow, client, stay, "5Min", end, min(end + timedelta(days=7), now - timedelta(minutes=16)), "split", feed)
                for s, r in later.items():
                    by = {}
                    for q in r:
                        by.setdefault(datetime.fromisoformat(q["t"].replace("Z", "+00:00")).astimezone(NY).date(), []).append(q)
                    for e in sorted(by)[:4]:
                        b = bars_by_slot(by[e], 42 if e in market.HALF_DAYS else 78, picks[s][2])
                        if b and e > d:
                            follow[e.year * 10000 + e.month * 100 + e.day, s] = b
            day = d.year * 10000 + d.month * 100 + d.day
            return {"day": day, "n": n, "bars": bars, "setups": sorted(setups, key=lambda x: (x.bar, -x.rel_volume)), "follow_out": follow, "follow": {}, "candidates": len(picks)}

        gate = asyncio.Semaphore(4)

        async def guarded(d):
            async with gate:
                return await one(d)

        days = await asyncio.gather(*(guarded(d) for d in sessions if first.date() <= d and (d.year, d.month) == (y, m)))

        def write():
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wb", 3) as f:
                pickle.dump(days, f)
            tmp.replace(path)

        await asyncio.to_thread(write)

    # ---- for the page

    def watchlist(self):
        out = []
        for s, x in self.stats.items():
            kinds = cat.catalysts([y[:2] for y in self.news.get(s, [])], time.time())
            if x and kinds:
                b, p = self.bars.get(s), self.prices.get(s)
                p = float(b["c"][-1]) if b else p
                out.append({"ticker": s, "name": x["name"], "why": [cat.KINDS[k] for k in kinds], "strong": any(kinds.values()), "headline": next((y[2] for y in reversed(self.news[s]) if set(y[1]) & set(kinds)), ""), "price": p,
                            "change": p / x["prev"] - 1 if p else None, "above_average": p > x["sma20"] if p else None, "above_vwap": bool(b["c"][-1] > cat.vwap(b)[-1]) if b else None,
                            "rel_volume": float(b["v"].sum() / (x["feed_adv"] * cat.CURVE[len(b["v"]) - 1])) if b else None})
        return sorted(out, key=lambda r: -(r["rel_volume"] or 0) - 0.5 * r["strong"] - abs(r["change"] or 0))
