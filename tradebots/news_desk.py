"""Paper bots driven by news: one for each signal that passed the test, one that trades only when independent sources agree,
and one that buys the same stocks at random times for comparison. Idle money sits in SPY, as in the test."""
import asyncio
import json
import logging
import random
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np

from . import config, data, market
from .catalyst_desk import FUNDS
from .config import NY
from .newslab import halts, press, sec
from .newslab.portfolio import AGREE_HOURS, MATRIX_HOLD, SHARE, SLOTS, SPY_COST, agree, bar_for
from .newslab.prices import MIN_DOLLARS, MIN_PRICE
from .newslab.run import family
from .newslab.study import BORROW, COST, betas

log = logging.getLogger("news")
RULES = Path(__file__).parent / "news_rules.json"
CURRENT = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&owner=include&count=100&output=atom&start={}"
AGENT = {"User-Agent": "stock-paper-bots/1.0"}
SCHEMA = """
create table if not exists news_events(id integer primary key, t real, sym text, signal text, origin text, title text, seen real, side integer, react real, stale integer, used text, unique(sym, signal, origin));
create table if not exists news_trades(id integer primary key, bot text, sym text, side integer, entry real, exit real, opened text, closed text, pnl real, over_spy real, why text);
"""


def read_current(text: str) -> list:
    """The SEC's list of the newest filings: [accession, form, cik, items, accepted, address]."""
    out = []
    for x in re.findall(r"<entry>(.*?)</entry>", text, re.S):
        form, cik = re.search(r"<category[^>]*term=\"([^\"]+)\"", x), re.search(r"\((\d{10})\) \((Subject|Filer|Issuer)\)", x)
        acc, at, link = re.search(r"accession-number=([\d-]+)", x), re.search(r"<updated>(.*?)</updated>", x), re.search(r'href="([^"]+)"', x)
        if form and cik and acc and at:
            out.append([acc[1], form[1], int(cik[1]), ",".join(dict.fromkeys(re.findall(r"Item (\d\.\d\d)", x))), datetime.fromisoformat(at[1]).timestamp(), link[1] if link else ""])
    return out


def read_form4(text: str) -> list:
    """Purchases and sales in one Form 4, in the shape of the SEC's bulk data."""
    out = [0.0, 0.0, bool(re.search(r"<(isDirector|isOfficer)>\s*(1|true)\s*<", text)), bool(re.search(r"<aff10b5One>\s*(1|true)\s*<", text))]
    for x in re.findall(r"<nonDerivativeTransaction>(.*?)</nonDerivativeTransaction>", text, re.S):
        code = re.search(r"<transactionCode>\s*(\w)", x)
        n, p = (re.search(rf"<{k}>\s*<value>\s*([\d.]+)", x) for k in ("transactionShares", "transactionPricePerShare"))
        if code and code[1] in "PS" and n and p:
            out[code[1] == "S"] += float(n[1]) * float(p[1])
    return out


class NewsDesk:
    def __init__(self, store):
        self.store, self.status, self.feeds = store, "Starting", {}
        self.rules = json.loads(RULES.read_text()) if RULES.exists() else None
        with store.write() as db:
            db.executescript(SCHEMA)
        self.s = store.get("news_bots", {})
        self.prices, self.stats, self.stats_day, self.names, self.index, self.ciks = {}, {}, None, {}, {}, {}
        self.seen_sec, self.lists_to, self.titles, self.ready = store.get("news_sec_seen", []), store.get("news_lists_to", 0), {}, False
        if self.rules:
            self.by = {r["signal"]: r for r in self.rules["signals"]}
            self.bar = bar_for([r["weight"] for r in self.by.values()])
            for k in [*self.by, "matrix", "random"]:
                self.s.setdefault(k, {"spy": None, "held": {}, "trades": 0, "start": None, "spy_start": None})

    # ---- who can be traded

    async def _daily(self, client, today):
        """Yesterday's facts about every stock liquid enough: price, link to SPY and usual daily swing."""
        assets = {}
        for status in ("active",):
            r = await client.get("https://paper-api.alpaca.markets/v2/assets", params={"status": status, "asset_class": "us_equity"}, headers=data._alpaca_headers())
            r.raise_for_status()
            assets = {a["symbol"]: a.get("name") or "" for a in r.json() if a["exchange"] not in ("OTC", "") and not FUNDS.search(a.get("name") or "") and a["symbol"].replace(".", "").isalpha()}
        begin, out = datetime.combine(today - timedelta(days=400), datetime.min.time(), timezone.utc), {}
        bars = {}
        symbols = [*sorted(assets), "SPY"]
        short = await data._alpaca_daily(client, symbols, begin + timedelta(days=360), lambda n: None)
        good = [s for s, b in short.items() if len(b["c"]) >= 20 and s != "SPY" and b["c"][-1] >= MIN_PRICE and float(np.mean((b["c"] * b["v"])[-20:])) >= MIN_DOLLARS]
        bars = await data._alpaca_daily(client, [*good, "SPY"], begin, lambda n: None)
        limit = market.as_int(today)

        def table(b):
            keep = b["date"] < limit
            return {"day": np.array([datetime.strptime(str(int(d)), "%Y%m%d").toordinal() for d in b["date"][keep]]), "c": b["c"][keep]}
        spy = table(bars["SPY"])
        for s in good:
            x = table(bars[s])
            if len(x["c"]) < 135:
                continue
            beta = float(betas(x, spy)[-1])
            if not np.isfinite(beta):
                continue
            at = np.minimum(np.searchsorted(spy["day"], x["day"]), len(spy["day"]) - 1)
            r = (np.diff(np.log(x["c"])) - beta * np.diff(np.log(spy["c"][at])))[-60:]
            out[s] = {"beta": beta, "vol": float(r.std()), "prev": float(x["c"][-1])}
        self.stats, self.stats_day, self.names = out, today, assets
        self.index = {k: s for k, s in press.company_index(assets).items() if k not in set(self.rules["everyday"])}
        r = await client.get("https://www.sec.gov/files/company_tickers.json", headers=AGENT)
        r.raise_for_status()
        self.ciks = {}
        for x in r.json().values():
            self.ciks.setdefault(x["cik_str"], x["ticker"].replace("-", "."))

    # ---- reading the news

    def add(self, t, sym, signal, origin, title=""):
        if signal in self.by and sym in self.stats:
            with self.store.write() as db:
                db.execute("insert or ignore into news_events(t,sym,signal,origin,title,seen) values(?,?,?,?,?,?)", (t, sym, signal, origin, title[:200], datetime.now().timestamp()))

    def _filing(self, at, sym, names, link=""):
        for n in names:
            self.add(at, sym, f"sec: {n}", f"{sym}|{datetime.fromtimestamp(at, NY).date()}|{press.topic(n)}", link)

    async def _sec(self, client):
        fresh, known = [], set(self.seen_sec)
        for page in range(4):
            r = await client.get(CURRENT.format(page * 100), headers=AGENT)
            r.raise_for_status()
            rows = read_current(r.text)
            new = [x for x in rows if x[0] not in known]
            fresh += new
            if len(new) < len(rows) or not rows:
                break
            await asyncio.sleep(0.2)
        for acc, form, cik, items, at, link in fresh:
            sym = self.ciks.get(cik)
            if sym in self.stats:
                names = sec.label(form, items)
                if form == "4":
                    r = await client.get(link.replace("-index.htm", ".txt"), headers=AGENT)
                    await asyncio.sleep(0.15)
                    names = sec.insider_labels(read_form4(r.text)) if r.status_code == 200 else []
                    if "insider_buy" in names:
                        ago = [x["t"] for x in self.store.rows("select max(t) t from news_buys where sym=?", sym) if x["t"]]
                        if ago and 3600 < at - ago[0] <= 10 * 86400:
                            names.append("insider_cluster")
                        with self.store.write() as db:
                            db.execute("insert into news_buys values(?,?)", (sym, at))
                self._filing(at + sec.LATENCY, sym, names, link)
            known.add(acc)
            self.seen_sec.append(acc)
        self.seen_sec = self.seen_sec[-6000:]
        self.store.set("news_sec_seen", self.seen_sec)

    async def _press(self, client):
        """The minute lists published since the last look. They appear with a delay, so the last 45 minutes are asked again."""
        now = int(datetime.now().timestamp() // 60)
        done = self.lists = getattr(self, "lists", set())
        first = max(self.lists_to - 45, now - 14 * 60)
        for m in range(first, now):
            if m in done:
                continue
            r = await client.get(press.LIST.format(datetime.fromtimestamp(m * 60, timezone.utc)))
            if r.status_code != 200:
                continue
            done.add(m)
            for ts, source, title, url in await asyncio.to_thread(press.pick, r.content):
                if press.is_old(url, ts) or press._PAGE.search(title):
                    continue
                found = press.companies(title, self.index, self.names, 4 if source in press.WIRES else 99)
                if not found or len(found) > 2:
                    continue
                s, k = found[0], press.kind(title)
                key = (s, press._plain(title)[:60])
                if ts - self.titles.get(key, 0) < 7 * 86400:
                    continue
                self.titles[key] = ts
                origin = f"{s}|{datetime.fromtimestamp(ts, NY).date()}|{press.topic(k)}"
                at = max(ts + press.LATENCY, datetime.now().timestamp() if now - m > 10 and self.lists_to else 0)  # never earlier than it could be read
                if k not in ("lawyer_ad", "holding_notice"):
                    self.add(at, s, f"source: {source}", origin, title)
                if k != "other":
                    self.add(at, s, f"{'wire' if source in press.WIRES else 'press'}: {k}", origin, title)
        self.lists_to = now
        self.lists = {m for m in done if m > now - 900}
        self.store.set("news_lists_to", now)

    async def _halts(self, client):
        r = await client.get(halts.URL.format(datetime.now(NY)), headers=AGENT)
        r.raise_for_status()
        for t, s, name, origin in halts.read(r.text):
            self.add(t, s, name, origin)

    async def feed_loop(self):
        if not self.rules:
            return
        with self.store.write() as db:
            db.execute("create table if not exists news_buys(sym text, t real)")
        async with data.new_client(60) as alpaca, httpx.AsyncClient(timeout=30, follow_redirects=True) as web:
            while True:
                now = datetime.now(NY)
                today = now.date()
                if today.weekday() < 5 and self.stats_day != today:
                    try:
                        await self._daily(alpaca, today)
                        self.ready = True
                    except Exception as e:
                        log.exception("news desk could not prepare the day")
                        self.status = f"Retrying after {type(e).__name__}"
                if self.ready and today.weekday() < 5 and 6 <= now.hour < 22:
                    for name, read in (("SEC filings", self._sec), ("Publishers", self._press), ("Trading halts", self._halts)):
                        try:
                            await read(web)
                            self.feeds[name] = {"ok": now.isoformat(timespec="seconds")}
                        except Exception as e:
                            self.feeds[name] = self.feeds.get(name, {}) | {"problem": f"{type(e).__name__}: {str(e)[:100]}"}
                            log.warning("%s failed: %r", name, e)
                await asyncio.sleep(45)

    # ---- trading

    async def _moves(self, client, sym, t, now):
        """How far the stock had moved against SPY since the news, and whether it had already run before it."""
        start = datetime.fromtimestamp(t, NY) - timedelta(days=6)
        got = {}
        for feed, a in (("sip", start), ("iex", now - timedelta(minutes=25))):
            for s, rows in (await data._alpaca_bars(client, [sym, "SPY"], "5Min", a.astimezone(timezone.utc), feed)).items():
                last = got[s][-1][0] if got.get(s) else 0
                got.setdefault(s, []).extend(r for r in rows if r[0] > last)

        def at(s, when):
            old = [r[4] for r in got.get(s, []) if r[0] + 300 <= when]
            return old[-1] if old else None
        # the same moment one session earlier; for news outside the session, the close before the last one
        d = datetime.fromtimestamp(t, NY)
        during = market.is_session(d.date()) and market.hours(d.date())[0] < d <= market.hours(d.date())[1]
        prior = market.previous_session(d.date())
        back = d.replace(year=prior.year, month=prior.month, day=prior.day).timestamp() if during else market.hours(market.previous_session(prior if not market.is_session(d.date()) or d < market.hours(d.date())[0] else d.date()))[1].timestamp()
        p0, m0, p1, m1 = at(sym, t), at("SPY", t), self.prices[sym], self.prices["SPY"]
        if not p0 or not m0:
            return None
        x, before, mb = self.stats[sym], at(sym, back), at("SPY", back)
        react = np.log(p1 / p0) - x["beta"] * np.log(m1 / m0)
        pre = np.log(p0 / before) - x["beta"] * np.log(m0 / mb) if before and mb else 0.0
        return float(react), bool(abs(pre) > 3 * x["vol"])

    def equity(self, k) -> float:
        b = self.s[k]
        if b["spy"] is None:
            return config.BOT_CASH
        return b["spy"] * self.prices.get("SPY", b["spy_start"]) + sum(self._worth(p, self.prices.get(s, p["last"])) for s, p in b["held"].items())

    @staticmethod
    def _worth(p, price):
        return p["put"] * (1 + p["side"] * (price / p["price"] - 1)) - p["fee"]

    def buy(self, k, sym, side, hold, now, why) -> bool:
        b, m, price = self.s[k], self.prices["SPY"], self.prices[sym]
        if sym in b["held"] or len(b["held"]) >= SLOTS or b["spy"] is None:
            return False
        equity = self.equity(k)
        put = min(SHARE * equity, b["spy"] * m * (1 - SPY_COST))
        if put < 0.5 * SHARE * equity:
            return False
        until = now.date()
        for _ in range(hold):
            until = market.next_open(market.hours(until)[1]).date()
        b["spy"] -= put * (1 + SPY_COST) / m
        b["held"][sym] = {"put": put * (1 - COST), "paid": put, "side": side, "price": price, "last": price, "fee": 0.0, "until": until.isoformat(), "opened": now.isoformat(timespec="seconds"), "m": m, "why": why}
        return True

    def sell(self, k, sym, now):
        b, m, price = self.s[k], self.prices["SPY"], self.prices[sym]
        p = b["held"].pop(sym)
        got = self._worth(p, price) - p["put"] * price / p["price"] * COST
        b["spy"] += got * (1 - SPY_COST) / m
        b["trades"] += 1
        with self.store.write() as db:
            db.execute("insert into news_trades(bot,sym,side,entry,exit,opened,closed,pnl,over_spy,why) values(?,?,?,?,?,?,?,?,?,?)", (k, sym, p["side"], p["price"], price, p["opened"], now.isoformat(timespec="seconds"), got - p["paid"], got / p["paid"] - m / p["m"], p["why"]))

    async def _start_day(self, client, today):
        """Splits and dividends: rescale what is held by yesterday's close before and after Alpaca's adjustment."""
        if self.store.get("news_day") == today.isoformat():
            return
        held = sorted({s for b in self.s.values() for s in b["held"]} | {"SPY"})
        eve = market.previous_session(today)
        # adjusted to the day each position was last brought up to date, which is the previous session the desk ran
        seen = self.store.get("news_day")
        day = datetime.fromisoformat(seen).date() if seen else eve
        a = datetime.combine(day, datetime.min.time(), NY)
        price = {}
        for adj in ("raw", "all"):
            r = await client.get(f"{data._ALPACA}/bars", params={"symbols": ",".join(held), "timeframe": "1Day", "start": a.isoformat(), "end": (a + timedelta(hours=20)).isoformat(), "adjustment": adj, "feed": "sip", "limit": 1000}, headers=data._alpaca_headers())
            r.raise_for_status()
            price[adj] = {s: x[0]["c"] for s, x in (r.json().get("bars") or {}).items() if x}
        for s in held:
            if s in price["raw"] and s in price["all"] and abs((f := price["raw"][s] / price["all"][s]) - 1) > 5e-5:
                for b in self.s.values():
                    if s == "SPY" and b["spy"]:
                        b["spy"] *= f
                    if s in b["held"]:
                        b["held"][s]["price"] /= f
                        b["held"][s]["last"] /= f
        for b in self.s.values():
            for p in b["held"].values():
                p["fee"] += p["put"] * BORROW / 252 if p["side"] < 0 else 0
        self.store.set("news_day", today.isoformat())

    async def _quotes(self, client, names, now):
        fresh = set()
        for s, q in (await data.fetch_quotes(client, sorted(names))).items():
            if q["time"] >= market.hours(now.date())[0].timestamp():
                self.prices[s] = q["price"]
                if now.timestamp() - q["time"] <= 180:
                    fresh.add(s)
        return fresh

    async def step(self, client, now):
        start, end = market.hours(now.date())
        if self.stats_day != now.date():
            self.status = "Preparing the day"
            return
        await self._start_day(client, now.date())
        held = {s for b in self.s.values() for s in b["held"]}
        late = (end - now).total_seconds()
        early = (now - start).total_seconds() < 300
        todo = [] if early or late < 600 else self.store.rows("select * from news_events where used is null and t<=? and t>? order by t", now.timestamp(), market.hours(market.previous_session(now.date()))[1].timestamp() - 600)
        queue = [q for q in self.store.get("news_random", []) if q["at"] <= now.timestamp()]
        fresh = await self._quotes(client, held | {"SPY"} | {e["sym"] for e in todo} | {q["sym"] for q in queue}, now)
        if "SPY" not in fresh:
            return
        for b in self.s.values():
            if b["spy"] is None:
                b.update(spy=config.BOT_CASH / self.prices["SPY"], spy_start=self.prices["SPY"], start=now.isoformat(timespec="minutes"))
        for k, b in self.s.items():
            for s, p in list(b["held"].items()):
                p["last"] = self.prices.get(s, p["last"])
                over = p["until"] < now.date().isoformat()  # the desk was down at that close
                if s in fresh and (over and not early or p["until"] == now.date().isoformat() and late <= 60):
                    self.sell(k, s, now)
        for e in todo:
            if e["sym"] in fresh:
                await self._trade(client, e, now)
            elif now.timestamp() - max(e["t"], start.timestamp() + 300) > 900:  # the test also gives up after 15 minutes without a trade
                self._used(e, "no trades")
        if queue and not early and late >= 600:
            for q in queue:
                if q["sym"] in fresh:
                    self.buy("random", q["sym"], q["side"], q["hold"], now, "random time")
            self.store.set("news_random", [q for q in self.store.get("news_random", []) if q["at"] > now.timestamp()])
        self.store.set("news_bots", self.s)

    def _used(self, e, text, side=None, react=None, stale=None):
        with self.store.write() as db:
            db.execute("update news_events set used=?, side=?, react=?, stale=? where id=?", (text, side, react, stale, e["id"]))

    async def _trade(self, client, e, now):
        r, sym = self.by[e["signal"]], e["sym"]
        again = self.store.rows("select 1 from news_events where sym=? and signal=? and used is not null and side is not null and id<>? and t>?", sym, e["signal"], e["id"], market.hours(market.previous_session(now.date()))[1].timestamp())
        if again:
            return self._used(e, "second story of the day")
        m = await self._moves(client, sym, e["t"], now)
        if m is None or m[0] == 0:
            return self._used(e, "no price before the news")
        react, stale = m
        side = r["sign"] * (int(np.sign(react)) if r["mode"] == "follow" else 1)
        took = self.buy(e["signal"], sym, side, r["hold"], now, e["title"] or e["signal"])
        self._used(e, "traded" if took else "no free slot", side, react, int(stale))
        near = []
        for x in self.store.rows("select * from news_events where sym=? and side is not null and t>=?", sym, now.timestamp() - AGREE_HOURS * 3600):
            q, d = self.by.get(x["signal"]), datetime.fromtimestamp(x["t"], NY).date()
            if q:
                until = d if market.is_session(d) and x["t"] < market.hours(d)[1].timestamp() - 600 else market.next_open(datetime.fromtimestamp(x["t"], NY)).date()
                for _ in range(q["hold"]):
                    until = market.next_open(market.hours(until)[1]).date()
                if until >= now.date():
                    near.append({"side": x["side"], "w": q["weight"], "family": family(x["signal"]), "origin": x["origin"], "stale": bool(x["stale"]), "signal": x["signal"]})
        score = 0 if stale else agree(near, self.bar)
        if score:
            voices = ", ".join(sorted({x["signal"] for x in near if x["side"] == np.sign(score)}))
            if self.buy("matrix", sym, int(np.sign(score)), MATRIX_HOLD, now, voices):
                self.store.event("News", f"{sym}: sources agree on {'up' if score > 0 else 'down'} ({voices})")
        if took:
            self.store.event("News", f"{sym} {'bought' if side > 0 else 'sold short'} at ${self.prices[sym]:,.2f}: {e['signal']}")
            wait = self.store.get("news_random", [])
            if len(wait) < 200 and random.random() < 0.5:
                d = now.date()
                for _ in range(random.randint(1, 5)):
                    d = market.next_open(market.hours(d)[1]).date()
                a, z = market.hours(d)
                wait.append({"sym": sym, "side": side, "hold": r["hold"], "at": random.uniform(a.timestamp() + 300, z.timestamp() - 900)})
                self.store.set("news_random", wait)

    async def loop(self):
        if not self.rules:
            self.status = "Waiting for the news test"
            return
        async with data.new_client() as client:
            while True:
                now, pause = datetime.now(NY), 30
                try:
                    if market.is_session(now.date()) and market.hours(now.date())[0] <= now < market.hours(now.date())[1]:
                        pause = 15
                        self.status = "Trading"
                        await self.step(client, now)
                    else:
                        self.status = "Reading news for the next session"
                except Exception as e:
                    log.exception("news desk failed")
                    self.status = f"Retrying after {type(e).__name__}"
                await asyncio.sleep(pause)

    # ---- for the page

    def page(self) -> dict:
        if not self.rules:
            return {"status": self.status, "bots": []}
        spy, out = self.prices.get("SPY"), []
        won = {r["bot"]: r for r in self.store.rows("select bot, count(*) n, sum(over_spy>0) won from news_trades group by bot")}
        for k, b in self.s.items():
            r, w = self.by.get(k, {}), won.get(k, {"n": 0, "won": 0})
            pnl = self.equity(k) - config.BOT_CASH
            out.append({"id": k, "pnl": round(pnl, 2), "over_spy": round(pnl - config.BOT_CASH * (spy / b["spy_start"] - 1), 2) if spy and b["spy_start"] else None, "closed": w["n"], "won": w["won"], "holds": [{"ticker": s, "side": p["side"], "until": p["until"]} for s, p in b["held"].items()],
                        "rule": {x: r.get(x) for x in ("name", "sign", "mode", "hold", "weight", "family", "qualifies", "proven", "speed", "select", "exam", "rank", "fresh", "right")} if r else self.rules.get(k, {})})
        events = self.store.rows("select t, sym, signal, title, side, react, stale, used from news_events order by id desc limit 60")
        return {"status": self.status, "feeds": self.feeds, "bots": out, "events": events, "race": self.rules.get("race"), "bar": self.bar, "tested": self.rules.get("tested")}
