"""Paper bots driven by news: one for each signal that passed the test, one that trades only when independent sources agree,
and one that buys the same stocks at random times for comparison. Idle money sits in SPY.

It trades exactly as the test did: orders go in at eight set times a day, pay the average price of the next five minutes, and
are sold at the closing price of their last day."""
import asyncio
import json
import logging
import random
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np

from . import config, data, market
from .catalyst_desk import FUNDS
from .config import NY
from .newslab import halts, press, sec
from .newslab.early import MAX_AGE, MIN_BEFORE, moments
from .newslab.extended import fill as limit_fill
from .newslab.portfolio import AGREE_HOURS, MATRIX_HOLD, SHARE, SLOTS, SPY_COST, agree, votes
from .newslab.prices import liquid
from .newslab.run import family
from .newslab.study import BORROW, COST, GRID, prepare

log = logging.getLogger("news")
RULES = Path(__file__).parent / "news_rules.json"
WAIT = timedelta(minutes=21, seconds=30)  # an order is booked once the whole market's price for its five minutes can be read
LIVE_LIMIT = 0.67  # BOBBY, 2026-12-31: a live bot goes on hold for evaluation once it is this far below its highest value
CURRENT = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&owner=include&count=100&output=atom&start={}"
AGENT = {"User-Agent": "stock-paper-bots/1.0"}
SCHEMA = """
create table if not exists news_events(id integer primary key, t real, sym text, signal text, origin text, title text, seen real, side integer, react real, stale integer, used text, session text, unique(sym, signal, origin));
create table if not exists news_titles(sym text, title text, t real, primary key(sym, title));
create table if not exists news_buys(sym text, t real);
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
            if "placed" not in {c[1] for c in db.execute("pragma table_info(news_events)")}:
                db.execute("alter table news_events add column placed real")  # when its order time was: a first reaction is known only from then on
        self.state = store.get("news_state", {"bots": {}, "adjusted": None, "closed": None, "slot": "", "random": []})
        self.s = self.state["bots"]
        self.prices, self.stats, self.stats_day, self.names, self.index, self.ciks = {}, {}, None, {}, {}, {}
        self.seen_sec, self.lists_to, self.lists, self.sql = store.get("news_sec_seen", []), store.get("news_lists_to", 0), set(), []
        if self.rules:
            self.by = {r["signal"]: r for r in self.rules["signals"]}
            self.early = {r["of"]: r["signal"] for r in self.rules["signals"] if r.get("of")}  # signal: its bot that also opens trades before the open and after the close
            voters = [k for k, r in self.by.items() if not r.get("added") and not r.get("of")]  # later signals have their own bots only: the matrix and the random bot stay as tested
            self.vote = dict(zip(voters, votes([self.by[k]["weight"] for k in voters])))
            self.stopped = {n for n, r in [*self.by.items(), ("matrix", self.rules.get("matrix", {}))] if r.get("stopped")}  # failed the seven-year test: never trades, still a voice in the matrix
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
        begin, out, limit = datetime.combine(today - timedelta(days=420), datetime.min.time(), timezone.utc), {}, market.as_int(today)

        def table(b):
            """Days before today, plus an empty row for today, on which the test's own functions read yesterday's facts."""
            keep = b["date"] < limit
            day = [datetime.strptime(str(int(d)), "%Y%m%d").toordinal() for d in b["date"][keep]]
            c, v = b["c"][keep], b["v"][keep]
            return {"day": np.array([*day, today.toordinal()]), "c": np.append(c, c[-1:]), "raw": np.append(c, c[-1:]), "dollars": np.append(c * v, 0.0)}
        symbols = sorted(assets)
        short = await data._alpaca_daily(client, symbols, begin + timedelta(days=375), lambda n: None)
        good = [s for s, b in short.items() if (b["date"] < limit).sum() >= 21 and liquid(table(b))[-1]]
        bars = await data._alpaca_daily(client, [*good, "SPY"], begin, lambda n: None)
        spy = table(bars["SPY"])
        for s in good:
            if s in bars and (bars[s]["date"] < limit).sum() > 131:
                x = prepare(table(bars[s]), spy)
                if np.isfinite(x["beta"][-1]):
                    out[s] = {"beta": float(x["beta"][-1]), "vol": float(x["vol"][-1])}
        r = await client.get("https://www.sec.gov/files/company_tickers.json", headers=AGENT)
        r.raise_for_status()
        ciks = {}
        for x in r.json().values():
            ciks.setdefault(x["cik_str"], x["ticker"].replace("-", "."))
        self.ciks, self.names = ciks, assets
        self.index = {k: s for k, s in press.company_index(assets).items() if k not in set(self.rules["everyday"])}
        self.stats, self.stats_day = out, today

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
        for acc, form, cik, items, at, link in sorted(fresh, key=lambda x: x[4]):
            sym = self.ciks.get(cik)
            if sym in self.stats:
                names = sec.label(form, items)
                if form == "4":
                    r = await client.get(link.replace("-index.htm", ".txt"), headers=AGENT)
                    await asyncio.sleep(0.15)
                    if r.status_code != 200:
                        continue  # asked again on the next pass
                    names = sec.insider_labels(read_form4(r.text))
                    if "insider_buy" in names:
                        ago = [x["t"] for x in self.store.rows("select max(t) t from news_buys where sym=? and t<?", sym, at) if x["t"]]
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
        done = self.lists
        first = max(self.lists_to - 45, now - 14 * 60)
        for m in range(first, now):
            local = datetime.fromtimestamp(m * 60, NY)
            if m in done or local.weekday() > 4 or not press.HOURS[0] <= local.hour < press.HOURS[1]:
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
                key = press._plain(title)[:60]
                old = self.store.rows("select t from news_titles where sym=? and title=?", s, key)
                if old and ts - old[0]["t"] < 7 * 86400:
                    continue
                with self.store.write() as db:
                    db.execute("insert or replace into news_titles values(?,?,?)", (s, key, ts))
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
        async with data.new_client(60) as alpaca, httpx.AsyncClient(timeout=30, follow_redirects=True) as web:
            while True:
                now = datetime.now(NY)
                today = now.date()
                if today.weekday() < 5 and self.stats_day != today:
                    try:
                        await self._daily(alpaca, today)
                    except Exception as e:
                        log.exception("news desk could not prepare the day")
                        self.status = f"Retrying after {type(e).__name__}"
                if self.stats_day and today.weekday() < 5 and 6 <= now.hour < 22:
                    for name, read in (("SEC filings", self._sec), ("Publishers", self._press), ("Trading halts", self._halts)):
                        try:
                            await read(web)
                            self.feeds[name] = {"ok": now.isoformat(timespec="seconds")}
                        except Exception as e:
                            self.feeds[name] = self.feeds.get(name, {}) | {"problem": f"{type(e).__name__}: {str(e)[:100]}"}
                            log.warning("%s failed: %r", name, e)
                await asyncio.sleep(45)

    # ---- trading

    @staticmethod
    def _worth(p, price):
        return p["put"] * (1 + p["side"] * (price / p["price"] - 1)) - p["fee"]

    def equity(self, k, live=True) -> float:
        b = self.s[k]
        if b["spy"] is None:
            return config.BOT_CASH
        return b["spy"] * self.prices.get("SPY", b["spy_start"]) + sum(self._worth(p, self.prices.get(s, p["last"]) if live else p["last"]) for s, p in b["held"].items())

    @staticmethod
    def after(day, sessions):
        for _ in range(sessions):
            day = market.next_open(market.hours(day)[1]).date()
        return day

    def buy(self, k, sym, side, hold, price, m, at, why, opened=None) -> bool:
        """`price` is what the five minutes after the order cost, `m` what SPY stood at when it was sent."""
        b = self.s[k]
        if k in self.stopped or b.get("hold") or b["spy"] is None or sym in b["held"] or len(b["held"]) >= SLOTS:
            return False
        equity = b["spy"] * m + sum(self._worth(p, p["last"]) for p in b["held"].values())
        put = min(SHARE * equity, b["spy"] * m * (1 - SPY_COST))
        if put < 0.5 * SHARE * equity:
            return False
        b["spy"] -= put * (1 + SPY_COST) / m
        b["held"][sym] = {"put": put * (1 - COST), "paid": put, "side": side, "price": price, "last": price, "fee": 0.0, "until": self.after(at.date(), hold).isoformat(), "opened": (opened or at).isoformat(timespec="minutes"), "m": m, "why": why}
        return True

    def sell(self, k, sym, price, m, at):
        b = self.s[k]
        p = b["held"].pop(sym)
        got = self._worth(p, price) - p["put"] * price / p["price"] * COST
        b["spy"] += got * (1 - SPY_COST) / m
        b["trades"] += 1
        self.sql.append(("insert into news_trades(bot,sym,side,entry,exit,opened,closed,pnl,over_spy,why) values(?,?,?,?,?,?,?,?,?,?)", (k, sym, p["side"], p["price"], price, p["opened"], at.isoformat(timespec="minutes"), got - p["paid"], got / p["paid"] - m / p["m"], p["why"])))

    def watch(self, at, live=True):
        """Highest value so far, and a hold on new trades after a 67% fall from it. Open positions still end on their day."""
        for k, b in self.s.items():
            if b["spy"] is None:
                continue
            e = self.equity(k, live)
            b["top"] = max(b.get("top", config.BOT_CASH), e)
            if not b.get("hold") and e <= (1 - LIVE_LIMIT) * b["top"]:
                b["hold"] = at.isoformat(timespec="minutes")
                self.sql.append(("insert into events(ts,kind,text) values(?,?,?)", (b["hold"], "News", f"{k} is on hold: down {1 - e / b['top']:.0%} from its highest value")))

    def save(self):
        """Money, orders and used events change together or not at all."""
        with self.store.write() as db:
            for q, args in self.sql:
                db.execute(q, args)
            db.execute("insert or replace into kv values('news_state',?)", (json.dumps(self.state),))
        self.sql = []

    async def _closes(self, client, names, day, adjustment="raw"):
        a, out = datetime.combine(day, datetime.min.time(), NY), {}
        z = min(a + timedelta(hours=20), datetime.now(NY) - timedelta(minutes=16))  # the free plan refuses anything newer
        names = sorted(names)
        for i in range(0, len(names), 300):
            r = await client.get(f"{data._ALPACA}/bars", params={"symbols": ",".join(names[i:i + 300]), "timeframe": "1Day", "start": a.isoformat(), "end": z.isoformat(), "adjustment": adjustment, "feed": "sip", "limit": 1000}, headers=data._alpaca_headers())
            r.raise_for_status()
            out |= {s: x[0]["c"] for s, x in (r.json().get("bars") or {}).items() if x}
        return out

    def held(self):
        return {s for b in self.s.values() for s in b["held"]}

    async def _finish(self, client, now):
        """Every close since the last one handled: charge shorts, mark positions, sell what is due. Then splits and dividends."""
        last = now.date() if market.is_session(now.date()) and now >= market.hours(now.date())[1] + timedelta(minutes=17) else market.previous_session(now.date())
        if self.state["closed"] is None or not any(b["spy"] for b in self.s.values()):
            self.state["closed"] = last.isoformat()
            return
        day = self.after(datetime.fromisoformat(self.state["closed"]).date(), 1)
        while day <= last:
            names = self.held() | {"SPY"}
            raw = await self._closes(client, names, day)
            m, at = raw["SPY"], market.hours(day)[1]
            for k, b in self.s.items():
                for s, p in list(b["held"].items()):
                    p["fee"] += p["put"] * BORROW / 252 if p["side"] < 0 else 0
                    p["last"] = raw.get(s, p["last"])
                    if day.isoformat() >= p["until"]:  # a stock that stopped trading goes at its last price
                        self.sell(k, s, p["last"], m, at)
            self.prices |= raw
            self.watch(at)
            self.state["closed"] = day.isoformat()
            self.save()
            day = self.after(day, 1)

    async def _adjust(self, client, today):
        """The last handled close, before and after Alpaca's adjustment, shows today's splits and dividends."""
        if self.state["adjusted"] == today.isoformat():
            return
        day, names = datetime.fromisoformat(self.state["closed"]).date(), self.held() | {"SPY"}
        raw, adj = await self._closes(client, names, day), await self._closes(client, names, day, "all")
        for s in names & set(raw) & set(adj):
            f = raw[s] / adj[s]
            if abs(f - 1) > 5e-5:
                for b in self.s.values():
                    if s == "SPY" and b["spy"] is not None:
                        b["spy"] *= f
                        b["spy_start"] /= f
                        for p in b["held"].values():
                            p["m"] /= f
                    elif s in b["held"]:
                        b["held"][s]["price"] /= f
                        b["held"][s]["last"] /= f
        self.state["adjusted"] = today.isoformat()
        self.save()

    async def _candles(self, client, names, now):
        """{stock: [(start, close, average)]}: the regular-hours candles the test looked at, and each day's last one, from
        the whole market. Those are free once 15 minutes old, so nothing newer than 16 minutes is here."""
        out, spots = {}, {5 * int(x) for g in GRID for x in (g - 1, g)}
        names = sorted(names | {"SPY"})
        for i in range(0, len(names), 100):
            a, end = (now - timedelta(days=6)).astimezone(timezone.utc), (now - timedelta(minutes=16)).astimezone(timezone.utc)
            token, params = None, {"symbols": ",".join(names[i:i + 100]), "timeframe": "5Min", "start": a.strftime("%Y-%m-%dT%H:%M:%SZ"), "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": 10000, "adjustment": "all", "feed": "sip"}
            while True:
                r = await client.get(f"{data._ALPACA}/bars", params=params | ({"page_token": token} if token else {}), headers=data._alpaca_headers())
                if r.status_code == 429:
                    await asyncio.sleep(3)
                    continue
                r.raise_for_status()
                for s, rows in (r.json().get("bars") or {}).items():
                    have = out.setdefault(s, {})
                    for b in rows:
                        t = datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(NY)
                        minute, n = t.hour * 60 + t.minute - 570, 210 if t.date() in market.HALF_DAYS else 390
                        if 0 <= minute < n and (minute in spots or minute == n - 5) and t.timestamp() + 300 <= now.timestamp() - 960:
                            have.setdefault(t.timestamp(), (b["c"], b["vw"]))
                token = r.json().get("next_page_token")
                if not token:
                    break
        return {s: sorted((t, *x) for t, x in v.items()) for s, v in out.items()}

    async def step(self, client, now):
        if self.stats_day != now.date():
            self.status = "Preparing the day"
            return
        await self._finish(client, now)
        start, end = market.hours(now.date())
        if now >= end + timedelta(minutes=15):
            return
        await self._adjust(client, now.date())
        self.status = "Trading"
        for g in GRID:
            at = start + timedelta(minutes=5 * int(g))
            slot = at.isoformat()
            if at > end - timedelta(minutes=25) or slot <= self.state["slot"] or now < at + WAIT:
                continue
            if now < at + WAIT + timedelta(minutes=15):  # an order time missed by more than that is gone
                await self._order_time(client, now, at, end)
            self.state["slot"] = slot
            self.save()

    async def _order_time(self, client, now, at, end):
        t0 = at.timestamp()
        since = market.hours(market.previous_session(at.date()))[1].timestamp() - 1500  # after yesterday's last order time
        todo = self.store.rows("select * from news_events where used is null and t<=? and seen<=? and t>? order by t, id", t0, t0 + 300, since)  # what was read later waits for the next order time
        todo = [e for e in todo if e["sym"] in self.stats and e["signal"] in self.by]
        due = [q for q in self.state["random"] if q["at"] <= t0]
        bars = await self._candles(client, {e["sym"] for e in todo} | {q["sym"] for q in due}, now)

        def before(s, when):
            old = [c for t, c, _ in bars.get(s, []) if t + 300 <= when]
            return old[-1] if old else None

        def fill(s):
            return next((w for t, _, w in bars.get(s, []) if t == t0), None)
        m = before("SPY", t0)
        if m is None or fill("SPY") is None:
            raise RuntimeError("no SPY price for this order time")
        self.prices["SPY"] = m
        self.watch(at)
        for k, b in self.s.items():
            if b["spy"] is None and k not in self.stopped:
                b.update(spy=config.BOT_CASH / m, spy_start=m, start=at.isoformat(timespec="minutes"))
        tries = []
        for e in todo:
            side = self._trade(e, at, end, before, fill, m)  # None: not a new story. 0: no usual order
            if side is not None and e["signal"] in self.early:
                tries.append((e, side))
            vote = self._early_vote(e, at) if "matrix" in self.early and side is not None else 0
            if vote:
                tries.append((e | {"signal": "matrix"}, vote if side else 0, vote))
        await self._early(client, tries, at, fill, m)
        for q in due:
            price = fill(q["sym"])
            if price:
                self.buy("random", q["sym"], q["side"], q["hold"], price, m, at, "random time")
        self.state["random"] = [q for q in self.state["random"] if q["at"] > t0]

    def _trade(self, e, at, end, before, fill, m):
        r, sym, t, session = self.by[e["signal"]], e["sym"], e["t"], at.date().isoformat()

        def used(text, side=None, react=None, stale=None):
            args = (text, side, react, stale, session, at.timestamp(), e["id"])
            with self.store.write() as db:  # read again below, so it is written at once; money is saved at the end of the order time
                db.execute("update news_events set used=?, side=?, react=?, stale=?, session=?, placed=? where id=?", args)
        if self.store.rows("select 1 from news_events where sym=? and signal=? and session=? and side is not null", sym, e["signal"], session):
            return used("second story of the day")
        price, x = fill(sym), self.stats[sym]
        p0, m0, p1 = before(sym, t), before("SPY", t), before(sym, at.timestamp())
        if not price or not p0 or not m0 or not p1:
            used("no trades at the order time")
            return 0  # an order of the evening before could not have known that
        react = float(np.log(p1 / p0) - x["beta"] * np.log(m / m0))
        prior = market.previous_session(at.date())
        open_now, (a, z) = market.hours(at.date())[0], market.hours(prior)
        back = market.hours(market.previous_session(prior))[1] if t <= open_now.timestamp() else min(a + timedelta(seconds=t - open_now.timestamp()), z)
        pb, mb = before(sym, back.timestamp()), before("SPY", back.timestamp())
        stale = bool(pb and mb and abs(np.log(p0 / pb) - x["beta"] * np.log(m0 / mb)) > 3 * x["vol"])
        side = int(r["sign"] * (np.sign(react) if r["mode"] == "follow" else 1))
        why, took, offer = e["title"] or e["signal"], False, 0
        if react != 0 and side and (r["hold"] or (end - at).total_seconds() >= 1800):
            took = self.buy(e["signal"], sym, side, r["hold"], price, m, at, why)
            offer = side
        used("traded" if took else "read, this bot is stopped" if e["signal"] in self.stopped else "no free slot" if react else "price had not moved", side, react, int(stale))
        self.prices[sym] = price
        voter = e["signal"] in self.vote
        near = []
        for v in self.store.rows("select * from news_events where sym=? and side is not null and t between ? and ?", sym, t - AGREE_HOURS * 3600, t):
            q = self.by.get(v["signal"])
            if q and v["signal"] in self.vote and self.after(datetime.fromisoformat(v["session"]).date(), q["hold"]) >= at.date():
                near.append({"side": v["side"], "w": self.vote[v["signal"]], "family": family(v["signal"]), "origin": v["origin"], "stale": bool(v["stale"]), "signal": v["signal"]})
        score = 0 if stale or not voter else agree(near)
        if score:
            voices = ", ".join(sorted({v["signal"] for v in near if v["side"] == np.sign(score) and not v["stale"]}))
            if self.buy("matrix", sym, int(np.sign(score)), MATRIX_HOLD, price, m, at, voices):
                self.sql.append(("insert into events(ts,kind,text) values(?,?,?)", (at.isoformat(timespec="seconds"), "News", f"{sym}: sources agree on {'up' if score > 0 else 'down'} ({voices})")))
        if took:
            self.sql.append(("insert into events(ts,kind,text) values(?,?,?)", (at.isoformat(timespec="seconds"), "News", f"{sym} {'bought' if side > 0 else 'sold short'} at ${price:,.2f}: {e['signal']}")))
            if voter and len(self.state["random"]) < 200 and random.random() < 0.5:
                day = self.after(at.date(), random.randint(1, 5))
                self.state["random"].append({"sym": sym, "side": side, "hold": max(r["hold"], 1), "at": market.hours(day)[0].timestamp() + 300 * int(random.choice(GRID))})
        return offer

    def _early_vote(self, e, at):
        """Which way the sources agree the moment this story is out. A source that waits for a first reaction has a voice only
        once that is known. Same rule as in the test."""
        if e["signal"] not in self.vote:
            return 0
        me = self.store.rows("select * from news_events where id=?", e["id"])[0]
        if me["stale"]:
            return 0
        near = []
        for v in self.store.rows("select * from news_events where sym=? and session is not null and t between ? and ?", e["sym"], e["t"] - AGREE_HOURS * 3600, e["t"]):
            q = self.by.get(v["signal"])
            if not q or v["signal"] not in self.vote or (v["side"] is None and v["id"] != e["id"]) or self.after(datetime.fromisoformat(v["session"]).date(), q["hold"]) < at.date():
                continue
            if q["mode"] == "fixed" or (v["placed"] and v["placed"] <= e["t"]):
                near.append({"side": q["sign"] if q["mode"] == "fixed" else v["side"], "w": self.vote[v["signal"]], "family": family(v["signal"]), "origin": v["origin"], "stale": bool(v["stale"])})
        return int(np.sign(agree(near)))

    async def _early(self, client, tries, at, fill, m):
        """The bots that may also open trades outside regular hours. Whole-market quotes are free only once 15 minutes old, so
        each trade is booked afterwards, at the price a limit order would have paid at the first moment the rules allowed."""
        done, hits, quotes, days = [], {}, {}, {at.date().toordinal(), market.previous_session(at.date()).toordinal()}
        for e, side, *vote in tries:
            k, sym = self.early[e["signal"]], e["sym"]
            rule, when = self.by[k] | ({"sign": vote[0]} if vote else {}), (at.timestamp(), side, fill(sym), m) if side else None
            if k in self.stopped or self.s[k].get("hold") or self.s[k]["spy"] is None:
                continue
            marks = [t for t in moments(max(e["t"], e["seen"]), at.timestamp(), days) if t >= datetime.fromisoformat(self.s[k]["start"]).timestamp()]  # nothing from before the bot existed
            # as in the test, quotes are looked up only while the bot has a free place at the moment of the news
            b, taken = self.s[k], hits.setdefault(k, [])
            if marks and sym not in b["held"] and sum(t <= e["t"] for t in taken) < SLOTS - len(b["held"]):
                try:
                    early = await self._first_fill(client, sym, rule, max(e["t"], e["seen"]), marks, quotes)
                    if early:
                        when = early
                        taken.append(early[0])
                except Exception as x:  # the usual order stands
                    log.warning("no quotes before the open for %s: %r", sym, x)
            if when:
                done.append((when, k, sym, rule, e["title"] or e["signal"]))
        for (t, side, price, spy), k, sym, rule, why in sorted(done, key=lambda d: d[0][0]):
            if self.buy(k, sym, side, rule["hold"], price, spy, at, why, datetime.fromtimestamp(t, NY)):
                self.sql.append(("insert into events(ts,kind,text) values(?,?,?)", (at.isoformat(timespec="seconds"), "News", f"{sym} {'bought' if side > 0 else 'sold short'} at ${price:,.2f}, order of {datetime.fromtimestamp(t, NY):%b %d %H:%M} New York: {k}")))

    async def _first_fill(self, client, sym, rule, readable, marks, known=None):
        """(moment, side, price, SPY's price) of the first order that would have been filled, or None."""
        iso = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        known = {} if known is None else known  # answers shared by the bots that look at the same stock

        async def ask(path, **params):
            key = (path, *params.values())
            while key not in known:
                r = await client.get(f"{data._ALPACA}/{path}", params=params | {"feed": "sip"}, headers=data._alpaca_headers())
                if getattr(r, "status_code", 200) == 429:
                    await asyncio.sleep(3)
                    continue
                r.raise_for_status()
                known[key] = r.json()
            return known[key]
        bars = {}
        for kind in ("raw", "all"):
            got = (await ask("bars", symbols=f"{sym},SPY", timeframe="5Min", start=iso(readable - 6 * 3600), end=iso(marks[-1]), limit=10000, adjustment=kind)).get("bars") or {}
            bars[kind] = {s: {datetime.fromisoformat(b["t"].replace("Z", "+00:00")).timestamp(): b for b in got.get(s) or []} for s in (sym, "SPY")}

        def last(s, t, kind="raw"):
            old = [b["c"] for a, b in bars[kind][s].items() if a + 300 <= t]
            return old[-1] if old else None
        for t in marks:
            bar, spy = bars["raw"][sym].get(t - 300), last("SPY", t, "all")
            if not bar or bar["v"] * bar["vw"] < MIN_BEFORE or not spy:
                continue
            q = ((await ask(f"{sym}/quotes", start=iso(t - MAX_AGE), end=iso(t + 1), limit=1, sort="desc")).get("quotes") or [None])[0]
            side = rule["sign"]
            if q and rule["mode"] == "follow":  # the first reaction up to this moment, against SPY's
                p0, m0, m1 = last(sym, readable, "all"), last("SPY", readable, "all"), spy
                if not p0 or not m0:
                    return None
                side = int(rule["sign"] * np.sign(np.log((q["ap"] + q["bp"]) / 2 * bars["all"][sym][t - 300]["c"] / bar["c"] / p0) - np.log(m1 / m0)))
            price = limit_fill(q, t, side, 1.0) if side else None
            if price:
                return t, side, price * bars["all"][sym][t - 300]["c"] / bar["c"], spy  # allows for a split or dividend overnight
        return None

    async def _look(self, client):
        """Live prices of what is held, for the page."""
        names = self.held() | {"SPY"}
        for s, q in (await data.fetch_quotes(client, sorted(names))).items():
            self.prices[s] = q["price"]

    async def loop(self):
        if not self.rules:
            self.status = "Waiting for the news test"
            return
        async with data.new_client() as client:
            while True:
                now, pause = datetime.now(NY), 30
                try:
                    if market.is_session(now.date()) and market.hours(now.date())[0] <= now < market.hours(now.date())[1] + timedelta(minutes=60):
                        await self.step(client, now)
                        await self._look(client)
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
            out.append({"id": k, "hold": b.get("hold"), "top": round(b.get("top", config.BOT_CASH), 2), "pnl": round(pnl, 2), "over_spy": round(pnl - config.BOT_CASH * (spy / b["spy_start"] - 1), 2) if spy and b["spy_start"] else None, "closed": w["n"], "won": w["won"], "holds": [{"ticker": s, "side": p["side"], "until": p["until"]} for s, p in b["held"].items()],
                        "rule": {x: r.get(x) for x in ("name", "sign", "mode", "hold", "weight", "family", "qualifies", "proven", "speed", "select", "exam", "rank", "fresh", "right", "full", "stopped", "added", "beats_random", "of")} if r else self.rules.get(k, {})})
        events = self.store.rows("select t, sym, signal, title, side, react, stale, used from news_events order by id desc limit 60")
        return {"status": self.status, "feeds": self.feeds, "bots": out, "events": events, "race": self.rules.get("race"), "tested": self.rules.get("tested"), "luck": self.rules.get("luck")}
