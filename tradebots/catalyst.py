"""News-catalyst bots that follow BOBBY's rule sheet: a cash account, long stocks only, fixed risk per trade.

`Account` holds every trading and safety rule. The backtest and the live bots drive the same class, so a rule cannot differ
between them. Bars are 5 minutes, regular hours, numbered from 9:30 New York."""
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np

CASH = 1000.0
LIMIT = 0.67                   # a bot this far below its best value stops until someone turns it back on (replaced the $800 floor, BOBBY 2026-12-31)
DAY_LOSS = 0.05
MAX_OPEN, MAX_TRADES = 2, 4
MIN_PRICE, MIN_VOLUME = 5.0, 2_000_000
RISK, RISK_APLUS = 15.0, 22.5
REL_VOLUME = 2.0
FIRST_ENTRY, LAST_ENTRY = 3, 59  # entry bars: 9:45 (8:45 CT) to 14:25, so nothing fills after 14:30 (1:30 CT)
CHASE, CHASE_UNTIL = 0.08, 12    # a first breakout before 10:30 in a stock already up this much is skipped
MAX_NIGHTS = 3
COST = 0.0005                    # per side, half the spread and a little slippage
STOP_SLIP = 0.0005
# Share of a normal day's volume traded by the end of each 5-minute bar. Median of 120 stock-days, December 2026.
CURVE = np.array([.032, .048, .061, .073, .083, .094, .106, .116, .129, .141, .15, .158, .172, .181, .19, .199, .207, .217, .226, .238, .247, .255, .263, .27, .285, .296, .305, .31, .318, .325, .334, .34, .349, .355, .361, .367, .373, .381, .391,
                  .398, .405, .413, .421, .426, .435, .439, .444, .453, .46, .467, .473, .479, .486, .492, .501, .506, .512, .518, .524, .531, .537, .543, .551, .558, .562, .566, .57, .576, .587, .596, .607, .615, .625, .637, .648, .661, .686, .759])

# ---------------------------------------------------------------- news

KINDS = {"earnings": "Earnings report or raised guidance", "upgrade": "Analyst upgrade", "fda": "FDA or trial success", "deal": "Major contract or partnership"}
_SKIP = re.compile(r"\?|movers|stocks (moving|to watch)|top stories|why .*(shares|stock)|trading (higher|lower)|gainers|losers|preview|ahead of|expected to|to report|options|benzinga|market (update|wrap|clubhouse)|here'?s|\bcould\b|\bmay\b|\bmight\b|\bpending\b|\bseeks?\b|\bsubmi(ts?|ssion)\b|awaiting|application|\bplans? to\b|class action|investigat|lawsuit|law firm|shareholder alert|insider|voting rights|price target|dividend", re.I)
_BAD = re.compile(r"downgrad|\bmiss(es|ed)?\b|(lower|cut|slash|withdraw|reduce)s? .*(guidance|outlook|forecast)|complete response|clinical hold|(fda|ema|agency|regulator).*reject|not approv|fail|delay|terminat|cancell?(s|ed|ation of (contract|order|trial))|recall|protest|worse.than|(public|direct|stock|share|shares|notes|equity|private|market|rights|warrants|atm|priced|upsized|closing of|\$\S+ ?(million|billion)?) offering|\bnot\b|\bno\b.*(benefit|difference)|below (estimate|expect|consensus)|\b(lower|weaker|declining|falling) (profits?|earnings|revenue|sales|results)|(profits?|earnings|revenue|sales) (falls?|drops?|declines?|slump|plunge)", re.I)
_BEAT = re.compile(r"\b(beats?|tops?|exceeds?|surpass(es)?)\b.*(estimate|expectation|consensus|view|forecast|eps|revenue|sales|earnings)|(eps|earnings|sales|revenue).*\b(beats?|tops?|exceeds?|above)\b|better.than.expected", re.I)
_RAISE = re.compile(r"\b(raises?|boosts?|lifts?|hikes?|increases?|ups)\b.*(guidance|outlook|forecast)|(guidance|outlook|forecast)\b.*\b(raised|above)\b", re.I)
_UPGRADE = re.compile(r"\bupgrade[sd]?\b.*\b(buy|outperform|overweight|positive|strong buy|accumulate|add)\b", re.I)
_FDA = re.compile(r"\bfda\b.*(approv|clears?\b|clearance|grants?|breakthrough)|(approval|clearance|cleared|approved|designation)\b.*\bfda\b|(phase (2|3|ii|iii)|pivotal|late.stage)\b.*(positive|met |meets|success|primary endpoint|significant)|(positive|successful)\b.*(phase (2|3|ii|iii)|pivotal|topline)", re.I)
_FDA_TOP = re.compile(r"\bfda\b.*(approves|approval|clears)|(approval|approved)\b.*\bfda\b", re.I)
_DEAL = re.compile(r"\b(awarded|wins?|won|secures?|receives?|lands?|signs?|inks?|bags?)\b.*\b(contracts?|orders?|agreement|deal)\b|\bcontract (worth|valued)|\b(strategic|multi-?year|long.term)\s+(\w+\s+)?(partnership|agreement|collaboration|contract|alliance|deal)\b|\b(supply|purchase) agreement\b", re.I)
_NOT_DEAL = re.compile(r"executive order|court order|acqui|merge|option agreement|credit|loan|financ|facility|\blease|settle|dealer agreement|letter of intent|\bLOI\b|\bMOU\b|memorandum|licen[sc]e to|share purchase|stock purchase|securities purchase|equity purchase|power purchase", re.I)
_BIG = re.compile(r"\$\s?(\d+(?:\.\d+)?)\s?(m|b|million|billion)\b", re.I)
_REPORT = re.compile(r"\bq[1-4]\b.*(\beps\b|earnings|sales|revenue|results)|\b(reports?|posts?|announces?|releases?|delivers?)\b.*(quarter|\bq[1-4]\b|full.year|fiscal (year )?\d{4}).*(results|earnings|revenue|performance)|\b(reports?|posts?)\b.*(quarter|\bq[1-4]\b)|\beps\b.*(beat|miss|estimate|vs)|(first|second|third|fourth).quarter .*results", re.I)
_NOT_REPORT = re.compile(r"preview|upcoming|\bto issue\b|(earnings|results) (call|webcast|release)\b|\bexpects\b|ahead of|\bto (report|announce|host|release|hold|publish|discuss|webcast|present)\b|expected to|will (report|announce|release|host)|\bdates?\b|timing|schedul|conference call|\bwebcast|estimates? (revis|rais|cut|lower|updat|for)|eps estimates|\bprojects\b|\bforecasts? for\b|analysts?|production|deliver(y|ies)|13f|stake|holdings? in\b|transcript", re.I)
_ANALYST = re.compile(r"\b(brent|crude|gold|oil|copper|gdp|s&p 500) .*forecast|(estimates?|forecasts?|eps) for\b|\bprojects\b|^\S+( \S+)? forecasts\b|price target|expects\b", re.I)
_RATING = re.compile(r"\bupgrade[sd]?\b(?=.*\bto\b)|\bdowngrade[sd]?\b", re.I)
_DEBT = re.compile(r"moody|fitch|s&p global ratings|credit rating|senior (un)?secured", re.I)

_SUFFIX = set("inc incorporated corp corporation co company companies ltd limited plc llc lp sa nv ag se ab asa oyj spa the class common stock ordinary shares share american depositary adr ads each representing holdings holding group new a b c of and".split())
_COMMON = set("first american united general national advanced international bank applied global direct standard new energy digital public great western southern northern central financial capital universal allied community".split())
_ALIAS = {"GOOGL": "google", "GOOG": "google", "MMM": "3m", "META": "facebook", "XYZ": "block", "BAC": "bofa", "IBM": "ibm", "HPE": "hpe", "AMZN": "amazon", "BRK.B": "berkshire", "LLY": "lilly", "PG": "procter", "FDX": "fedex", "UPS": "ups", "SPCE": "virgin galactic", "RTX": "raytheon", "LMT": "lockheed", "EL": "estee lauder"}


def _plain(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9& ]", " ", re.sub(r"['.]", "", text))).strip()


@lru_cache(maxsize=40000)
def _short(symbol, name):
    words = [w for w in _plain(re.split(r" (?:Common|Class|Ordinary|American Depos)", name)[0]).split()]
    while words and words[0] == "the":
        words.pop(0)
    keep = words[:1]
    for w in words[1:]:
        if keep[-1] not in _COMMON and len(keep[-1]) > 2 or w in _SUFFIX:
            break
        keep.append(w)
    found = [" ".join(keep)] if keep and len(" ".join(keep)) > 2 else []
    return tuple(found + ([_ALIAS[symbol]] if symbol in _ALIAS else []))


def places(text: str, symbol: str, name: str) -> list:
    """Where a headline names the company. News feeds reuse US tickers for foreign stocks and tag the broker on an upgrade,
    so a tag alone is not enough."""
    flat = _plain(text)
    at = [m.start() for w in _short(symbol, name) for m in re.finditer(rf"\b{re.escape(w)}(s\b|\b)", flat)]
    if len(symbol) > 2 and re.search(rf"\b{re.escape(symbol)}\b", text):
        at += [m.start() for m in re.finditer(rf"\b{re.escape(symbol.lower())}\b", flat)]
    return at


def read_headline(text: str, symbol: str = "", name: str = "") -> dict:
    """{kind: is it a strong one} for good news, plus `report` when the headline is an earnings report of any kind. With a
    company name, a headline that is not about that company says nothing."""
    out = {}
    if name:
        at, rating = places(text, symbol, name), _RATING.search(_plain(text))
        if not at:
            return out
        if rating and not (max(at) > rating.start() or re.search(r"\b(up|down)graded\b|\b(up|down)grade (at|by|from)\b", text, re.I)):
            return out  # the company is the broker here
    if _DEBT.search(text):
        return out
    if _REPORT.search(text) and not _NOT_REPORT.search(text):
        out["report"] = False
    if _BAD.search(text):
        return out | {"_bad": True}
    if _UPGRADE.search(text):  # these often mention a price target too, so they come before the skip list
        return out | {"upgrade": False}
    if _SKIP.search(text) or _ANALYST.search(text):
        return out
    beat, up = bool(_BEAT.search(text)), bool(_RAISE.search(text))
    if beat or up or "report" in out:  # much of the feed says only that results are out; price and volume must then confirm
        out["earnings"] = beat and up
        out["_beat"], out["_raise"] = beat, up
    if _FDA.search(text):
        out["fda"] = bool(_FDA_TOP.search(text))
    if _DEAL.search(text) and not _NOT_DEAL.search(text):
        big = [float(n) * (1000 if u.lower().startswith("b") else 1) for n, u in _BIG.findall(text)]
        out["deal"] = bool(big) and max(big) >= 100
    return out


def catalysts(news: list, until: float) -> dict:
    """Merge a stock's headlines seen by `until` ([time, reading] pairs) into {kind: strong}."""
    out, beat, up, bad = {}, False, False, False
    for ts, r in news:
        if ts <= until:
            beat |= bool(r.get("_beat"))
            up |= bool(r.get("_raise"))
            bad |= bool(r.get("_bad"))
            for k in KINDS:
                if k in r:
                    out[k] = out.get(k, False) or r[k]
    if beat and up:
        out["earnings"] = True
    return {} if bad else out  # good and bad news together is not a clean catalyst


# ---------------------------------------------------------------- setups

@dataclass
class Setup:
    symbol: str
    bar: int            # the finished bar that confirmed it; entry is on the next one
    entry: str          # breakout or pullback
    kinds: dict
    aplus: bool
    close: float
    rel_volume: float
    stops: dict
    floor: float        # VWAP and the 20-day average, still required when the order fills
    ceiling: float      # the no-chase price, if this is a first breakout near the open
    can_hold: bool      # a report just came out, so none can be due within days


def market_weak(spy: dict, qqq: dict) -> np.ndarray:
    """Both index funds under VWAP and yesterday's close, and lower than half an hour ago."""
    weak = []
    for b in (spy, qqq):
        c, was = b["c"], np.concatenate([np.full(6, b["o"][0]), b["c"][:-6]])[:len(b["c"])]
        weak.append((c < vwap(b)) & (c < b["prev"]) & (c < was))
    n = min(len(w) for w in weak)
    return weak[0][:n] & weak[1][:n]


def vwap(b):
    v = np.cumsum(b["v"])
    return np.where(v > 0, np.cumsum(b["w"] * b["v"]) / np.maximum(v, 1e-9), b["c"])


def find_setups(symbol: str, b: dict, news: list, weak: np.ndarray, day_start: float, only=None, last_entry=None) -> list:
    """Every confirmed setup of one stock on one day. b: bars plus prev (close), sma20, adv (shares), last_report (days)."""
    n = min(len(b["c"]), len(weak))
    last_entry = LAST_ENTRY if last_entry is None else last_entry
    if n < FIRST_ENTRY or b["v"][:3].min() <= 0 or b["prev"] < MIN_PRICE or b["adv"] < MIN_VOLUME or not news:
        return []
    o, h, l, c, v = (b[k][:n] for k in "ohlcv")
    vw, rel = vwap(b)[:n], np.cumsum(v) / (b.get("feed_adv", b["adv"]) * b.get("curve", CURVE)[:n])
    top, bottom = h[:3].max(), l[:3].min()
    out, crossed = [], False
    for i in range(FIRST_ENTRY - 1, n):
        broke = i >= 3 and c[i] > top and c[i - 1] <= top
        first, crossed = broke and not crossed, crossed or broke
        if i + 1 > last_entry or (only is not None and i != only):
            continue
        if not (c[i] > vw[i] and c[i] > b["sma20"] and c[i] >= MIN_PRICE and rel[i] >= REL_VOLUME):
            continue
        ceiling = b["prev"] * (1 + CHASE) if first and i + 1 < CHASE_UNTIL else np.inf
        if c[i] >= ceiling:
            continue
        breakout = broke and v[i] > v[i - 1]
        j = max(i - 2, 0)
        pullback = (i >= 3 and h[:i].max() >= vw[i] * 1.01 and (l[j:i + 1] <= vw[j:i + 1] * 1.002).any() and (c[j:i + 1] >= vw[j:i + 1]).all() and c[i] > o[i] and c[i] > c[i - 1])
        if not (breakout or pullback):
            continue
        kinds = catalysts(news, day_start + 300 * (i + 1))
        if not kinds:
            continue
        strong = any(kinds.values())
        if weak[i] and not (strong and rel[i] >= 5):
            continue
        stops = {"vwap": vw[i] * 0.998, "range": bottom - 0.02, "pullback": l[j:i + 1].min() - 0.02}
        for name, hit in (("breakout", breakout), ("pullback", pullback)):
            if hit:
                out.append(Setup(symbol, i, name, kinds, bool(strong and rel[i] >= 4), float(c[i]), float(rel[i]), {k: float(x) for k, x in stops.items()}, float(max(vw[i], b["sma20"])), float(ceiling), b.get("last_report", 999) <= 55 or any("report" in r for ts, r in news if ts <= day_start + 300 * (i + 1))))
    return out


# ---------------------------------------------------------------- bots

@dataclass(frozen=True)
class Plan:
    entry: str      # breakout, pullback or both
    catalyst: str   # any, one of KINDS, or aplus
    stop: str       # vwap, range or pullback
    target: float   # sell half at this many times the risk
    hold: bool      # winners may stay overnight
    size: float     # most of the account one position may use

    @property
    def id(self):
        return "-".join([self.entry, self.catalyst, self.stop, f"{self.target:g}R", "hold" if self.hold else "day", f"{int(self.size * 100)}"])

    @property
    def name(self):
        e = {"breakout": "Breakout", "pullback": "VWAP pullback", "both": "Breakout or pullback"}[self.entry]
        k = {"any": "any catalyst", "aplus": "A+ only", "earnings": "earnings", "upgrade": "upgrades", "fda": "FDA and trials", "deal": "contracts"}[self.catalyst]
        s = {"vwap": "stop under VWAP", "range": "stop under opening range", "pullback": "stop under last low"}[self.stop]
        return f"{e}, {k}, {s}, half off at {self.target:g}x risk, {'may hold overnight' if self.hold else 'flat by close'}, up to {int(self.size * 100)}% per position"


PLANS = [Plan(*x) for x in product(("breakout", "pullback", "both"), ("any", "earnings", "upgrade", "fda", "deal", "aplus"), ("vwap", "range", "pullback"), (1.5, 2.0), (False, True), (0.5, 1.0))]
BY_ID = {p.id: p for p in PLANS}


def by_choice(rows: list) -> list:
    """Average of each number for every choice the bots differ on, to show which part of the idea works."""
    names = {"entry": "Entry", "catalyst": "Catalyst", "stop": "Stop", "target": "Half sold at", "hold": "Overnight", "size": "Largest position"}
    show = {"breakout": "Breakout", "pullback": "VWAP pullback", "both": "Either", "any": "Any catalyst", "aplus": "A+ only", "vwap": "Under VWAP", "range": "Under opening range"}
    out = []
    for f, label in names.items():
        groups = {}
        for r in rows:
            groups.setdefault(getattr(BY_ID[r["id"]], f), []).append(r)
        for v, g in groups.items():
            text = {True: "Winners may stay", False: "Flat by close"}[v] if f == "hold" else f"{v:g}x risk" if f == "target" else f"{int(v * 100)}% of account" if f == "size" else "Under last low" if f == "stop" and v == "pullback" else KINDS[v] if f == "catalyst" and v in KINDS else show[v]
            keys = [k for k in g[0] if k != "id" and all(x[k] is not None for x in g)]
            out.append({"choice": label, "value": text, "bots": len(g)} | {k: float(np.mean([x[k] for x in g])) for k in keys})
    return out


def take_profit(entry: float, risk: float, k: float) -> float:
    """k times the risk, or just ahead of a round number that sits between 1.5 and 2 times the risk."""
    step = 1 if entry < 20 else 5 if entry < 100 else 10 if entry < 500 else 50
    round_number = math.ceil((entry + 1.5 * risk) / step) * step
    odd = round_number - 0.07
    return odd if entry + 1.5 * risk <= odd <= entry + 2 * risk else entry + k * risk


class Account:
    FRESH = {"settled": CASH, "unsettled": [], "open": {}, "trades_today": 0, "banned": [], "day_start": CASH, "halted_day": False, "halted": False, "best": CASH, "trades": 0, "won": 0}

    def __init__(self, plan: Plan, state: dict | None = None):
        self.lag, self.stopped = 1, ""
        self.notes = []  # (stock, what happened, price), for alerts
        self.plan, self.s, self.log = plan, json.loads(json.dumps(self.FRESH | (state or {}))), []

    def equity(self, prices=None) -> float:
        s = self.s
        return float(s["settled"] + sum(x for x, _ in s["unsettled"]) + sum(p["qty"] * (prices or {}).get(t, p["mark"]) for t, p in s["open"].items()))

    def new_day(self, lag=1):
        """Sales settle `lag` sessions later. Only settled cash may buy, as in a real cash account."""
        s, self.lag = self.s, lag
        s["settled"] += sum(x for x, left in s["unsettled"] if left <= 1)
        s.update(unsettled=[[x, left - 1] for x, left in s["unsettled"] if left > 1], trades_today=0, banned=[], halted_day=False)
        s["day_start"] = self.equity()  # only after the money has moved, or it counts twice
        for p in s["open"].values():
            p["nights"] += 1

    def wants(self, x: Setup) -> bool:
        p, s = self.plan, self.s
        return ((p.entry == "both" or p.entry == x.entry) and (p.catalyst == "any" or (x.aplus if p.catalyst == "aplus" else p.catalyst in x.kinds))
                and not self.stopped and not s["halted"] and not s["halted_day"] and len(s["open"]) < MAX_OPEN and s["trades_today"] < MAX_TRADES and x.symbol not in s["open"] and x.symbol not in s["banned"])

    def enter(self, x: Setup, price: float, now) -> bool:
        level = x.stops[self.plan.stop]
        stop, risk = level, price - level
        if not self.wants(x) or not 0.0025 * price <= risk <= 0.06 * price or price < MIN_PRICE or not x.floor < price < min(x.close * 1.01, x.ceiling):  # it fell back or ran away
            return False
        s, paid = self.s, price * (1 + COST)
        budget = min(s["settled"], self.plan.size * self.equity())
        qty = math.floor(min((RISK_APLUS if x.aplus else RISK) / risk, budget / paid) + 1e-9)  # whole shares, which bracket orders need
        if qty < 1:
            return False
        s["settled"] -= qty * paid
        s["trades_today"] += 1
        s["open"][x.symbol] = {"qty": qty, "first": qty, "entry": price, "stop": stop, "bars": 0, "risk": risk, "target": take_profit(price, risk, self.plan.target), "mark": price, "high": price, "cost": qty * paid, "back": 0.0,
                               "half": False, "nights": 0, "can_hold": x.can_hold, "opened": now, "why": x.entry + ": " + ", ".join(x.kinds), "aplus": x.aplus}
        self.check_limits()
        return True

    def _sell(self, t, qty, price, now, reason):
        s, p = self.s, self.s["open"][t]
        got = float(qty * price * (1 - COST))
        self.notes.append((t, reason if qty == p["qty"] else "half sold at target", price, got - qty * p["cost"] / p["first"]))
        s["unsettled"].append([got, self.lag])
        p["back"] += got
        p["qty"] -= qty
        if p["qty"] == 0:
            pnl = p["back"] - p["cost"]
            s["trades"] += 1
            s["won"] += pnl > 0
            if pnl <= 0 or "stop" in reason:
                s["banned"].append(t)
            self.log.append((t, p["first"], p["entry"], p["back"] / p["first"], p["opened"], now, pnl, reason, p["why"], round(pnl / (p["risk"] * p["first"]), 2)))
            del s["open"][t]

    def touch(self, t, o, h, l, now):
        """Prices that traded while the stop and target rested at the broker. If both were reached, the stop is taken first."""
        p = self.s["open"][t]
        if self.stopped:
            return self._sell(t, p["qty"], o * (1 - STOP_SLIP), now, "bot stopped")
        if l <= p["stop"]:
            return self._stop_out(t, min(o, p["stop"]), now)
        if not p["half"] and h >= p["target"]:
            fill = max(o, p["target"])
            half = p["qty"] // 2
            p["half"] = True
            if half == 0:  # a single share cannot be halved
                return self._sell(t, p["qty"], fill, now, "target")
            self._sell(t, half, fill, now, "target")
            p["stop"] = max(p["stop"], p["entry"])
        p["high"] = max(p["high"], h)
        if h == l:  # a single live price, so the order of events is known
            p["mark"] = h
            if h >= p["entry"] + p["risk"]:
                p["stop"] = max(p["stop"], p["entry"])

    def _stop_out(self, t, price, now):
        p = self.s["open"][t]
        self._sell(t, p["qty"], price * (1 - STOP_SLIP), now, "stop" if p["stop"] < p["entry"] else "trailing stop" if p["half"] else "breakeven stop")

    def manage(self, t, lows, close):
        """After each 5-minute bar: breakeven at 1x risk, then trail the runner under higher lows. Stops only move up."""
        p = self.s["open"].get(t)
        if p is None:
            return
        p["mark"] = close
        p["bars"] += 1
        if p["high"] >= p["entry"] + p["risk"]:
            p["stop"] = max(p["stop"], p["entry"])
        if p["half"] and p["bars"] >= 3 and len(lows) >= 3 and lows[-2] < lows[-3] and lows[-2] < lows[-1] and lows[-2] - 0.02 < close:
            p["stop"] = max(p["stop"], float(lows[-2]) - 0.02)

    def check_limits(self, prices=None):
        e = self.equity(prices)
        s, was = self.s, (self.s["halted_day"], self.s["halted"])
        s["halted_day"] = bool(s["halted_day"] or e <= s["day_start"] * (1 - DAY_LOSS))
        s["best"] = max(s["best"], e)
        s["halted"] = bool(s["halted"] or e <= (1 - LIMIT) * s["best"])
        if s["halted"] and not was[1]:
            self.notes.append(("", "fell 67% from their best value and wait for your restart", 0, 0))
        elif s["halted_day"] and not was[0]:
            self.notes.append(("", "hit the 5% daily loss limit and stop until tomorrow", 0, 0))

    def close_day(self, t, price, now, decide=None):
        """Only a winner with no report due may stay the night, with its stop left resting. That is decided on the
        price five minutes before the close, and a sale gets the closing price."""
        p = self.s["open"][t]
        p["mark"] = price
        if not (self.plan.hold and p["can_hold"] and p["nights"] < MAX_NIGHTS and (price if decide is None else decide) >= p["entry"] + p["risk"]):
            self._sell(t, p["qty"], price, now, "close")
        else:
            p["stop"] = max(p["stop"], p["entry"])


# ---------------------------------------------------------------- backtest

def run(plan: Plan, days: list, setups: dict, refill=False) -> dict:
    """days: [{day, start, bars: {symbol: bars}, follow: {(first day, symbol): bars}}]; setups: {day: [Setup]} in time order.
    A held stock is priced from `follow`, on the price scale of the day it was bought. `refill` starts every day with $1,000
    again and clears the 67% stop, to measure the rules themselves in every year. It says nothing about account results."""
    a, curve, bought = Account(plan), [], {}

    def candles(d, t):
        return d["bars"][t] if bought[t] == d["day"] else d["follow"].get((bought[t], t))

    for d in days:
        a.new_day(2 if d["day"] < 20240528 else 1)  # US trades settled in two days until then
        if refill:
            a.s.update(halted=False, unsettled=[], settled=CASH - sum(p["qty"] * p["mark"] for p in a.s["open"].values()), day_start=CASH, best=CASH)
        n, todo, k = d["n"], setups[d["day"]], 0
        for i in range(n):
            held = list(a.s["open"])
            if not held and k >= len(todo):
                break
            for t in held:  # what the opening price alone decides, before any new order
                b = candles(d, t)
                if b is not None and b["v"][i] > 0:
                    a.touch(t, b["o"][i], b["o"][i], b["o"][i], (d["day"], i))
            if held:
                a.check_limits()
            # setups confirmed by the previous bar fill at this bar's open, then this bar can already hit the stop
            while k < len(todo) and todo[k].bar < i - 1:
                k += 1
            while k < len(todo) and todo[k].bar == i - 1:
                x = todo[k]; k += 1
                b = d["bars"][x.symbol]
                if b["v"][i] > 0 and a.wants(x) and a.enter(x, b["o"][i], (d["day"], i)):
                    bought[x.symbol] = d["day"]
                    held.append(x.symbol)
            for t in list(a.s["open"]):
                b = candles(d, t)
                if b is None or i < b.get("first", 0):  # halted, or not open yet: the stop waits
                    continue
                if b["v"][i] > 0:
                    a.touch(t, b["o"][i], b["h"][i], b["l"][i], (d["day"], i))
                    p = a.s["open"].get(t)
                    if p and p["stop"] <= p["entry"] and p["high"] >= p["entry"] + p["risk"] and b["c"][i] <= p["entry"]:
                        # up by the risk and back at the entry within one bar: the stop had moved to the entry by then
                        p["stop"] = p["entry"]
                        a._stop_out(t, p["entry"], (d["day"], i))
                a.manage(t, b["l"][max(i - 2, 0):i + 1], b["c"][i])
            if held:
                a.check_limits()
        for t in list(a.s["open"]):
            b = candles(d, t)
            if b is not None and b["v"][n - 6:].sum() > 0:  # a halted stock cannot be sold at the close
                a.close_day(t, b["c"][n - 1], (d["day"], n), b["c"][n - 2])
            elif a.s["open"][t]["nights"] > MAX_NIGHTS + 1:  # rare: the data ends, so the last known price has to do
                a._sell(t, a.s["open"][t]["qty"], a.s["open"][t]["mark"], (d["day"], n), "no price")
        a.check_limits()
        curve.append(a.equity())
    return {"plan": plan.id, "curve": np.array(curve), "log": a.log, "halted": a.s["halted"]}


def random_entries(days: list, setups: dict, seed: int) -> dict:
    """The same stocks on the same days, with the same stop distances, bought at a random time after the signal.
    If the real entries do no better than these, the timing rules add nothing."""
    g, out = np.random.default_rng(seed), {}
    for d in days:
        new = []
        for x in setups[d["day"]]:
            b, last = d["bars"][x.symbol], min(LAST_ENTRY, d["n"] - 18) - 1
            i = int(g.integers(min(x.bar, last), last + 1))
            c = float(b["c"][i])
            new.append(Setup(x.symbol, i, x.entry, x.kinds, x.aplus, c, x.rel_volume, {k: c * v / x.close for k, v in x.stops.items()}, 0.0, np.inf, x.can_hold))
        out[d["day"]] = sorted(new, key=lambda x: x.bar)
    return out
