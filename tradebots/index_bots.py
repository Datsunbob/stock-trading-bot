"""A small, fixed set of fund strategies meant to beat holding the S&P 500 (SPY, dividends included).

The list and every setting were frozen before any result was seen, on ChatGPT's advice, because testing thousands of rules
mostly finds lucky ones. 2020 to 2023 is for choosing. 2017 to 2019 and 2024 onward only check the choice."""
import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from . import config, data, market
from .config import NY

log = logging.getLogger("index")
VERSION = 2
CASH = "BIL"
SECTORS = ("XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB")
WORLD = ("SPY", "EFA", "EEM", "IEF", "TLT", "GLD", "DBC")
FACTORS = ("USMV", "MTUM", "QUAL", "VLUE")
FUNDS = tuple(dict.fromkeys(("SPY", "QQQ", CASH, "IEF", "GLD", *SECTORS, *WORLD, *FACTORS, "SSO", "QLD")))
CHEAP = {"SPY", "QQQ", "IEF", "TLT", "GLD", CASH, "EFA", "EEM", "SSO", "QLD", "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU"}
COST = {t: 0.0002 if t in CHEAP else 0.0005 for t in FUNDS}
START, CHOOSE, CHECK = 20170101, 20200101, 20240101


@dataclass(frozen=True)
class Rule:
    id: str
    name: str
    kind: str
    args: tuple
    group: str = "main"  # main, leveraged, control, or later: added after its history had been seen


def _rules():
    out = []
    for x in ("SPY", "QQQ"):
        for n in (150, 200):
            out.append(Rule(f"trend-{x}-{n}-bil", f"{x} above its {n}-day average, otherwise T-bills", "trend", (x, x, n, ((CASH, 1.0),))))
        out.append(Rule(f"trend-{x}-200-ief", f"{x} above its 200-day average, otherwise Treasuries", "trend", (x, x, 200, (("IEF", 1.0),))))
        out.append(Rule(f"trend-{x}-200-gold", f"{x} above its 200-day average, otherwise half gold, half T-bills", "trend", (x, x, 200, ((CASH, 0.5), ("GLD", 0.5)))))
    for name, funds in (("sectors", SECTORS), ("asset classes", WORLD), ("factors", FACTORS)):
        for label, new, old in (("6-month", 0, 126), ("12-minus-1-month", 21, 252)):
            out.append(Rule(f"momentum-{name.replace(' ', '-')}-{old}", f"Top 3 {name} by {label} return, monthly", "momentum", (funds, new, old)))
    for x in ("SPY", "QQQ"):
        for n, target in ((20, .15), (60, .12), (60, .15)):
            out.append(Rule(f"vol-{x}-{n}-{int(target * 100)}", f"{x} sized to {target:.0%} volatility over {n} days, weekly", "vol", (x, None, n, target, 1.0)))
    out += [Rule("mix-60-40", "60% SPY, 40% Treasuries", "mix", (("SPY", .6), ("IEF", .4))), Rule("mix-60-30-10", "60% SPY, 30% Treasuries, 10% gold", "mix", (("SPY", .6), ("IEF", .3), ("GLD", .1))),
            Rule("mix-growth", "60% QQQ, 20% Treasuries, 20% gold", "mix", (("QQQ", .6), ("IEF", .2), ("GLD", .2))), Rule("mix-inverse-vol", "SPY, Treasuries and gold weighted by calmness", "inverse", ("SPY", "IEF", "GLD"))]
    out += [Rule("lev-trend-SSO", "2x S&P fund while SPY is above its 200-day average", "trend", ("SPY", "SSO", 200, ((CASH, 1.0),)), "leveraged"), Rule("lev-trend-QLD", "2x Nasdaq fund while QQQ is above its 200-day average", "trend", ("QQQ", "QLD", 200, ((CASH, 1.0),)), "leveraged"),
            Rule("lev-vol-SPY", "SPY sized to 15% volatility, up to 1.5x", "vol", ("SPY", "SSO", 60, .15, 1.5), "leveraged"), Rule("lev-vol-QQQ", "QQQ sized to 15% volatility, up to 1.5x", "vol", ("QQQ", "QLD", 60, .15, 1.5), "leveraged")]
    out += [Rule("later-crash-exit", "Nasdaq with crash exit: QQQ, or T-bills when the trend is down and prices swing wildly", "crash", ("QQQ", 200, 20, .25), "later"),
            Rule("later-ladder", "First of QQQ, SPY, Treasuries that is in an uptrend, otherwise T-bills", "ladder", (("QQQ", "SPY", "IEF"), 200), "later")]
    out += [Rule("hold-SPY", "Hold the S&P 500", "mix", (("SPY", 1.0),), "control"), Rule("hold-QQQ", "Hold the Nasdaq 100", "mix", (("QQQ", 1.0),), "control"), Rule("hold-BIL", "Hold T-bills", "mix", ((CASH, 1.0),), "control")]
    return out


RULES = _rules()
BY_ID = {r.id: r for r in RULES}


def period_ends(dates: np.ndarray, following: int) -> dict:
    """Which sessions are the last of their week, month and quarter. `following` is the session after the newest one."""
    d = [datetime.strptime(str(int(x)), "%Y%m%d") for x in (*dates, following)]
    keys = {"week": [x.isocalendar()[:2] for x in d], "month": [(x.year, x.month) for x in d], "quarter": [(x.year, (x.month - 1) // 3) for x in d]}
    return {k: np.array([a != b for a, b in zip(v, v[1:])]) for k, v in keys.items()}


def in_trend(c, days) -> list:
    """On above 101% of the average, off below 99%, otherwise as before. The first state is on if the close is above it.
    None until there is enough history."""
    total, out, on = np.concatenate([[0.0], np.cumsum(c)]), [], None
    for t in range(len(c)):
        if t >= days - 1:
            avg = (total[t + 1] - total[t + 1 - days]) / days
            on = bool(c[t] > avg) if on is None else True if c[t] > 1.01 * avg else False if c[t] < 0.99 * avg else on
        out.append(on)
    return out


def targets(rule: Rule, px: dict, ends: dict, first: int) -> list:
    """Target weights decided at each close, or None to leave things alone. Row t uses closes up to t only."""
    n, out, k = len(px["SPY"]["c"]), [], rule.kind
    if k == "trend":
        x, hold, days, safe = rule.args
        c = px[x]["c"]
        total = np.concatenate([[0.0], np.cumsum(c)])
        on, was = False, None
        for t in range(n):
            if t >= days - 1:
                avg = (total[t + 1] - total[t + 1 - days]) / days
                on = True if c[t] > 1.01 * avg else False if c[t] < 0.99 * avg else on
            out.append((({hold: 1.0} if on else dict(safe)) if on != was or t == first else None))
            was = on
    elif k in ("crash", "ladder"):
        if k == "crash":
            x, days, short, limit = rule.args
            c, state = px[x]["c"], in_trend(px[x]["c"], days)
            r = np.concatenate([[0.0], c[1:] / c[:-1] - 1])
        else:
            states = {f: in_trend(px[f]["c"], rule.args[1]) for f in rule.args[0]}
        was = None
        for t in range(n):
            pick = was
            if k == "ladder":
                pick = next((f for f in rule.args[0] if states[f][t]), CASH)
            elif t > short and (ends["week"][t] or t == first):
                pick = CASH if state[t] is False and np.std(r[t - short + 1:t + 1], ddof=1) * np.sqrt(252) > limit else x
            out.append({pick: 1.0} if pick is not None and (pick != was or t == first) else None)
            was = pick
    elif k == "momentum":
        funds, new, old = rule.args
        for t in range(n):
            if t < old or not (ends["month"][t] or t == first):
                out.append(None)
                continue
            score = {f: px[f]["c"][t - new] / px[f]["c"][t - old] - 1 for f in (*funds, CASH)}
            w = {}
            for f in sorted(funds, key=lambda f: -score[f])[:3]:
                f = f if score[f] > score[CASH] else CASH
                w[f] = w.get(f, 0) + 1 / 3
            out.append(w)
    elif k == "vol":
        x, double, days, target, cap = rule.args
        c = px[x]["c"]
        r = np.concatenate([[0.0], c[1:] / c[:-1] - 1])
        for t in range(n):
            if t < days or not (ends["week"][t] or t == first):
                out.append(None)
                continue
            e = min(cap, target / (np.std(r[t - days + 1:t + 1], ddof=1) * np.sqrt(252)))
            out.append({x: e, CASH: 1 - e} if e <= 1 else {x: 2 - e, double: e - 1})
    else:
        for t in range(n):
            if t < 60 or not (ends["quarter"][t] or t == first):
                out.append(None)
            elif k == "mix":
                out.append(dict(rule.args))
            else:
                v = {f: 1 / np.std(np.diff(np.log(px[f]["c"][t - 60:t + 1]))) for f in rule.args}
                out.append({f: x / sum(v.values()) for f, x in v.items()})
    return out


def _exposure(rule, w):
    x, double = rule.args[:2]
    return w.get(x, 0) + 2 * w.get(double, 0) if double else w.get(x, 0)


def simulate(rule: Rule, px: dict, ends: dict, first: int, cost=1.0, delay=0) -> dict:
    """Decide at a close, trade at the next open. Old holdings earn the night, new ones earn from the open on."""
    n, want = len(px["SPY"]["c"]), targets(rule, px, ends, first)
    shares, eq, turnover, pending, queue = {}, np.ones(n), np.zeros(n), None, []
    cash, exposure = 1.0, np.zeros(n)
    order, orders = None, []
    for t in range(first, n):
        if t > first:
            if order is not None:
                queue.append((t + delay, order))
            if queue and queue[0][0] <= t:
                w = queue.pop(0)[1]
                value = cash + sum(q * px[f]["o"][t] for f, q in shares.items())
                old = {f: q * px[f]["o"][t] for f, q in shares.items()}
                fee = 0.0
                for _ in range(20):  # the fee is paid out of what is being invested
                    fee = sum(cost * COST[f] * abs(w.get(f, 0) * (value - fee) - old.get(f, 0)) for f in set(w) | set(old))
                turnover[t] = sum(abs(w.get(f, 0) * (value - fee) - old.get(f, 0)) for f in set(w) | set(old)) / value
                shares, cash = {f: x * (value - fee) / px[f]["o"][t] for f, x in w.items() if x > 0}, 0.0
        eq[t] = cash + sum(q * px[f]["c"][t] for f, q in shares.items())
        now = {f: q * px[f]["c"][t] / eq[t] for f, q in shares.items()}
        exposure[t] = sum(x * (2 if f in ("SSO", "QLD") else 1) for f, x in now.items() if f not in (CASH, "IEF", "TLT", "GLD", "DBC"))
        order = want[t]
        if order is not None and rule.kind == "vol" and shares and abs(_exposure(rule, order) - _exposure(rule, now)) < 0.10:
            order = None
        if order is not None and t >= n - 60:
            orders.append([int(px["SPY"]["date"][t]), order])
    return {"equity": eq, "orders": orders, "turnover": turnover, "exposure": exposure, "weights": now, "order": order}


def stats(eq, spy, bil, a, z, turnover=None, exposure=None) -> dict:
    """Numbers for sessions a..z-1, starting from the close before a."""
    e, s, b = (x[a - 1:z] / x[a - 1] for x in (eq, spy, bil))
    r, m, f = (x[1:] / x[:-1] - 1 for x in (e, s, b))
    years, tail = len(r) / 252, np.sort(r)[:max(1, int(len(r) * .05))].mean()
    x, active = r - f, np.log(e[1:] / e[:-1]) - np.log(s[1:] / s[:-1])
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 2 else 0.0
    out = {"ret": e[-1] - 1, "cagr": e[-1] ** (1 / years) - 1, "vol": sd(r) * 252 ** .5, "mdd": (1 - e / np.maximum.accumulate(e)).max(), "sharpe": x.mean() / sd(x) * 252 ** .5 if sd(x) > 1e-9 else 0.0,
           "beta": np.cov(r, m)[0, 1] / np.var(m, ddof=1), "tail": tail, "ir": active.mean() / sd(active) * 252 ** .5 if sd(active) > 1e-9 else 0.0, "worst": r.min()}
    if turnover is not None:
        out |= {"turnover": turnover[a:z].sum() / years, "exposure": exposure[a:z].mean()}
    return {k: float(v) for k, v in out.items()}


def grade(x: dict, s: dict) -> int:
    """0 behind the index, 1 ahead, 2 ahead with no deeper drop and no more swing, 3 also no more beta or bad-day loss."""
    if x["ret"] <= s["ret"]:
        return 0
    if x["mdd"] > s["mdd"] or x["vol"] > s["vol"]:
        return 1
    return 3 if x["beta"] <= 1 and x["tail"] >= s["tail"] else 2


def spa(diff: np.ndarray, block=20, reps=10000, seed=7) -> float:
    """Hansen's test for superior predictive ability: how often luck alone, across every rule tried, would give an edge over
    the index as large as the best one seen. diff: daily log return minus the index's, one column a rule."""
    g, (n, k) = np.random.default_rng(seed), diff.shape
    mean = diff.mean(0)
    x, q = diff - mean, 1 / block
    var = (x ** 2).mean(0)
    for lag in range(1, n):
        weight = (1 - lag / n) * (1 - q) ** lag + lag / n * (1 - q) ** (n - lag)
        var += 2 * weight * (x[lag:] * x[:-lag]).mean(0) * (n - lag) / n
    sd = np.sqrt(np.maximum(var, 1e-14))
    stat = max(0.0, (np.sqrt(n) * mean / sd).max())
    centre = np.where(mean * np.sqrt(n) / sd >= -np.sqrt(2 * np.log(np.log(n))), mean, 0.0)
    total, hits = np.vstack([np.zeros(k), np.cumsum(np.vstack([diff, diff]), 0)]), 0
    for _ in range(reps):
        s, left = np.zeros(k), n
        while left > 0:
            size = min(int(g.geometric(q)), left)
            at = int(g.integers(n))
            size = min(size, n)
            s += total[at + size] - total[at]
            left -= size
        hits += max(0.0, (np.sqrt(n) * (s / n - centre) / sd).max()) >= stat
    return hits / reps


def study(raw: dict, following: int) -> dict:
    """Every rule over every period, the frozen choice, and the luck test."""
    dates = raw["SPY"]["date"]
    for f in FUNDS:
        dates = np.intersect1d(dates, raw[f]["date"])
    missing = len(raw["SPY"]["date"]) - len(dates)
    if missing > 2 or dates[0] > 20160201:
        raise RuntimeError(f"fund history is incomplete: {missing} sessions missing, starts {int(dates[0])}")
    px = {f: {k: raw[f][k][np.isin(raw[f]["date"], dates)] for k in ("o", "h", "l", "c", "date")} for f in FUNDS}
    ends, first = period_ends(dates, following), int(np.searchsorted(dates, START)) - 1
    if first < 0 or first < 200:
        raise RuntimeError("not enough history before the test starts")
    at = [int(np.searchsorted(dates, x)) for x in (START, CHOOSE, CHECK)] + [len(dates)]
    seven = max(at[0], int(np.searchsorted(dates, dates[-1] - 70000, "right")))
    parts = {"early": (at[0], at[1]), "choose": (at[1], at[2]), "check": (at[2], at[3]), "seven": (seven, at[3]), "all": (at[0], at[3])}
    # the first decision is made at the close before the test starts, so every curve starts fully invested
    runs = {r.id: simulate(r, px, ends, first) for r in RULES}
    for k in runs.values():
        k["equity"][:first + 1] = 1.0
    spy, bil = runs["hold-SPY"]["equity"], runs["hold-BIL"]["equity"]
    years = sorted({int(d) // 10000 for d in dates[at[0]:]})
    rows = []
    for r in RULES:
        k = runs[r.id]
        row = {"id": r.id, "name": r.name, "group": r.group, "weights": {f: float(x) for f, x in k["weights"].items()}, "orders": k["orders"]}
        for p, (a, z) in parts.items():
            row[p] = stats(k["equity"], spy, bil, a, z, k["turnover"], k["exposure"])
        row["years"] = {y: round(float(k["equity"][z - 1] / k["equity"][a - 1] - 1), 4) for y in years for a, z in [(int(np.searchsorted(dates, y * 10000)), int(np.searchsorted(dates, (y + 1) * 10000)))]}
        for name, kw in (("double_cost", {"cost": 2.0}), ("late", {"delay": 1})):
            e = simulate(r, px, ends, first, **kw)["equity"]
            row[name] = round(float(e[-1] / e[seven - 1] - 1), 4)
        rows.append(row)
    marks = {p: next(x for x in rows if x["id"] == "hold-SPY")[p] for p in parts}
    for x in rows:
        x["grade"] = {p: grade(x[p], marks[p]) for p in parts}
        x["profitable"] = x["seven"]["ret"] > 0
        x["beats_spy"] = x["group"] != "control" and x["grade"]["choose"] > 0 and x["grade"]["check"] > 0
        x["no_more_risk"] = x["beats_spy"] and min(x["grade"]["choose"], x["grade"]["check"]) >= 2
    logs = {i: np.diff(np.log(k["equity"])) for i, k in runs.items()}
    luck, chosen = {}, {}
    for g in ("main", "leveraged"):
        ids = [r.id for r in RULES if r.group == g]
        a, z = parts["choose"]
        luck[g] = {str(b): spa(np.column_stack([logs[i][a - 1:z - 1] - logs["hold-SPY"][a - 1:z - 1] for i in ids]), b) for b in (5, 20, 60)}
        fit = [x for x in rows if x["group"] == g and x["grade"]["choose"] >= 2]
        chosen[g] = max(fit, key=lambda x: x["choose"]["cagr"])["id"] if fit else None
    return {"version": VERSION, "last": int(dates[-1]), "missing": missing, "rows": rows, "spy": marks, "luck": luck, "chosen": chosen, "from": int(dates[seven])}


# ---------------------------------------------------------------- live

class IndexDesk:
    """Paper copies of every rule. A new one buys the rule's current holdings, then trades whenever the rule does."""

    KEY, KIND = "index", "fund"  # KIND: its name in the list of stopped bots

    def __init__(self, store):
        self.store, self.prices, self.status = store, store.get(f"{self.KEY}_prices", {}), "Starting"
        self.s = store.get(f"{self.KEY}_bots", {})
        self.study = store.get("index_study")

    async def refresh(self, client):
        now = datetime.now(NY)
        d = now.date()
        last = d if market.is_session(d) and now > market.hours(d)[1] + timedelta(minutes=30) else market.previous_session(d)
        if self.study and self.study["version"] == VERSION and self.study.get("asked") == last.isoformat():
            return
        self.status = "Testing the fund strategies"
        raw = await data.fetch_daily(list(FUNDS), datetime(2015, 12, 28))
        raw = {f: {k: x[b["date"] <= market.as_int(last)] for k, x in b.items()} for f, b in raw.items()}
        following = market.next_open(market.hours(last)[1] + timedelta(minutes=1)).date()
        found = await asyncio.to_thread(study, raw, market.as_int(following))
        if found["last"] != market.as_int(last):
            raise RuntimeError("the newest session is not available yet")
        self.study = found | {"asked": last.isoformat()}
        self.store.set("index_study", self.study)
        for r in self.study["rows"]:
            if r["group"] == "later" and r["id"] not in self.store.get("index_started", []):
                continue  # these wait until their past results have been checked
            b = self.s.setdefault(r["id"], {"cash": config.BOT_CASH, "shares": {}, "trades": 0, "start": None})
            if not b["shares"]:
                b["want"] = (r["orders"][-1][1] if r["orders"] and r["orders"][-1][0] == found["last"] else r["weights"])
            else:  # the newest instruction since this bot last looked, even if the service was down for a while
                new = [w for day, w in r["orders"] if day > b["seen"]]
                b["want"] = new[-1] if new else b.get("want")
            b["seen"] = found["last"]
        self.store.set(f"{self.KEY}_bots", self.s)

    def start(self, rule):
        """Let a rule from the later group trade. It buys at the next open."""
        if BY_ID[rule].group != "later":
            raise KeyError(rule)
        self.store.set("index_started", sorted({*self.store.get("index_started", []), rule}))
        if self.study:
            self.study["asked"] = None  # the next pass gives it its holdings
            self.store.set("index_study", self.study)

    async def _adjust(self, client, today):
        """Bring share counts up to date for splits and reinvested dividends, as the backtest's prices do. For the last day a
        bot was brought up to date, raw close over adjusted close is the effect of everything since."""
        work, now = {}, today.isoformat()
        for b in self.s.values():
            for f in b["shares"]:
                day = b.get("late", {}).get(f, b["adjusted"])
                if day != now:
                    work.setdefault(day, []).append((b, f))
        for day, items in sorted(work.items()):
            held = sorted({f for _, f in items})
            d, got = datetime.fromisoformat(day).replace(tzinfo=NY), {}
            for adj in ("raw", "all"):
                got[adj] = {}
                for i in range(0, len(held), 200):
                    r = await client.get(f"{data._ALPACA}/bars", params={"symbols": ",".join(held[i:i + 200]), "timeframe": "1Day", "start": d.isoformat(), "end": (d + timedelta(hours=20)).isoformat(), "adjustment": adj, "feed": "sip", "limit": 1000}, headers=data._alpaca_headers())
                    r.raise_for_status()
                    got[adj] |= {f: b[0]["c"] for f, b in (r.json().get("bars") or {}).items() if b}
            known = set(got["raw"]) & set(got["all"])
            if self.KEY == "index" and set(held) - known:
                raise RuntimeError("closing prices are missing for the dividend check")
            for b, f in items:
                late = b.setdefault("late", {})
                if f not in known:
                    late[f] = day  # tried again tomorrow, from the same day
                    continue
                late.pop(f, None)
                k = got["raw"][f] / got["all"][f]
                if abs(k - 1) > 5e-5:  # smaller is rounding in the prices
                    b["shares"][f] *= k
        if work:
            for b in self.s.values():
                if b["shares"]:
                    b["adjusted"] = now
            self.store.set(f"{self.KEY}_bots", self.s)

    def paused(self) -> dict:
        """{bot: reason}. A paused bot sells everything, keeps the cash and follows no instruction until it is let go again."""
        return {r["bot"]: r["reason"] for r in self.store.rows("select bot, reason from stops where kind=?", self.KIND)}

    def traded(self, name, b, before, now):
        """Called after every trade, with the shares held before it."""

    def names(self) -> list:
        return list(FUNDS)

    def cost(self, f) -> float:
        return COST[f]

    def reachable(self, w, b, fresh, now):
        """What to trade towards now, or None to wait. Funds always trade, so all of them must have a price from today."""
        return w if set(w) | set(b["shares"]) <= fresh else None

    def value(self, b):
        return b["cash"] + sum(q * self.prices.get(f, b.get("paid", {}).get(f, 0)) for f, q in b["shares"].items())

    async def step(self, client, now):
        q = await data.fetch_quotes(client, self.names())
        opened = market.hours(now.date())[0].timestamp()
        seen = {f for f, x in q.items() if x["time"] >= opened + 60}
        off = self.paused()
        need = {f for i, b in self.s.items() if b.get("want") or i in off and b["shares"] for f in (*(b.get("want") or {}), *b["shares"])} - seen
        if need and now.timestamp() >= opened + 1080:  # no trade on the live feed yet: use all exchanges, 16 minutes late
            q |= {f: x for f, x in (await data.late_quotes(client, sorted(need), now)).items() if x["time"] >= opened + 60}
        self.prices |= {f: x["price"] for f, x in q.items()}
        self.store.set(f"{self.KEY}_prices", self.prices)
        fresh = {f for f, x in q.items() if x["time"] >= opened + 60}
        if (now - market.hours(now.date())[0]).total_seconds() < 60:
            return
        await self._adjust(client, now.date())
        changed = False
        for i, b in self.s.items():
            w = b.get("want")
            if i in off:
                w = self.reachable({}, b, fresh, now) if b["shares"] else None
                if w is None or w and set(w) == set(b["shares"]):  # nothing that can be sold now
                    continue
            else:
                w = w and self.reachable(w, b, fresh, now)
                if not w:
                    continue
            value = self.value(b)
            old = {f: n * self.prices[f] for f, n in b["shares"].items()}
            fee = 0.0
            for _ in range(20):
                fee = sum(self.cost(f) * abs(w.get(f, 0) * (value - fee) - old.get(f, 0)) for f in set(w) | set(old))
            traded = sum(abs(w.get(f, 0) * (value - fee) - old.get(f, 0)) for f in set(w) | set(old))
            if not b["start"] and i in BY_ID and BY_ID[i].group == "later":  # measured against the index from its own first day
                b["spy_from"] = self.value(self.s["hold-SPY"])
            before = dict(b["shares"])
            b.update(shares={f: x * (value - fee) / self.prices[f] for f, x in w.items() if x > 0}, cash=(value - fee) * max(0.0, 1 - sum(w.values())) if i in off else 0.0, want=None, trades=b["trades"] + (traded > 0.01), adjusted=now.date().isoformat(), start=b["start"] or now.isoformat(timespec="minutes"), paid={f: self.prices[f] for f in w})
            b["late"] = {f: x for f, x in b.get("late", {}).items() if f in b["shares"] and f in before}
            self.traded(i, b, before, now)
            changed = True
        if changed:
            self.store.set(f"{self.KEY}_bots", self.s)

    async def loop(self):
        async with data.new_client(30) as client:
            while True:
                pause = 60
                try:
                    now = datetime.now(NY)
                    is_open = market.is_session(now.date()) and market.hours(now.date())[0] <= now < market.hours(now.date())[1]
                    await self.refresh(client)  # returns at once unless a session has finished since
                    if is_open:
                        await self.step(client, now)
                    else:
                        pause = 300
                    self.status = "Trading" if is_open else "Waiting for the next open"
                except Exception as e:
                    log.exception("index bots failed")
                    self.status = f"Retrying after {type(e).__name__}: {str(e)[:100]}"
                await asyncio.sleep(pause)

    def page(self):
        if not self.study:
            return {"status": self.status, "rows": []}
        rows, off = [], self.paused()
        for r in self.study["rows"]:
            b = self.s.get(r["id"])
            rows.append(r | {"live_pnl": round(self.value(b) - config.BOT_CASH, 2) if b and b["start"] else 0.0, "stopped": off.get(r["id"], ""), "live_trades": b["trades"] if b else 0, "holding": sorted(b["shares"]) if b else [], "next": b.get("want") if b else None})
        spy = next(r["live_pnl"] for r in rows if r["id"] == "hold-SPY")
        for r in rows:
            since = (self.s.get(r["id"]) or {}).get("spy_from")
            r["live_over_spy"] = round(r["live_pnl"] - (spy if since is None else config.BOT_CASH * ((config.BOT_CASH + spy) / since - 1)), 2) if r["group"] != "later" or r["holding"] else None
        return {k: self.study[k] for k in ("last", "from", "spy", "luck", "chosen", "missing")} | {"status": self.status, "rows": rows}
