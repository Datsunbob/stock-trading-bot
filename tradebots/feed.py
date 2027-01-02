"""The read-only ranking feed: every group of bots, the best bots live and in the long test, and finished tests.

Money is after costs, in dollars. Times are unix seconds. What is not known is null, never 0.
feed_static.json holds what the service cannot work out itself: ChatGPT's verdicts by bot, tests done elsewhere, counts."""
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import catalyst, config, fast
from .data import NY
from .engine import LONG_BOOK

KNOWN = json.loads((Path(__file__).parent / "feed_static.json").read_text())
TOP = 300
DAILY, SECONDS, MINUTES, HOURS, CATALYST, FUNDS, EVENING, NEWS, STOCKS, LONGER, EVENING_STOCKS, CATALYST_LATE = ("Daily bots", "Fast bots, under 1 minute", "Fast bots, 1 to 30 minutes", "Fast bots, 45 minutes to 4 hours", "Catalyst bots", "Fund bots", "Fund bots, evening", "News bots", "Stock portfolios", "Fast bots, early and after hours", "Stock portfolios, evening", "Catalyst bots, early and evening")
ORDER = [DAILY, HOURS, LONGER, MINUTES, SECONDS, CATALYST, CATALYST_LATE, FUNDS, EVENING, NEWS, STOCKS, EVENING_STOCKS]


def unix(x):
    """Text or seconds as unix seconds. Text without a zone is New York time."""
    if x in (None, "", 0):
        return None
    if isinstance(x, (int, float)):
        return int(x)
    t = datetime.fromisoformat(x)
    return int((t if t.tzinfo else t.replace(tzinfo=NY)).timestamp())


def _test(pnl, spy, worst, passed, years, chatgpt, as_of):
    return {"years": years, "end_per_1000": None if pnl is None else round(1000 + pnl, 2), "benchmark_per_1000": None if spy is None else round(1000 + spy, 2), "worst_fall_pct": worst, "passed": passed, "chatgpt": chatgpt, "as_of": as_of}


def _verdict(key):
    return KNOWN["chatgpt"].get(key, "not checked")


def _kept(key, kept, day):
    """The long test of a daily or fast bot. 1 to 30 minute bots use the test at real trading costs."""
    r = kept.get(key)
    if not r:
        return None
    pnl, worst, spy = r["pnl"], round(100 * r["worst"], 1), r.get("spy_pnl")
    passed = pnl > 0 and (not r["hold"] or r["early"] or (spy is not None and pnl > spy))
    if key in KNOWN["real_cost"]:
        pnl, worst, passed = KNOWN["real_cost"][key]
    return _test(pnl, spy, worst, bool(passed), min(config.YEARS, len(r["years"])) if r.get("years") else None, _verdict(key), day)


def _last(store, table, bot):
    return {r["b"]: unix(r["t"]) for r in store.rows(f"select {bot} b, max(closed) t from {table} group by {bot}")}, {r["b"]: r["n"] for r in store.rows(f"select {bot} b, count(*) n from {table} group by {bot}")}


def _span(t):
    a, b = t.get("first_trade") or t.get("from"), t.get("last_trade") or t.get("to")
    return min(config.YEARS, round((unix(b) - unix(a)) / 31557600)) if a and b else config.YEARS


def _later(*x):
    return max((t for t in x if t), default=None)


def bots(service, price) -> list:
    st, out = service.store, []
    kept = st.get("falls", {})
    day = KNOWN["as_of"]

    def add(key, name, group, stopped, started, equity, trades, holding, last, test):
        out.append({"id": key, "name": name, "group": group, "status": "stopped" if stopped else "running", "started_at": started, "start_money": config.BOT_CASH, "equity": round(equity, 2), "trades": trades, "last_trade_at": last, "test": test, "_traded": bool(trades or holding)})
    book = lambda b: "long only" if b == LONG_BOOK else "leveraged, long and short"
    when, count = _last(st, "trades", "bot")
    made = {r["id"]: unix(r["created"]) for r in st.rows("select id, created from bots")}
    for b in service.desk.bots:
        key = f"daily:{b.id}"
        add(key, f"{b.ticker} daily, {b.rule.name}, {book(b.book)}", DAILY, b.stopped, made.get(b.id), b.equity(price(b.ticker)), count.get(b.id, 0), b.s["side"], _later(when.get(b.id), unix(b.s["opened"]) if b.s["side"] else None), _kept(key, kept, day))
    when, count = _last(st, "fast_trades", "bot")
    made = {r["id"]: unix(r["created"]) for r in st.rows("select id, created from fast_bots")}
    for b in service.fast.bots:
        key, p = f"fast:{b.id}", service.fast.last.get(b.ticker, (None,))[0]
        group = SECONDS if b.size < 60 else MINUTES if b.size <= 1800 else HOURS
        add(key, f"{b.ticker} {fast.label(b.size)}, {b.rule.name.replace('-day', '-candle')}, {book(b.book)}", group, b.stopped, made.get(b.id), b.equity(p), b.s["trades"], b.s["side"], _later(when.get(b.id), unix(b.s["opened"]) if b.s["side"] else None), _kept(key, kept, day))
    when, _ = _last(st, "cat_trades", "plan")
    for k, b in service.catalyst.bots.items():
        t = KNOWN["catalyst"].get(k)
        test = _test(t[0], None, t[1], t[0] > 0 and t[1] < 50, config.YEARS, _verdict(f"catalyst:{k}"), day) if t else None
        halted = b.s["halted"] or b.stopped
        add(f"catalyst:{k}", f"Catalyst: {b.plan.name}", CATALYST, halted, None, b.equity(service.catalyst.prices), b.s["trades"], b.s["open"], _later(when.get(k), *(unix(p.get("opened")) for p in b.s["open"].values())), test)
    page = service.index.page()
    spy = next((r["seven"]["ret"] * 1000 for r in page["rows"] if r["id"] == "hold-SPY"), None)
    for r in page["rows"]:
        if r["group"] != "control":
            t = r["seven"]
            add(f"fund:{r['id']}", r["name"], FUNDS, r["stopped"], unix((service.index.s.get(r["id"]) or {}).get("start")), config.BOT_CASH + r["live_pnl"], r["live_trades"], r["holding"], None, _test(1000 * t["ret"], spy, round(100 * t["mdd"], 1), t["ret"] > 0 and (t["mdd"] < .5 or 1000 * t["ret"] > spy), config.YEARS, _verdict(f"fund:{r['id']}"), day))
    for r in service.evening.page()["rows"]:
        t = r["test"]
        add(r["id"], r["name"] + ", evening", EVENING, r["stopped"], unix(r["started"]), config.BOT_CASH + r["live_pnl"], r["live_trades"], r["holding"], None, _test(t["pnl"], t["spy"], t["worst"], True, config.YEARS, "agree", day))
    for r in service.evening_stocks.page()["rows"]:
        t = r["test"]
        add(r["id"], r["name"] + ", evening", EVENING_STOCKS, r["stopped"], unix(r["started"]), config.BOT_CASH + r["live_pnl"], r["live_trades"], r["holding"], None, _test(t["pnl"], t["spy"], t["worst"], True, config.YEARS, "agree", day))
    for r in service.catalyst_late.page()["rows"]:
        t = r["test"]
        add(r["id"], f"Catalyst: {r['name']}", CATALYST_LATE, r["stopped"], None, r["equity"], r["trades"], r["holding"], r["last_trade"], _test(t["pnl"], t["spy"], round(100 * t["worst"], 1), True, config.YEARS, "agree", day))
    for r in service.longer.page()["rows"]:
        t = r["test"]
        add(r["id"], f"{r['ticker']} {fast.label(60 * r['minutes'])} with early and after hours, {r['name'].split(' ', 2)[2].replace('-day', '-candle')}, {book(r['book'])}", LONGER, r["stopped"], unix(r["started"]), r["equity"], r["trades"], r["side"], r["last_trade"], _test(t["pnl"], t["spy"], round(100 * t["worst"], 1), True, config.YEARS, "agree", day))
    page, (when, _) = service.signals.page(), _last(st, "news_trades", "bot")
    for r in page["bots"]:
        if r["id"] == "random":  # a comparison, not a bot to rank
            continue
        rule = r["rule"] or {}
        t, n = rule.get("full") or {}, KNOWN["news"].get(r["id"], {})
        test = _test(t["alone"] - 1000, t["spy"] - 1000, round(-100 * t["alone_drop"], 1), n.get("passed"), _span(t), n.get("chatgpt", "not checked"), t.get("to")) if "alone" in t else None
        add(f"news:{r['id']}", rule.get("name") or {"matrix": "News sources that agree"}.get(r["id"], r["id"]), NEWS, rule.get("stopped"), unix((service.signals.s.get(r["id"]) or {}).get("start")), config.BOT_CASH + r["pnl"], r["closed"], r["holds"], when.get(r["id"]), test)
    for r in service.stocks.page()["rows"]:
        t = (r["long"] or {}).get("seven")
        test = _test(t["pnl"], t["spy_pnl"], round(100 * t["drop"], 1), r["id"] not in KNOWN["stocks_failed"], round(t["years"]), _verdict(f"stock:{r['id']}"), day) if t else None
        add(f"stock:{r['id']}", r["name"], STOCKS, r["stopped"], unix((service.stocks.s.get(r["id"]) or {}).get("start")), config.BOT_CASH + r["live_pnl"], r["live_trades"], r["holding"], None, test)
    return out


def build(service, price) -> dict:
    every, groups = bots(service, price), []
    ahead = lambda b: b["status"] == "running" and b["_traded"] and b["equity"] > b["start_money"] + 1e-6
    for g in ORDER:
        x = [b for b in every if b["group"] == g]
        run = [b for b in x if b["status"] == "running"]
        tests = [b["test"]["passed"] for b in x if b["test"] and b["test"]["passed"] is not None]
        fixed = KNOWN["groups"].get(g, {})
        groups.append({"name": g, "tested": fixed.get("tested"), "passed": fixed["passed"] if "passed" in fixed else sum(tests) if tests else None, "running": len(run), "stopped": len(x) - len(run), "traded_live": sum(b["_traded"] for b in run), "ahead_live": sum(map(ahead, run)),
                       "live_pnl": round(sum(b["equity"] - b["start_money"] for b in run), 2), "start_money": config.BOT_CASH * len(run), "stopped_live_pnl": round(sum(b["equity"] - b["start_money"] for b in x if b["status"] == "stopped"), 2)})
    live = sorted(filter(ahead, every), key=lambda b: b["start_money"] - b["equity"])[:TOP]
    best = sorted((b for b in every if b["test"] and b["test"]["end_per_1000"] is not None), key=lambda b: -b["test"]["end_per_1000"])[:TOP]
    picked = {b["id"]: {k: v for k, v in b.items() if k != "_traded"} for b in live + best}
    bench, p = service.store.get("benchmark"), price("SPY")
    return _plain({"updated_at": int(time.time()), "benchmark": {"name": "S&P 500 (SPY), price only", "pct": round(100 * (p / bench["start"] - 1), 2) if bench and p else None}, "groups": groups, "bots": list(picked.values()), "tests": KNOWN["tests"]})


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x
