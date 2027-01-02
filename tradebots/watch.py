"""Watches how far each running bot has fallen from its own best value. BOBBY's choice of 2026-12-31: when a bot falls past
the worst drop of its long test, raise an alert, run that test again and let it keep trading. A live bot may lose up to 67%
from its best value, then it is paused for evaluation. """
import json
import logging
from datetime import datetime

import numpy as np
import pandas as pd

from . import config, stops
from .data import NY

log = logging.getLogger("watch")
SCHEMA = """create table if not exists alerts(id integer primary key, kind text, bot text, name text, why text, at text, equity real, fell real, tested real, day text, again text);
create index if not exists alerts_bot on alerts(kind, bot, why);"""
LIMIT = .67
PAUSED = "Down 67% from its best value: paused for evaluation"


def running(service, price) -> list:
    """(group, bot, name, value now, worst drop in its long test) of every bot that trades."""
    out = []

    for b in service.desk.bots:
        if not b.stopped:
            p = price(b.ticker)
            out.append(("daily", str(b.id), f"{b.ticker} {b.rule.name}, {b.book}", b.equity(p), b.info.get("full_mdd")))
    for b in service.fast.bots:
        if not b.stopped:
            p = service.fast.last.get(b.ticker, (None,))[0]
            out.append(("fast", str(b.id), f"{b.ticker} {b.size // 60}m {b.rule.name.replace("-day", "-candle")}, {b.book}", b.equity(p), max(b.info.get("prior_mdd", 0), b.info.get("recent_mdd", 0)) or None))
    tested = catalyst_results(service)
    for k, b in service.catalyst.bots.items():
        if not b.stopped and not b.s["halted"]:
            out.append(("catalyst", k, b.plan.name, b.equity(service.catalyst.prices), tested.get(k, {}).get("full_mdd") or None))
    for r in service.index.page().get("rows", []):
        if r["group"] != "control" and r["live_trades"] and not r["stopped"]:
            out.append(("fund", r["id"], r["name"], config.BOT_CASH + r["live_pnl"], r["all"]["mdd"]))
    for r in service.stocks.page().get("rows", []):
        if r["live_trades"] and not r["stopped"]:
            out.append(("stock", r["id"], r["name"], config.BOT_CASH + r["live_pnl"], (r.get("long") or {}).get("all", {}).get("drop")))
    evening = getattr(service, "evening", None)
    for r in evening.page()["rows"] if evening else []:
        if r["live_trades"] and not r["stopped"]:
            out.append(("evening", r["id"], r["name"] + ", evening", config.BOT_CASH + r["live_pnl"], r["test"]["worst"] / 100))
    for r in service.evening_stocks.page()["rows"] if hasattr(service, "evening_stocks") else []:
        if r["live_trades"] and not r["stopped"]:
            out.append(("evening_stock", r["id"], r["name"] + ", evening", config.BOT_CASH + r["live_pnl"], r["test"]["worst"] / 100))
    longer = getattr(service, "longer", None)
    for r in longer.page()["rows"] if longer else []:
        if r["started"] and not r["stopped"]:
            out.append(("longer", r["id"], r["name"] + ", early and after hours", r["equity"], r["test"]["worst"]))
    for r in service.catalyst_late.page()["rows"] if hasattr(service, "catalyst_late") else []:
        if (r["trades"] or r["holding"]) and not r["stopped"]:  # they pause themselves at 67%
            out.append(("catalyst_late", r["id"], r["name"], r["equity"], r["test"]["worst"]))
    news = getattr(service, "signals", None)
    if news is not None and news.rules:
        for k, b in news.s.items():
            tested = (news.by.get(k) or news.rules.get(k) or {}).get("full") or {}
            if not b.get("hold"):  # they pause themselves at 67%
                out.append(("news", k, f"News: {(news.by.get(k) or {}).get('name') or k}", news.equity(k), abs(tested.get("money_drop") or 0) or None))
    return out


def catalyst_results(service) -> dict:
    path = service.catalyst.folder / "results.pkl"
    if not path.exists():
        return {}
    at = path.stat().st_mtime
    if getattr(service, "_cat_results", (0,))[0] != at:
        df = pd.read_pickle(path).set_index("plan")
        service._cat_results = at, df[["full_mdd", "full_pnl"]].to_dict("index")
    return service._cat_results[1]


def check(service, price) -> int:
    """One pass over every bot. Peaks are the best value each has had so far, starting from its first $1,000."""
    st, now = service.store, datetime.now(NY)
    if getattr(service, "_peaks", None) is None:
        service._peaks = st.get("peaks", {})
    peaks, new, pause = service._peaks, [], []
    told = {(r["kind"], r["bot"], r["why"]) for r in st.rows("select kind, bot, why from alerts")}
    for kind, bot, name, value, worst in running(service, price):
        if not np.isfinite(value):
            continue
        key = f"{kind}:{bot}"
        peaks[key] = top = max(peaks.get(key, config.BOT_CASH), round(float(value), 2))
        fell = 1 - value / top
        if worst and fell > worst and (kind, bot, "drop") not in told:
            new.append((kind, bot, name, "drop", now.isoformat(timespec="seconds"), float(value), float(fell), float(worst), now.date().isoformat(), None))
        if fell >= LIMIT:
            if kind in ("daily", "fast", "fund", "stock", "evening", "longer", "evening_stock"):  # catalyst and news bots pause themselves
                pause.append((kind, bot, PAUSED, now.isoformat(timespec="seconds"), float(value) - config.BOT_CASH))
            if (kind, bot, "limit") not in told:
                new.append((kind, bot, name, "limit", now.isoformat(timespec="seconds"), float(value), float(fell), float(worst or 0), now.date().isoformat(), None))
    with st.write() as db:
        db.executemany("insert into alerts(kind,bot,name,why,at,equity,fell,tested,day,again) values(?,?,?,?,?,?,?,?,?,?)", new)
        db.executemany("insert or ignore into stops values(?,?,?,?,?)", pause)
        db.execute("insert or replace into kv values('peaks',?)", (json.dumps(peaks),))
    if pause:
        stops.mark(service)
    drops = sum(x[3] == "drop" for x in new)
    if drops:
        st.event("Risk", f"{drops:,} bots fell further than they ever did in their long test. They keep trading, and their tests are run again tonight")
    if pause:
        st.event("Risk", f"Paused {len(pause):,} bots that were down 67% from their best value")
    return len(new)


def retest(service):
    """The evening tests cover every bot on history that now includes the drop. Note what each flagged bot's test says now."""
    st = service.store
    todo = st.rows("select * from alerts where again is null")
    if not todo:
        return
    found, daily, bots = {}, service.results, {b.id: b for b in service.desk.bots}
    newest = datetime.strptime(str(int(service.daily["SPY"]["date"][-1])), "%Y%m%d").date().isoformat() if "SPY" in service.daily else ""
    if daily is not None:
        d = daily.set_index(["ticker", "strategy", "book"])
        for r in todo:
            b = bots.get(int(r["bot"])) if r["kind"] == "daily" else None
            if b and newest >= r["day"] and (b.ticker, b.rule.id, b.book) in d.index:
                x = d.loc[(b.ticker, b.rule.id, b.book)]
                found[r["id"]] = {"day": newest, "pnl": round(float(x.full_ret) * config.BOT_CASH, 1), "drop": round(float(x.full_mdd), 3)}
    path, quick = service.fast.folder / "results.pkl", {b.id: b for b in service.fast.bots}
    if path.exists() and any(r["kind"] == "fast" for r in todo) and (st.get("fast_day") or "") >= min(r["day"] for r in todo):
        d = pd.read_pickle(path).set_index(["ticker", "size", "book", "strategy"])
        for r in todo:
            b = quick.get(int(r["bot"])) if r["kind"] == "fast" else None
            if b and st.get("fast_day") >= r["day"] and (b.ticker, b.size, b.book, b.rule.id) in d.index:
                x = d.loc[(b.ticker, b.size, b.book, b.rule.id)]
                found[r["id"]] = {"day": st.get("fast_day"), "pnl": round(float((1 + x.prior_ret) * (1 + x.recent_ret) - 1) * config.BOT_CASH, 1), "drop": round(float(max(x.prior_mdd, x.recent_mdd)), 3)}
    cats, at = catalyst_results(service), (st.get("cat_tested") or [0, 0, ""])[2]
    funds = {r["id"]: r for r in service.index.page().get("rows", [])}
    last = str(service.index.page().get("last") or "")
    last = f"{last[:4]}-{last[4:6]}-{last[6:8]}" if len(last) == 8 else ""
    for r in todo:
        if r["kind"] == "catalyst" and at >= r["day"] and r["bot"] in cats:
            x = cats[r["bot"]]
            found[r["id"]] = {"day": at, "pnl": round(float(x["full_pnl"]), 1), "drop": round(float(x["full_mdd"]), 3)}
        if r["kind"] == "fund" and last >= r["day"] and r["bot"] in funds:
            x = funds[r["bot"]]["all"]
            found[r["id"]] = {"day": last, "pnl": round(x["ret"] * config.BOT_CASH, 1), "drop": round(x["mdd"], 3)}
    with st.write() as db:
        db.executemany("update alerts set again=? where id=?", [(json.dumps(v), k) for k, v in found.items()])


def page(service) -> dict:
    rows = service.store.rows("select * from alerts order by id desc limit 300")
    for r in rows:
        r["again"] = json.loads(r["again"]) if r["again"] else None
    return {"rows": rows, "total": service.store.rows("select count(*) n from alerts")[0]["n"], "retested": service.store.rows("select count(*) n from alerts where again is not null")[0]["n"],
            "still_profitable": sum(bool(r["again"]) and r["again"]["pnl"] > 0 for r in rows), "watched": len(getattr(service, "_peaks", None) or {})}
