"""Bots taken out of trading. A stopped bot opens nothing new, sells what it holds at the next price it sees, and keeps
its whole record. A stop can be undone."""
from datetime import datetime

import numpy as np
import pandas as pd

from . import catalyst, config
from .data import NY

SCHEMA = "create table if not exists stops(kind text, bot text, reason text, at text, pnl real, primary key(kind, bot));"
FAST_MAX = 1800   # fast bots on candles this short or shorter
LOSS = -100.0     # any other bot this far down, in dollars
REASONS = {
    "seconds": "Candles under 1 minute: trading costs took most of the loss",
    "minutes": "1 to 30 minute candles: most trades lost before costs, and past winners mostly did not repeat",
    "catalyst_loss": "Catalyst rules that lost money over the 7-year test",
    "catalyst_none": "Catalyst rules that never found a trade in the test",
    "loss": "Down $100 or more live (a loss limit, not proof that the rule is bad)",
}


def current(store) -> dict:
    return {(r["kind"], r["bot"]): r["reason"] for r in store.rows("select kind, bot, reason from stops")}


def mark(service):
    """Copy the saved stops onto the running bots."""
    s = current(service.store)
    for b in service.desk.bots:
        b.stopped = s.get(("daily", str(b.id)), "")
    for b in service.fast.bots:
        b.stopped = s.get(("fast", str(b.id)), "")
    for k, b in service.catalyst.bots.items():
        b.stopped = s.get(("catalyst", k), "")


def plan(service, price) -> list:
    """(kind, bot, reason, live result) for every bot that should stop."""
    out = []
    for b in service.fast.bots:
        pnl = b.equity(service.fast.last.get(b.ticker, (None,))[0]) - config.BOT_CASH
        why = "seconds" if b.size < 60 else "minutes" if b.size <= FAST_MAX else "loss" if pnl <= LOSS else ""
        out.append(("fast", str(b.id), why, pnl))
    for b in service.desk.bots:
        pnl = b.equity(price(b.ticker)) - config.BOT_CASH
        out.append(("daily", str(b.id), "loss" if pnl <= LOSS else "", pnl))
    path = service.catalyst.folder / "results.pkl"
    tested = pd.read_pickle(path).set_index("plan") if path.exists() else pd.DataFrame()
    for k, b in service.catalyst.bots.items():
        pnl = b.equity(service.catalyst.prices) - catalyst.CASH
        why = "loss" if pnl <= LOSS else ""
        if k in tested.index:
            t = tested.loc[k]
            why = "catalyst_none" if t.full_trades == 0 else "catalyst_loss" if t.full_pnl <= 0 else why
        out.append(("catalyst", k, why, pnl))
    return [x for x in out if x[2]]


def apply(service, price) -> int:
    had = current(service.store)
    new = [x for x in plan(service, price) if x[:2] not in had]
    now = datetime.now(NY).isoformat(timespec="seconds")
    with service.store.write() as db:
        db.executemany("insert into stops values(?,?,?,?,?)", [(k, b, REASONS[why], now, round(float(p), 2)) for k, b, why, p in new])
    mark(service)
    if new:
        service.store.event("Risk", f"Stopped {len(new):,} bots. Their records stay on the lists, and a stop can be undone")
    return len(new)


KINDS = ("daily", "fast", "catalyst", "fund", "stock", "evening", "longer", "evening_stock", "catalyst_late")


def hold(service, kind, bot, reason) -> int:
    """Keep one bot from trading until it is let go again with undo."""
    if kind not in KINDS or not bot or not reason:
        raise ValueError(f"name a kind ({', '.join(KINDS)}), a bot and a reason")
    with service.store.write() as db:
        n = db.execute("insert or ignore into stops values(?,?,?,?,?)", (kind, bot, reason, datetime.now(NY).isoformat(timespec="seconds"), 0.0)).rowcount
    mark(service)
    return n


def undo(service, reason="", kind="", bot="") -> int:
    if not (reason or (kind and bot)):
        raise ValueError("name a reason or one bot")
    with service.store.write() as db:
        n = db.execute("delete from stops where reason=?", (reason,)).rowcount if reason else db.execute("delete from stops where kind=? and bot=?", (kind, bot)).rowcount
    mark(service)
    return n


def report(service, price) -> dict:
    """Figures per group, stopped and still running. Fast-bot costs are estimated from the number of trades."""
    st, rows = service.store, []
    daily = {r["bot"]: r for r in st.rows("select t.bot, count(*) n, sum(pnl>0) won, sum(pnl) pnl, sum(qty*(entry+exit)) traded from trades t group by t.bot")}
    fast = {r["bot"]: r for r in st.rows("select bot, count(*) n, sum(pnl>0) won, sum(pnl) pnl from fast_trades group by bot")}
    cats = {r["plan"]: r for r in st.rows("select plan, count(*) n, sum(pnl>0) won, sum(pnl) pnl from cat_trades group by plan")}
    none = {"n": 0, "won": 0, "pnl": 0.0, "traded": 0.0}
    for b in service.desk.bots:
        t = daily.get(b.id, none)
        rows.append(("Daily, " + ("day trades" if b.rule.style == "day" else "swing"), b.stopped, b.equity(price(b.ticker)) - config.BOT_CASH, t["n"], t["won"], t["pnl"], t["traded"] * b.terms.cost, bool(b.s["side"]), b.s["sessions"], b.s["planned"]))
    for b in service.fast.bots:
        t = fast.get(b.id, none)
        lev = max(b.lev.values())
        rows.append(("Fast, " + ("under 1 minute" if b.size < 60 else "1 to 30 minutes" if b.size <= FAST_MAX else "45 minutes to 4 hours"), b.stopped, b.equity(service.fast.last.get(b.ticker, (None,))[0]) - config.BOT_CASH,
                     t["n"], t["won"], t["pnl"], t["n"] * 2 * b.terms.cost * lev * config.BOT_CASH, bool(b.s["side"]), None, None))
    for k, b in service.catalyst.bots.items():
        t = cats.get(k, none)
        rows.append(("Catalyst rules", b.stopped, b.equity(service.catalyst.prices) - catalyst.CASH, t["n"], t["won"], t["pnl"], None, bool(b.s["open"]), None, None))
    d = pd.DataFrame(rows, columns=["group", "stopped", "live", "closed", "won", "closed_pnl", "cost", "open", "sessions", "planned"])
    g = d.groupby(["group", "stopped"]).agg(bots=("live", "size"), live=("live", "sum"), average=("live", "mean"), closed=("closed", "sum"), won=("won", "sum"), closed_pnl=("closed_pnl", "sum"), cost=("cost", "sum"), open=("open", "sum")).round(2).reset_index()
    seen = d[d.sessions.notna()]
    behind = seen[(seen.sessions < seen.sessions.max())] if len(seen) else seen
    late = [b for b in service.desk.bots if len(seen) and b.s["sessions"] < seen.sessions.max()]
    return {"groups": g.to_dict("records"), "bots": len(d), "stopped": int((d.stopped != "").sum()), "missed_a_session": len(behind),
            "missed": sorted({f"{b.ticker} {int(b.s['sessions'])}" for b in late})[:80], "most_sessions": None if not len(seen) else int(np.nanmax(seen.sessions))}
