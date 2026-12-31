"""A second look at one signal's seven-year result: separate bookkeeping, buy times against the SEC's own time stamps, company
size, delisted companies, double costs, one session's delay, and the same bot on the same stocks at other dates."""
import asyncio
import gzip
import json
import pickle
import re
from datetime import date, datetime

import httpx
import numpy as np

from ..config import NY
from . import portfolio, study
from .run import clean, table
from .sec import AGENT, LATENCY
from .study import once_a_day, within

SIGNAL = "sec: insider_buy_big"


def ledger(orders, clock, spy5, closes, first, last, cost=0.0006, spy_cost=0.0001):
    """The same bot written again from scratch: whole books in shares and dollars, nothing shared with portfolio.account.
    Every day the change in value must equal what each holding gained, less fees."""
    spy_at = lambda slot: float(study.last_price(spy5, np.array([slot]))[0])
    price = {k: spy_at(clock.close[k]) for k in range(first - 1, last)}
    cash, spy, book, out, worst, low = 0.0, 1000.0 / price[first - 1], {}, [], 0.0, 0.0
    by = {}
    for o in orders:
        by.setdefault(o[1], []).append(o)
    before = 1000.0
    for k in range(first, last):
        gained, fees, mark, moment = 0.0, 0.0, price[k - 1], price[k - 1]
        for slot, _, s, side, hold, px in by.get(k, []):
            assert side == 1
            now = spy_at(slot)
            total = cash + spy * now + sum(b["n"] * b["last"] for b in book.values())
            if s in book or len(book) >= 5 or k + hold >= last:
                continue
            want = 0.2 * total
            put = min(want, spy * now * (1 - spy_cost))
            if put < want / 2:
                continue
            gained += spy * (now - mark)  # SPY's gain up to this sale, before its share count changes
            mark = now
            spy -= put / now  # raises `put` dollars
            spy -= put * spy_cost / now  # and its fee
            fees += put * spy_cost
            n = put * (1 - cost) / px  # `put` pays for the shares and their cost
            fees += put - n * px
            book[s] = {"n": n, "last": px, "until": k + hold}
            low = min(low, spy)
        gained += spy * (price[k] - mark)
        for s, b in list(book.items()):
            p = closes(s, k)
            if np.isfinite(p):
                gained += b["n"] * (p - b["last"])
                b["last"] = float(p)
            if k >= b["until"]:
                cash += b["n"] * b["last"]
        held = sum(b["n"] * b["last"] for b in book.values())
        share = held / (held + spy * price[k])
        for s, b in list(book.items()):
            if k >= b["until"]:
                sale = b["n"] * b["last"] * cost
                rest = b["n"] * b["last"] - sale
                fees += sale + rest * spy_cost
                spy += rest * (1 - spy_cost) / price[k]
                cash -= b["n"] * b["last"]
                del book[s]
        after = cash + spy * price[k] + sum(b["n"] * b["last"] for b in book.values())
        worst = max(worst, abs(after - before - gained + fees) / before)
        low = min(low, spy, cash if abs(cash) > 1e-6 else 0.0)
        left = 1 - spy * price[k] / after
        out.append((after, share, left, fees))
        before = after
    a = np.array(out)
    return {"end": float(a[-1, 0]), "biggest_unexplained_change": worst, "lowest_holding": low, "share_before_sales": float(a[:, 1].mean()), "share_overnight": float(a[:, 2].mean()), "days_without_stocks": float((a[:, 1] == 0).mean()), "most_in_stocks": float(a[:, 1].max()), "fees": float(a[:, 3].sum())}


def work(root):
    x, spy5, closes = table(root)
    clock, first = x["clock"], once_a_day(x)
    c = x["names"].index(SIGNAL)
    rule = next(r for r in json.loads((root / "result.json").read_text())["signals"] if r["signal"] == SIGNAL)
    a, z = portfolio.bounds(clock, "full")
    i = within(x, first[(x["fake"][first] == 0) & (x["sig"][first] == c)], "full", rule["hold"])
    flat = spy5 | {"c": np.ones(len(spy5["c"])), "w": np.ones(len(spy5["w"]))}
    orders = portfolio.signal_trades(x, i, rule)

    def both(o):
        r = [portfolio.account(o, clock, b, closes, a, z) for b in (flat, spy5)]
        return {"alone": float(r[0][0][-1]), "money": float(r[1][0][-1]), "trades": len(r[1][2]), "average": float(np.mean([t[4] for t in r[1][2]]))}, r[1][2]

    out, done = both(orders)
    say = lambda k, v: print("AUDIT " + json.dumps(clean({k: v})), flush=True)
    say("as reported", out)
    say("second bookkeeping, idle in SPY", ledger(orders, clock, spy5, closes, a, z))
    say("second bookkeeping, idle in cash", ledger(orders, clock, flat, closes, a, z))
    old = portfolio.COST, portfolio.SPY_COST
    for times in (2, 4, 8):
        portfolio.COST, portfolio.SPY_COST = old[0] * times, old[1] * times
        say(f"costs x{times}", both(orders)[0])
    portfolio.COST, portfolio.SPY_COST = old

    # buy time against the moment the SEC accepted the filing
    where = {(int(x["k"][n]), int(x["sym"][n])): n for n in i[::-1]}
    took = [where[(t[1], t[0])] for t in done]
    wait = (x["entry"][took] * 300 - (x["t"][took] - LATENCY)) / 60
    clocked = [datetime.fromtimestamp(float(t) - LATENCY, NY) for t in x["t"][took]]
    minute = np.array([t.hour * 60 + t.minute for t in clocked])
    opened = (x["entry"][took] - clock.open[x["k"][took]]) * 5
    say("buy times", {"trades": len(took), "soonest_minutes": float(wait.min()), "middle_minutes": float(np.median(wait)), "filed_after_close": float((minute >= 960).mean()), "filed_before_open": float((minute < 570).mean()), "filed_in_session": float(((minute >= 570) & (minute < 960)).mean()),
                      "after_close_bought_same_day": int(sum(int(m >= 960) and t.date().toordinal() == int(clock.day[k]) for m, t, k in zip(minute, clocked, x["k"][took]))), "bought_minutes_after_open_at_least": float(opened.min()), "at_first_order_time": float((opened == 5).mean())})
    by_hour = {}
    for m, t in zip(minute, done):
        by_hour.setdefault("after close" if m >= 960 else "before open" if m < 570 else "in session", []).append(t[4])
    say("average by filing time", {k: [len(v), float(np.mean(v))] for k, v in by_hour.items()})

    # size and delisting
    with open(root / "daily.pkl", "rb") as f:
        bars = pickle.load(f)["bars"]
    end, traded, dollars, px = int(bars["SPY"]["day"][-1]), [x["symbols"][t[0]] for t in done], [], []
    for t in done:
        b = bars[x["symbols"][t[0]]]
        d = int(np.searchsorted(b["day"], clock.day[t[1]]))
        dollars.append(float(b["dollars"][max(d - 20, 0):d].mean()))
        px.append(float(b["raw"][max(d - 1, 0)]))
    gone = {s for s in set(traded) if bars[s]["day"][-1] < end - 10}
    with gzip.open(root / "sec_events.json.gz", "rt") as f:
        events = [e for e in json.load(f) if e[2] == "insider_buy_big"]
    n = np.array([t[4] for t in done])
    say("companies", {"stocks": len(set(traded)), "since_delisted": len(gone), "trades_in_them": sum(s in gone for s in traded), "average_in_them": float(n[[s in gone for s in traded]].mean()) if gone else None, "average_in_others": float(n[[s not in gone for s in traded]].mean()),
                      "daily_dollars_low_middle": [float(np.min(dollars)), float(np.median(dollars))], "share_price_low_middle": [float(np.min(px)), float(np.median(px))], "buyings_filed": len(events), "tickers_filed": len({e[1] for e in events}), "tickers_without_prices": len({e[1] for e in events} - set(bars)), "buyings_without_prices": sum(e[1] not in bars for e in events)})
    order = np.argsort(dollars)
    say("average by daily trading, smallest to largest fifth", [[float(np.median(np.array(dollars)[q])), float(n[q].mean())] for q in np.array_split(order, 5)])
    say("spread of results", {str(q): float(np.quantile(n, q)) for q in (0, .05, .25, .5, .75, .95, 1)} | {"won": float((n > 0).mean())})
    years = np.array([date.fromordinal(int(clock.day[t[1]])).year for t in done])
    say("average by year", {int(y): [int((years == y).sum()), float(n[years == y].mean())] for y in np.unique(years)})

    # the same order one session later, at the same time of day
    grid, spy = study.load_grid(root, clock, bars), study.prepare(bars["SPY"], bars["SPY"])
    late = []
    for s in np.unique(x["sym"][i]):
        j = i[x["sym"][i] == s]
        j = j[x["k"][j] + 2 < len(clock.day)]
        t = (clock.open[x["k"][j] + 1] + x["entry"][j] - clock.open[x["k"][j]]) * 300.0 - 1
        if len(t):
            m = study.measure(t, grid[x["symbols"][s]], grid["SPY"], clock, study.prepare(bars[x["symbols"][s]], spy), spy)
            late += [(int(m["entry"][q]), int(m["k"][q]), int(s), 1, rule["hold"], float(m["price"][q])) for q in np.flatnonzero(m["good"])]
    late = sorted({(o[1], o[2]): o for o in sorted(late, reverse=True)}.values())
    say("one session later", both(late)[0] | {"orders": len(late), "orders_before": len(orders)})
    for r in range(1, 6):  # would the machine make money from nothing? same stocks and times of day, other weeks
        j = within(x, first[(x["fake"][first] == r) & (x["sig"][first] == c)], "full", rule["hold"])
        say(f"other dates, set {r}", both(portfolio.signal_trades(x, j, rule))[0])
    g = np.random.default_rng(5)
    keyed = {}
    for e in events:
        keyed.setdefault((e[1], round(e[0])), e[3])
    pick = [(x["symbols"][x["sym"][q]], float(x["t"][q])) for q in g.permutation(took)[:160]]
    return [(s, t, keyed.get((s, round(t)))) for s, t in pick]


async def main(root):
    sample = await asyncio.to_thread(work, root)
    off, seen = [], {}
    async with httpx.AsyncClient(timeout=60, headers=AGENT, follow_redirects=True) as web:
        ciks = {v["ticker"].replace("-", "."): v["cik_str"] for v in (await web.get("https://www.sec.gov/files/company_tickers.json")).json().values()}
        for s, t, acc in sample:
            if not acc or s not in ciks:
                continue
            await asyncio.sleep(0.2)
            r = await web.get(f"https://www.sec.gov/Archives/edgar/data/{ciks[s]}/{acc}.txt")
            m = re.search(r"<ACCEPTANCE-DATETIME>(\d{14})", r.text)
            if m:  # the SEC writes this one in New York time
                true = datetime.strptime(m[1], "%Y%m%d%H%M%S").replace(tzinfo=NY)
                off.append((t - LATENCY - true.timestamp()) / 60)
                seen[true.year] = seen.get(true.year, 0) + 1
    print("AUDIT " + json.dumps(clean({"our filing time minus the SEC's own stamp, minutes": {"checked": len(off), "by_year": seen, "least": min(off, default=None), "most": max(off, default=None), "wrong": sum(abs(v) > 1 for v in off)}})), flush=True)
