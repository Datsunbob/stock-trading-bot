"""The other news bots with early and after-hours buying, by the rules fixed for insider buying in early.py. Prices are looked
up only when the bot has a free place, so years of headlines need few requests. A bot that shorts sells at the best bid.

Checked for timing on 2027-01-01. Volume and quotes were always from before the order. Three things were not as they would be
live, and are fixed: events were left out when the stock did not trade or move by the next morning, which nobody knows the
evening before; places were given out in the order of the news, not of the trades; and a first reaction measured overnight
ignored splits and dividends."""
import asyncio
import json
import pickle
from datetime import datetime, timezone

import httpx
import numpy as np

from .. import data
from ..config import NY
from . import portfolio
from .early import MAX_AGE, MAX_SPREAD, MIN_BEFORE, MIN_SHOWN, SHARES_SINCE, interval, moments
from .falls import falls
from .prices import Slow, seconds
from .run import clean, family, table
from .study import SPLITS, load_five, once_a_day, within

ORDER = ("sec: insider_buy_big", "press: target_raise", "source: The Verge", "press: earnings_beat", "source: Seeking Alpha", "source: CNBC", "sec: 8k_deal_closed", "sec: 13d", "matrix")
ADDED = ("press: upgrade", "sec: holder_buy", "press: offering", "press: target_cut", "sec: shelf", "wire: results_date", "sec: offering", "sec: merger_filing")  # passed the seven-year test of every signal


def fill(q, at, side, wide):
    """What a limit order at the other side's best price pays, or None if that quote is old, wide or too small."""
    if not q or not q["bp"] or not q["ap"] or q["ap"] <= q["bp"] or at + 1 - seconds(q["t"][:26].rstrip("Z") + "+00:00") > MAX_AGE:
        return None
    mid, half = (q["ap"] + q["bp"]) / 2, (q["ap"] - q["bp"]) / 2 * wide
    shown = (q["as"] * q["ap"] if side > 0 else q["bs"] * q["bp"]) * (1 if at >= SHARES_SINCE else 100)
    return mid + side * half if 2 * half / mid <= MAX_SPREAD and shown >= MIN_SHOWN else None


async def added(root):
    await main(root, ADDED)


async def main(root, names=ORDER):
    new = root / "whole"
    x, spy5, closes = await asyncio.to_thread(table, new, True)
    clock, first, code = x["clock"], once_a_day(x), {n: c for c, n in enumerate(x["names"])}
    plain = {k: v[x["ok"]] if isinstance(v, np.ndarray) and len(v) == len(x["ok"]) else v for k, v in x.items()}  # as the usual bots see it
    plain_first, next_days = once_a_day(plain), np.append(clock.day, np.full(25, 10 ** 7))
    result = json.loads((new / "result.json").read_text())
    rules = {r["signal"]: r for r in result["signals"] if "mode" in r}
    with open(new / "daily.pkl", "rb") as f:
        bars = pickle.load(f)["bars"]
    a, z = portfolio.bounds(clock, "full")
    full = load_five(root, "SPY")
    flat = full | {"c": np.ones(len(full["c"])), "w": np.ones(len(full["w"]))}
    days = [datetime.fromordinal(int(d)).date() for d in clock.day[a:z]]
    open_days, keep = set(clock.day.tolist()), new / "extended.json"
    seen = json.loads(keep.read_text()) if keep.exists() else {}
    spy_at = lambda t: float(full["c"][max(np.searchsorted(full["t"], t // 300) - 1, 0)])

    async def look(slow, sym, readable, order):
        """Bars and quotes at each try, up to the first at which either side would fill at double the spread."""
        key = f"{sym}|{int(readable)}"
        if key not in seen:
            tries, out = moments(readable, order, open_days), {"tries": 0, "from": None, "quotes": []}
            if tries:
                out["tries"], before = len(tries), []
                async for _, rows in slow.bars([sym], "5Min", datetime.fromtimestamp(readable - 6 * 3600, timezone.utc), datetime.fromtimestamp(tries[-1], timezone.utc), "raw"):
                    before += [(int(seconds(b["t"])), b["v"] * b["vw"], b["c"]) for b in rows]
                old = [c for t, _, c in before if t + 300 <= readable]
                out["from"], money = old[-1] if old else None, {t: v for t, v, _ in before}
                for t in tries:
                    if money.get(t - 300, 0) < MIN_BEFORE:
                        continue
                    iso = lambda s: datetime.fromtimestamp(s, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    r = await slow.get(f"{data._ALPACA}/{sym}/quotes", {"start": iso(t - MAX_AGE), "end": iso(t + 1), "limit": 1, "sort": "desc", "feed": "sip"})
                    q = ((r or {}).get("quotes") or [None])[0]
                    if q:
                        out["quotes"].append([t, {k: q.get(k) for k in ("t", "bp", "ap", "bs", "as")}])
                        if all(fill(q, t, s, 2.0) for s in (1, -1)):
                            break
            seen[key] = out
        return seen[key]

    def factor(sym, t):
        """Turns a printed price of that day into the test's prices, which allow for later splits and dividends."""
        b = bars[sym]
        d = np.searchsorted(b["day"], datetime.fromtimestamp(t, NY).date().toordinal(), side="right") - 1
        return b["c"][d] / b["raw"][d]

    def early(v, rule, wide):
        """(moment, side, printed price, spread) of the first try that fills, or None."""
        for t, q in v["quotes"]:
            side = rule["sign"]
            if rule["mode"] == "follow":  # the first reaction up to this moment, against SPY's
                if not v["from"]:
                    return None
                move = np.log((q["ap"] + q["bp"]) / 2 / v["from"] * factor(v["sym"], t) / factor(v["sym"], v["readable"])) - np.log(spy_at(t) / spy_at(v["readable"]))
                if not move:
                    continue
                side = int(rule["sign"] * np.sign(move))
            p = fill(q, t, side, wide)
            if p:
                return t, side, p, (q["ap"] - q["bp"]) / ((q["ap"] + q["bp"]) / 2)
        return None

    def result_of(orders):
        orders = sorted(orders, key=lambda o: o[0])  # equal times keep the order the news came in
        alone, _, t = portfolio.account(orders, clock, flat, closes, a, z)
        money, index, _ = portfolio.account(orders, clock, full, closes, a, z)
        top = lambda v: float((np.insert(v, 0, 1000.0) / np.maximum.accumulate(np.insert(v, 0, 1000.0)) - 1).min())
        return {"alone": float(alone[-1]), "money": float(money[-1]), "spy": float(index[-1]), "trades": len(t), "average": float(np.mean([v[4] for v in t])), "worst_alone": top(alone), "worst": top(money), "half_lost": [[str(d) for d in f[:3]] for f in falls(money, days)]}

    async with httpx.AsyncClient(timeout=60) as client:
        slow = Slow(client)
        for name in names:
            if name == "matrix":
                picks = {code[s]: rules[s] for s in result["chosen"]}
                who = lambda c: family(x["names"][c])
                usual = portfolio.matrix_trades(plain, picks, who, lambda i: int(plain["origin"][i]))
                rule = {"mode": "fixed", "sign": 1, "hold": portfolio.MATRIX_HOLD}
                rows = [(o[6], o[3], o[:6]) for o in portfolio.matrix_trades(x, picks, who, lambda i: int(x["origin"][i]), early=True)]
            else:
                rule = rules[name]
                i = plain_first[(plain["fake"][plain_first] == 0) & (plain["sig"][plain_first] == code[name])]
                usual = portfolio.signal_trades(plain, within(plain, i, "full", rule["hold"]), rule)
                i = first[(x["fake"][first] == 0) & (x["sig"][first] == code[name])]
                i = i[(x["k"][i] >= a) & (next_days[x["k"][i] + rule["hold"]] < SPLITS["full"][1].toordinal())]
                side = rule["sign"] * (np.nan_to_num(np.sign(x["react"][i]), nan=1.0) if rule["mode"] == "follow" else np.ones(len(i)))
                side[side == 0] = 1  # the early order finds its own side; the usual one needs a reaction, checked below
                rows = [(int(n), int(s), (int(x["entry"][n]), int(x["k"][n]), int(x["sym"][n]), int(s), rule["hold"], float(x["price"][n]))) for n, s in zip(i, side)]
            print("EXTENDED " + json.dumps(clean({f"{name}, usual bot": result_of(usual)})), flush=True)
            by = {}
            for row in rows:
                by.setdefault(row[2][1], []).append(row)
            for label, wide, extra_half in (("real", 1.0, 0), ("double", 2.0, 0), ("same trades at double", 1.0, 1)):  # the last one skips nothing, so only the cost differs
                held, orders, looked, bought, extra, gain, when, spread = {}, [], 0, 0, 0, [], [], []
                for k in sorted(by):
                    held = {s: u for s, u in held.items() if u >= k}
                    free, today = portfolio.SLOTS - len(held), []
                    hits = []
                    for n, s, o in sorted(by[k], key=lambda r: x["t"][r[0]]):
                        if sum(h <= x["t"][n] for h in hits) < free and o[2] not in held:
                            sym = x["symbols"][o[2]]
                            v = await look(slow, sym, float(x["t"][n]), o[0] * 300.0)
                            looked += 1
                            hit = early(v | {"readable": float(x["t"][n]), "sym": sym}, rule | ({"sign": s} if name == "matrix" else {}), wide)
                            usable = x["ok"][n] and np.isfinite(x["react"][n]) and x["react"][n] != 0
                            if hit:
                                hit = (*hit[:2], hit[2] * (1 + hit[1] * extra_half * hit[3] / 2), hit[3])
                                p = hit[2] * factor(sym, hit[0])
                                if usable:
                                    gain.append(1e4 * hit[1] * (o[5] / p - 1))
                                    when.append(k)
                                else:
                                    extra += 1
                                spread.append(hit[3])
                                hits.append(hit[0])
                                o, bought = (hit[0] // 300, k, o[2], hit[1], o[4], float(p)), bought + 1
                            elif not usable:
                                continue
                            else:
                                gain.append(0.0)
                                when.append(k)
                        elif not (x["ok"][n] and np.isfinite(x["react"][n]) and x["react"][n] != 0):
                            continue
                        today.append(o)
                    for o in sorted(today, key=lambda o: o[0]):
                        if len(held) < portfolio.SLOTS and o[2] not in held:
                            held[o[2]] = k + o[4]
                    orders += today
                keep.write_text(json.dumps(seen))
                mean, low, high = interval(np.array(gain), np.array(when)) if gain else (None, None, None)
                print("EXTENDED " + json.dumps(clean({f"{name}, early bot, {label} spread": result_of(orders) | {"looked_at": looked, "bought_early": bought, "no_usual_order": extra, "middle_spread": float(np.median(spread)) if spread else None, "better_by_bp": mean, "range_90": [low, high]}})), flush=True)
