"""Loads every event, runs the study once, and writes the result to the log and the volume."""
import asyncio
import json
from datetime import datetime

import numpy as np

from ..config import NY
from . import portfolio, study
from .press import topic

INSIDER = ("insider_buy", "insider_buy_big", "insider_cluster", "insider_sale", "insider_sale_planned")
HOLDER = ("13d", "13d_change", "13g", "holder_buy", "proxy_fight", "tender_offer")
ANALYST = ("upgrade", "downgrade", "target_raise", "target_cut")


def family(name: str) -> str:
    """Who is speaking. A company's filing and its own press release are one voice, however many places carry them."""
    head, _, kind = name.partition(": ")
    if head == "exchange":
        return "exchange"
    if head == "sec":
        return "insiders" if kind in INSIDER else "big holders" if kind in HOLDER else "company"
    if kind in ANALYST:
        return "analysts"
    if head == "wire" or kind in ("PR Newswire", "GlobeNewswire", "Business Wire", "Accesswire", "Newsfile"):
        return "company"
    return "press"


def load(root) -> list:
    out = []
    for e in study.load_events(root):
        if ": " not in e[2]:  # a filing
            e = [e[0], e[1], f"sec: {e[2]}", f"{e[1]}|{datetime.fromtimestamp(e[0], NY).date()}|{topic(e[2])}"]
        out.append(e)
    return out


def table(root, early=False):
    x = study.tabulate(root, load(root), early=early)
    import pickle
    with open(root / "daily.pkl", "rb") as f:
        bars = pickle.load(f)["bars"]
    clock, col = x["clock"], {}

    def closes(s, k):
        if s not in col:
            b, row = bars[x["symbols"][s]], np.full(len(clock.day), np.nan)
            at = np.searchsorted(clock.day, b["day"])
            ok = (at < len(clock.day)) & (clock.day[np.minimum(at, len(clock.day) - 1)] == b["day"])
            row[at[ok]] = b["c"][ok]
            col[s] = row
        return col[s][k]
    return x, x.pop("spy5"), closes


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(w) for k, w in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(w) for w in v]
    if isinstance(v, (np.floating, float)):
        return round(float(v), 6) if np.isfinite(v) else None
    return v.item() if isinstance(v, np.generic) else v


def work(root):
    x, spy5, closes = table(root)
    out = clean(portfolio.evaluate(x, spy5, closes, lambda c: family(x["names"][c]), lambda i: int(x["origin"][i])))
    (root / "result.json").write_text(json.dumps(out))
    for r in out["signals"]:
        print("RESULT " + json.dumps({k: ({a: b for a, b in v.items() if a != "curve"} if isinstance(v, dict) else v) for k, v in r.items()}), flush=True)
    print("CHOSEN " + json.dumps({k: v for k, v in out.items() if k != "signals"}), flush=True)


async def main(root):
    await asyncio.to_thread(work, root)
