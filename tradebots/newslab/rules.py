"""Turns the study's log into news_rules.json, the file the live bots read:
python -m tradebots.newslab.rules LOG EVERYDAY_LOG EVERY_LOG MORE_LOG EARLY_LOG"""
import json
import sys
from pathlib import Path

from .portfolio import MATRIX_HOLD

TWINS = ("sec: insider_buy_big", "press: target_raise", "source: The Verge", "press: earnings_beat", "source: CNBC", "matrix", "press: upgrade", "sec: holder_buy", "press: offering", "press: target_cut", "sec: shelf", "sec: merger_filing")
OUT = Path(__file__).parent.parent / "news_rules.json"
SEC = {"8k_results": "Quarterly results filing", "8k_deal_closed": "Deal closed filing", "8k_agreement": "Major agreement filing", "8k_agreement_ended": "Agreement ended filing", "8k_leadership": "Leadership change filing",
       "8k_new_debt": "New debt filing", "8k_share_sale": "Private share sale filing", "8k_restructuring": "Restructuring filing", "8k_investor_update": "Investor update filing", "8k_other_event": "Other event filing",
       "13d": "Activist stake filing", "13d_change": "Activist stake change", "13g": "Large passive stake filing", "holder_buy": "Large holder buying", "proxy_fight": "Proxy fight filing", "merger_filing": "Merger filing", "merger_vote": "Merger vote filing",
       "insider_buy": "Insider buying", "insider_buy_big": "Large insider buying", "insider_cluster": "Several insiders buying", "insider_sale": "Insider selling", "offering": "Share offering filing", "shelf": "Plan to sell shares (shelf filing)",
       "restated_annual": "Amended annual report", "annual_report": "Annual report", "quarterly_report": "Quarterly report"}
KEEP = ("signal", "sign", "mode", "hold", "weight", "family", "rank", "qualifies", "proven", "right", "fresh")


def name(signal: str) -> str:
    head, _, kind = signal.partition(": ")
    if head == "sec":
        return SEC.get(kind, kind.replace("_", " ").capitalize())
    if head == "source":
        return f"{kind} stories"
    text = {"volatility_pause": "Trading pause after a sharp move", "news_halt": "Trading halt for news", "fda": "Drug trial and FDA news", "pick": "Stock picks", "target_raise": "Price target raised", "target_cut": "Price target cut",
            "earnings_beat": "Earnings beat", "earnings_miss": "Earnings miss", "guidance_raise": "Guidance raised", "guidance_cut": "Guidance cut", "dividend_raise": "Dividend raised", "price_jump": "Stock jumped", "price_drop": "Stock dropped"}.get(kind, kind.replace("_", " ").capitalize())
    return text if head == "exchange" else f"{text} ({'press release' if head == 'wire' else 'press'})"


def build(log: str, words: str, every: str = "", more: str = "", early: str = "") -> dict:
    def lines(text, tag):
        return [json.loads(x[len(tag) + 1:]) for x in text.splitlines() if x.startswith((tag + " {", tag + " ["))]
    rows, top = {r["signal"]: r for r in lines(log, "RESULT")}, lines(log, "CHOSEN")[-1]
    speed = {k: v for x in lines(log, "PACE") + lines(more, "PACE") for k, v in x.items()}
    small = lambda r: {k: r.get(k) for k in ("n", "trades", "net", "random", "right", "money", "spy", "edge", "edge_low", "p")}
    full = {k: v for x in lines(log, "FULL") + lines(more, "FULL") for k, v in x.items()}
    # BOBBY's rule: no start unless the trades alone, idle money at 0%, made money after costs over the seven years
    seven = lambda k: {"full": full[k]} | ({} if full[k]["alone"] > 1000 else {"stopped": "lost money in the 7-year test"})
    out = [seven(s) | {k: rows[s].get(k) for k in KEEP} | {"name": name(s), "speed": speed.get(s, {}), "select": small(rows[s]["select"]), "exam": small(rows[s]["exam"])} for s in top["chosen"]]
    # signals added after the seven-year test of all of them: each has its own bot but no vote, so the agreement bot stays as tested
    end = next(iter(lines(every, "EVERY RESULT")), {})
    seven_years = {k: v for x in every.splitlines() if x.startswith("EVERY {") for k, v in json.loads(x[6:]).items()}
    for n, s in enumerate(sorted(end.get("passed", []), key=lambda s: -full[s]["alone"])):
        out.append(seven(s) | {k: rows[s].get(k) for k in KEEP} | {"name": name(s), "speed": speed.get(s, {}), "select": small(rows[s]["select"]), "exam": small(rows[s]["exam"]), "added": "2027-01-04", "weight": None, "rank": 100 + n, "beats_random": seven_years[s]["beats_random"]})
    # twins that also open trades before the open and after the close: those that made money in the corrected seven-year test,
    # meet the 50% rule and have ChatGPT's approval (2027-01-01; CNBC after it saw that its worst fall was 49.5%)
    found = {k: v for x in lines(early, "EXTENDED") for k, v in x.items()}
    for s in TWINS if found else ():
        twin, usual, dear = (found[f"{s}, {t}"] for t in ("early bot, real spread", "usual bot", "early bot, same trades at double spread"))
        one = next((r for r in out if r["signal"] == s), {"sign": 1, "mode": "fixed", "hold": MATRIX_HOLD, "family": "matrix", "name": "Agreement bot", "rank": 0, "speed": {}})
        out.append({k: one.get(k) for k in KEEP} | {"signal": s + ", extended hours", "of": s, "name": one["name"] + ", early and after hours", "speed": one["speed"], "weight": None, "rank": one["rank"] + 0.5, "added": "2027-01-04",
                    "full": {k: twin[k] for k in ("alone", "money", "spy", "trades", "average")} | {"alone_drop": twin["worst_alone"], "money_drop": twin["worst"], "usual_alone": usual["alone"], "double_cost_alone": dear["alone"], "from": "2019-10-01", "to": "2026-12-30"}})
    race = next((json.loads(x.split(": ", 1)[1]) for x in words.splitlines() if x.startswith("Source race")), {})
    return {"tested": len([r for r in rows.values() if "select" in r]), "luck": {k: v for k, v in end.items() if k != "passed"} | {"passed": len(end.get("passed", []))}, "signals": out, "matrix": seven("matrix") | {k: small(v) for k, v in top["matrix"].items()}, "race": race, "everyday": lines(words, "EVERYDAY")[-1]}


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(*(Path(p).read_text() for p in sys.argv[1:])), indent=1))
