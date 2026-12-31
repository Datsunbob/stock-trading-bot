"""The signals that every.py let through: the same seven-year figures and speed as the first bots have. Nothing is chosen here."""
import asyncio
import json

from . import pace, portfolio
from .full import report
from .run import clean, table
from .study import once_a_day, within


def work(new, only):
    rules = {r["signal"]: r for r in json.loads((new / "result.json").read_text())["signals"]}
    x, spy5, closes = table(new)
    first = once_a_day(x)
    for s in only:
        i = first[(x["fake"][first] == 0) & (x["sig"][first] == rules[s]["code"])]
        print("FULL " + json.dumps({s: clean(report(portfolio.signal_trades(x, within(x, i, "full", rules[s]["hold"]), rules[s]), x["clock"], spy5, closes))}), flush=True)


async def main(root):
    only = json.loads((root / "whole" / "every.json").read_text())["end"]["passed"]
    await asyncio.to_thread(work, root / "whole", only)
    await pace.main(root, only)
