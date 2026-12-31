"""Prints the companies Alpaca's list has dropped, with their first and last trading day."""
import json
import pickle
from datetime import date


async def main(root):
    with open(root / "whole" / "daily.pkl", "rb") as f:
        d = pickle.load(f)
    day = lambda n: date.fromordinal(int(n)).isoformat()
    rows = [[s, d["names"].get(s, ""), day(d["bars"][s]["day"][0]), day(d["bars"][s]["day"][-1]), len(d["bars"][s]["day"])] for s in d["added"]]
    for i in range(0, len(rows), 40):
        print("MISSING " + json.dumps(rows[i:i + 40]), flush=True)
