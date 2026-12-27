"""Data-quality digest: one row for every price history and what its 200 backtests produced."""
import numpy as np
import pandas as pd

from . import config
from .research import periods


def audit(universe: pd.DataFrame, data: dict, results: pd.DataFrame) -> dict:
    calendar = data["SPY"]["date"]
    by = {t: g for t, g in results.groupby("ticker")}
    rows = []
    for u in universe.itertuples():
        b = data[u.ticker]
        first, _ = periods(b["date"], config.YEARS)
        o, h, l, c, v, d = (b[k][first - 1:] for k in ("o", "h", "l", "c", "v", "date"))
        gap, day = o[1:] / c[:-1] - 1, c[1:] / c[:-1] - 1
        expected = ((calendar >= d[0]) & (calendar <= d[-1])).sum()
        # a spike that undoes itself the next day is the usual mark of a bad print
        undone = np.where((np.abs(day[:-1]) > 0.2) & (np.abs((1 + day[:-1]) * (1 + day[1:]) - 1) < 0.25 * np.abs(day[:-1])))[0]
        wick = np.maximum(h / np.maximum(o, c), np.minimum(o, c) / l) - 1
        order = np.argsort(-np.abs(day))[:4]
        g = by[u.ticker]
        r = g.full_ret.to_numpy()
        top = g.loc[g.full_ret.idxmax()]
        same = np.diff(c) == 0
        rows.append({"ticker": u.ticker, "group": u.group, "from": int(d[1]), "days": len(d) - 1, "missing": int(expected - len(d)), "no_volume": int((v == 0).sum()),
                     "flat_bars": int((h == l).sum()), "longest_unchanged": int(max((len(s) for s in "".join("1" if x else "0" for x in same).split("0")), default=0)),
                     "start": round(float(c[0]), 3), "end": round(float(c[-1]), 2), "low": round(float(l.min()), 3), "high": round(float(h.max()), 2),
                     "big_days": [f"{int(d[i + 1])}:{day[i] * 100:+.0f}%" for i in order], "big_gap": f"{int(d[np.argmax(np.abs(gap)) + 1])}:{gap[np.argmax(np.abs(gap))] * 100:+.0f}%",
                     "undone_spikes": [int(d[i + 1]) for i in undone], "max_wick": f"{int(d[np.argmax(wick)])}:{wick.max() * 100:.0f}%",
                     "best_x": round(float(r.max() + 1), 1), "best": f"{top.book[:3]} {top.strategy}", "median_x": round(float(np.median(r) + 1), 2), "profitable": int((r > 0).sum()),
                     "max_sharpe": round(float(g.full_sharpe.max()), 2), "passed": int(g.passed.sum()), "liquidations": int(g.full_liq.sum())})
    num = results.select_dtypes("number").drop(columns=["outlook"], errors="ignore")
    checks = {"rows": len(results), "pairs_repeated": int(results.duplicated(["ticker", "book", "strategy"]).sum()),
              "bad_numbers": int((~np.isfinite(num.drop(columns=[c for c in num if c.startswith("hold_") or c.startswith("five_")]))).to_numpy().sum()),
              "return_below_minus_100": int((results.full_ret < -1 - 1e-9).sum()), "drawdown_outside_0_1": int((~results.full_mdd.between(0, 1 + 1e-9)).sum()),
              "windows_do_not_compound": int((np.abs((1 + results.prior_ret) * (1 + results.recent_ret) - (1 + results.full_ret)) > 1e-6 * (1 + results.full_ret)).sum())}
    s = results.groupby(["book", "strategy"]).agg(mean_ret=("full_ret", "mean"), median_ret=("full_ret", "median"), up=("full_ret", lambda x: (x > 0).mean()), sharpe=("full_sharpe", "median"),
                                                  trades=("full_trades", "median"), zero_trades=("full_trades", lambda x: int((x == 0).sum())), passed=("passed", "sum")).round(3).reset_index()
    cols = ["ticker", "book", "strategy", "full_ret", "prior_ret", "recent_ret", "full_sharpe", "full_mdd", "full_trades", "risk"]
    pick = pd.concat([results[results.winner], *(results[results.book == b].nlargest(150, "full_ret") for b in ("long", "leveraged"))]).drop_duplicates(["ticker", "book", "strategy"])
    return {"checks": checks, "histories": rows, "strategies": s.to_dict("records"), "top_and_winners": pick[cols].round(3).to_dict("records")}
