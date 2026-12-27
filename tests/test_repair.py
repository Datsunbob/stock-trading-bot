import numpy as np
import pytest

from tradebots.repair import FAILED_OPEN, from_real_start, repair

from test_engine import fair_market


def history(n=300, seed=1):
    o, h, l, c, v = fair_market(days=n, steps=60, seed=seed)
    return {"date": 20230000.0 + np.arange(n), "o": o, "h": h, "l": l, "c": c, "v": v}


def test_clean_history_is_left_alone():
    b = history()
    out, log = repair({"X": b}, {})
    assert not log and all((out["X"][k] == b[k]).all() for k in b)


def test_rogue_low_is_removed_but_market_wide_moves_stay():
    many = {f"T{i}": history(seed=i) for i in range(30)}
    many["T3"]["l"][200] = many["T3"]["c"][200] / 3
    for b in many.values():
        b["l"][250] = b["c"][250] * 0.8
    out, log = repair(many, {})
    assert [x[:2] for x in log] == [["T3", int(many["T3"]["date"][200])]]
    assert out["T3"]["l"][200] > 0.9 * out["T3"]["c"][200] and out["T5"]["l"][250] == many["T5"]["l"][250]


def test_open_uses_first_five_minutes_inside_the_days_range():
    b = history()
    d = int(b["date"][50])
    out, _ = repair({"X": b}, {"X": {d: 1.001, d + 1: 5.0}})
    assert out["X"]["o"][50] == pytest.approx(min(b["o"][50] * 1.001, b["h"][50])) and out["X"]["o"][51] == b["h"][51]


def test_failed_nyse_open_keeps_only_the_close():
    b = history()
    i = int(np.flatnonzero(b["date"] == FAILED_OPEN)[0]) if (b["date"] == FAILED_OPEN).any() else 100
    b["date"][i] = FAILED_OPEN
    b["o"][i] = b["l"][i] = b["c"][i] * 0.85
    out, log = repair({"X": b}, {})
    assert out["X"]["o"][i] == out["X"]["l"][i] == out["X"]["h"][i] == b["c"][i] and len(log) == 1


def test_shell_company_years_are_dropped():
    b = {"date": np.array([20240509.0, 20240510.0]), "c": np.array([18.0, 9.0])}
    assert from_real_start("OKLO", b)["c"].tolist() == [9.0] and len(from_real_start("KO", b)["c"]) == 2
