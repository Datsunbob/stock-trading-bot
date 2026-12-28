import asyncio
import gzip
import json
from datetime import datetime

import httpx

from tradebots import filings
from tradebots.config import NY
from tradebots.server import _plain


def block(times, items="2.02,9.01"):
    return {"form": ["8-K"] * len(times) + ["10-Q"], "items": [items] * len(times) + [""], "filingDate": [t[:10] for t in times] + ["2024-05-01"], "acceptanceDateTime": times + ["2024-05-01T20:00:00.000Z"]}


def test_only_results_filings_count():
    assert filings.result_times(block(["2024-01-25T21:05:12.000Z"]), "2019-09-01") == ["2024-01-25T21:05:12.000Z"]
    assert filings.result_times(block(["2024-01-25T21:05:12.000Z"], "1.01,9.01"), "2019-09-01") == []
    assert filings.result_times(block(["2018-01-25T21:05:12.000Z"]), "2019-09-01") == []


def test_fetch_finds_the_time_zone_and_reads_old_pages(tmp_path, monkeypatch):
    # 4:05 PM, 7 AM and 8 PM in New York, written as UTC
    new, old = ["2024-01-25T21:05:00.000Z", "2024-07-25T11:00:00.000Z", "2024-01-26T01:00:00.000Z"], ["2021-01-26T21:05:00.000Z"]

    def answer(request):
        u = str(request.url)
        if "company_tickers" in u:
            return httpx.Response(200, json={"0": {"cik_str": 7, "ticker": "AAA"}, "1": {"cik_str": 7, "ticker": "AAA-B"}, "2": {"cik_str": 9, "ticker": "ZZZ"}})
        if u.endswith("CIK0000000007.json"):
            return httpx.Response(200, json={"filings": {"recent": block(new * 7), "files": [{"name": "old.json", "filingTo": "2022-01-01"}, {"name": "older.json", "filingTo": "2015-01-01"}]}})
        return httpx.Response(200, json=block(old)) if u.endswith("/old.json") else httpx.Response(404)
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **k: real(transport=httpx.MockTransport(answer), **k))
    path = tmp_path / "f.json.gz"
    got = asyncio.run(filings.fetch({"AAA": "Acme", "AAA.B": "Acme"}, path))
    assert list(got) == ["AAA"] and [datetime.fromtimestamp(t, NY).strftime("%Y %H:%M") for t in got["AAA"]] == ["2021 16:06", "2024 16:06", "2024 20:01", "2024 07:01"]
    assert json.load(gzip.open(path, "rt")) == got
    rows = filings.rows(got, datetime(2024, 1, 1, tzinfo=NY), datetime(2024, 2, 1, tzinfo=NY))
    assert len(rows) == 2 and rows[0][1] == "AAA" and "earnings" in rows[0][2]


def test_missing_numbers_become_null():
    json.dumps(_plain({"a": float("nan"), "b": [1.0, float("inf")], "c": "x"}), allow_nan=False)
