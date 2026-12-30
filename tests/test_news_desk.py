import asyncio
import json
from datetime import datetime, timedelta

import pytest

from tradebots import data, news_desk
from tradebots.config import NY
from tradebots.trader import Store

RULE = {"sign": 1, "mode": "fixed", "hold": 1, "weight": 0.5}
NOW = datetime(2026, 12, 30, 11, 0, tzinfo=NY)


@pytest.fixture
def desk(tmp_path, monkeypatch):
    path = tmp_path / "rules.json"
    path.write_text(json.dumps({"signals": [RULE | {"signal": "sec: insider_buy"}, RULE | {"signal": "press: upgrade"}], "everyday": []}))
    monkeypatch.setattr(news_desk, "RULES", path)
    d = news_desk.NewsDesk(Store(tmp_path / "x.db"))
    d.stats = {"ABC": {"beta": 1.0, "vol": 0.02, "prev": 100.0}, "XYZ": {"beta": 1.0, "vol": 0.02, "prev": 50.0}}
    d.stats_day = NOW.date()
    d.store.set("news_day", NOW.date().isoformat())
    quotes = {"SPY": 600.0, "ABC": 100.0, "XYZ": 50.0}

    async def fetch(client, names):
        return {s: {"price": quotes[s], "prev": quotes[s], "time": d.now.timestamp() - 5} for s in names}

    async def moves(client, sym, t, now):
        return 0.01, False
    monkeypatch.setattr(data, "fetch_quotes", fetch)
    monkeypatch.setattr(d, "_moves", moves)
    d.quotes, d.now = quotes, NOW
    return d


def step(d, now):
    d.now = now
    asyncio.run(d.step(None, now))


def test_one_signal_trades_its_own_bot_and_two_voices_trade_the_matrix(desk):
    t = NOW.timestamp()
    desk.add(t - 60, "ABC", "sec: insider_buy", "a")
    desk.add(t - 60, "XYZ", "sec: insider_buy", "b")
    desk.add(t - 60, "NOPE", "sec: insider_buy", "c")
    step(desk, NOW)
    assert set(desk.s["sec: insider_buy"]["held"]) == {"ABC", "XYZ"} and not desk.s["matrix"]["held"]
    desk.add(t, "ABC", "press: upgrade", "d")
    step(desk, NOW + timedelta(minutes=1))
    assert set(desk.s["matrix"]["held"]) == {"ABC"} and set(desk.s["press: upgrade"]["held"]) == {"ABC"}
    assert desk.page()["events"][0]["used"] == "traded"


def test_money_adds_up_and_the_sale_waits_for_the_right_close(desk):
    desk.add(NOW.timestamp() - 60, "ABC", "sec: insider_buy", "a")
    step(desk, NOW)
    k = "sec: insider_buy"
    assert abs(desk.equity(k) - 1000) < 0.25 and abs(desk.equity("matrix") - 1000) < 1e-6
    desk.quotes["ABC"] = 110.0
    step(desk, NOW.replace(hour=15, minute=59, second=30))
    assert desk.s[k]["held"]  # bought today, sold at tomorrow's close
    later = NOW.replace(day=31, hour=15, minute=59, second=30)
    desk.stats_day = later.date()
    desk.store.set("news_day", later.date().isoformat())
    step(desk, later)
    assert not desk.s[k]["held"] and 1019 < desk.equity(k) < 1020
    assert desk.store.rows("select * from news_trades")[0]["over_spy"] > 0.09


def test_nothing_trades_in_the_first_five_or_last_ten_minutes(desk):
    desk.add(NOW.timestamp() - 86400 / 2, "ABC", "sec: insider_buy", "a")
    step(desk, NOW.replace(hour=9, minute=33))
    assert not desk.s["sec: insider_buy"]["held"]
    step(desk, NOW.replace(hour=15, minute=52))
    assert not desk.s["sec: insider_buy"]["held"]
    step(desk, NOW.replace(hour=9, minute=36))
    assert desk.s["sec: insider_buy"]["held"]


def test_the_sec_feed_and_form_4_are_read():
    feed = '<entry><title>8-K - ACME CORP (0000001234) (Filer)</title><link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/1234/000123426000001/0001234-26-000001-index.htm"/><summary type="html">&lt;br&gt;Item 2.02: Results&lt;br&gt;Item 9.01: Exhibits</summary><updated>2026-12-30T16:05:11-05:00</updated><category scheme="x" label="form type" term="8-K"/><id>urn:tag:sec.gov,2008:accession-number=0001234-26-000001</id></entry>'
    (acc, form, cik, items, at, link), = news_desk.read_current(feed)
    assert (acc, form, cik, items) == ("0001234-26-000001", "8-K", 1234, "2.02,9.01") and datetime.fromtimestamp(at, NY).hour == 16 and link.endswith("-index.htm")
    x = "<isOfficer>1</isOfficer><nonDerivativeTransaction><transactionCode>P</transactionCode><transactionShares><value>1000</value></transactionShares><transactionPricePerShare><value>50.5</value></transactionPricePerShare></nonDerivativeTransaction>"
    assert news_desk.read_form4(x) == [50500.0, 0.0, True, False]
