import asyncio
import json
from datetime import datetime, timedelta

import pytest

from tradebots import data, news_desk
from tradebots.config import NY
from tradebots.trader import Store

RULE = {"sign": 1, "mode": "fixed", "hold": 1, "weight": 0.5}
DAY = datetime(2026, 12, 30, 10, 5, tzinfo=NY)  # an order time


@pytest.fixture
def desk(tmp_path, monkeypatch):
    path = tmp_path / "rules.json"
    path.write_text(json.dumps({"signals": [RULE | {"signal": "sec: insider_buy"}, RULE | {"signal": "press: upgrade"}], "everyday": []}))
    monkeypatch.setattr(news_desk, "RULES", path)
    monkeypatch.setattr(news_desk.random, "random", lambda: 0.9)
    d = news_desk.NewsDesk(Store(tmp_path / "x.db"))
    d.stats = {s: {"beta": 1.0, "vol": 0.02} for s in ("ABC", "XYZ")}
    d.px = {"SPY": 600.0, "ABC": 100.0, "XYZ": 50.0}
    d.adjusted = {}

    async def candles(client, names, now):
        """Yesterday's closing candle a little lower, then one candle every five minutes until now."""
        out = {}
        for s in {*names, "SPY"}:
            old = datetime(2026, 12, 29, 15, 55, tzinfo=NY)
            rows = [(old.timestamp(), d.px[s] * (1 if s == "SPY" else 0.99), d.px[s])]
            t = now.replace(hour=9, minute=30, second=0)
            while t.timestamp() + 300 <= now.timestamp() - 960:
                n = (t.hour * 60 + t.minute - 570) // 5
                if {n, n + 1} & set(news_desk.GRID.tolist()):  # stocks edge up during the day
                    rows.append((t.timestamp(), d.px[s] * (1 if s == "SPY" else 1 - (90 - n) * 1e-5), d.px[s]))
                t += timedelta(minutes=5)
            out[s] = rows
        return out

    async def closes(client, names, day, adjustment="raw"):
        return {s: d.px[s] / (d.adjusted.get(s, 1) if adjustment == "all" else 1) for s in names}
    monkeypatch.setattr(d, "_candles", candles)
    real = d.add

    def add(t, *args, seen=None):  # read when it came out, unless the test says otherwise
        real(t, *args)
        with d.store.write() as db:
            db.execute("update news_events set seen=? where id=(select max(id) from news_events)", (seen or t,))
    monkeypatch.setattr(d, "add", add)
    monkeypatch.setattr(d, "_closes", closes)
    return d


def step(d, now):
    d.stats_day = now.date()
    asyncio.run(d.step(None, now))


def test_one_signal_trades_its_own_bot_and_two_voices_trade_the_matrix(desk):
    t = DAY.timestamp()
    for s in ("ABC", "XYZ", "NOPE"):
        desk.add(t - 60, s, "sec: insider_buy", s)
    step(desk, DAY + timedelta(minutes=20))
    assert not desk.s["sec: insider_buy"]["held"]  # its price can't be read yet
    step(desk, DAY + timedelta(minutes=22))
    assert set(desk.s["sec: insider_buy"]["held"]) == {"ABC", "XYZ"} and not desk.s["matrix"]["held"]
    desk.add(t + 60, "ABC", "press: upgrade", "other story")
    step(desk, DAY + timedelta(minutes=35))
    assert not desk.s["matrix"]["held"]
    desk.px["ABC"] = 100.5
    step(desk, DAY + timedelta(minutes=52))
    assert set(desk.s["matrix"]["held"]) == {"ABC"}


def test_money_adds_up_and_the_sale_waits_for_the_right_close(desk):
    k = "sec: insider_buy"
    desk.add(DAY.timestamp() - 60, "ABC", k, "a")
    step(desk, DAY + timedelta(minutes=22))
    assert abs(desk.equity(k) - 1000) < 0.25 and abs(desk.equity("matrix") - 1000) < 1e-6
    desk.px["ABC"] = 110.0
    step(desk, DAY.replace(hour=16, minute=18))
    assert desk.s[k]["held"]  # bought today, sold at tomorrow's close
    again = news_desk.NewsDesk(desk.store)  # a restart overnight changes nothing
    assert again.s == desk.s
    step(desk, DAY.replace(day=31, hour=16, minute=18))
    assert not desk.s[k]["held"] and 1019 < desk.equity(k) < 1020
    assert desk.store.rows("select * from news_trades")[0]["over_spy"] > 0.09


def test_a_dividend_leaves_the_bots_worth_unchanged(desk):
    k = "sec: insider_buy"
    desk.add(DAY.timestamp() - 60, "ABC", k, "a")
    step(desk, DAY + timedelta(minutes=22))
    step(desk, DAY.replace(hour=16, minute=18))
    worth = desk.equity(k)
    desk.adjusted = {"SPY": 1.01, "ABC": 2.0}  # SPY pays 1%, ABC splits two for one
    step(desk, DAY.replace(day=31, hour=9, minute=31))
    desk.px |= {"SPY": 600 / 1.01, "ABC": 50.0}
    desk.prices |= desk.px
    assert abs(desk.equity(k) - worth) < 1e-6


def test_news_late_in_the_day_waits_for_the_next_morning(desk):
    k = "sec: insider_buy"
    desk.add(DAY.replace(hour=15, minute=50).timestamp(), "ABC", k, "a")
    step(desk, DAY.replace(hour=15, minute=59))
    assert not desk.s[k]["held"]
    step(desk, DAY.replace(day=31, hour=9, minute=57))
    assert desk.s[k]["held"]["ABC"]["opened"].startswith("2026-12-31T09:35")


def test_the_sec_feed_and_form_4_are_read():
    feed = '<entry><title>8-K - ACME CORP (0000001234) (Filer)</title><link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/1234/000123426000001/0001234-26-000001-index.htm"/><summary type="html">&lt;br&gt;Item 2.02: Results&lt;br&gt;Item 9.01: Exhibits</summary><updated>2026-12-30T16:05:11-05:00</updated><category scheme="x" label="form type" term="8-K"/><id>urn:tag:sec.gov,2008:accession-number=0001234-26-000001</id></entry>'
    (acc, form, cik, items, at, link), = news_desk.read_current(feed)
    assert (acc, form, cik, items) == ("0001234-26-000001", "8-K", 1234, "2.02,9.01") and datetime.fromtimestamp(at, NY).hour == 16 and link.endswith("-index.htm")
    x = "<isOfficer>1</isOfficer><nonDerivativeTransaction><transactionCode>P</transactionCode><transactionShares><value>1000</value></transactionShares><transactionPricePerShare><value>50.5</value></transactionPricePerShare></nonDerivativeTransaction>"
    assert news_desk.read_form4(x) == [50500.0, 0.0, True, False]


def test_a_bot_that_failed_the_long_test_never_trades(desk):
    desk.stopped = {"sec: insider_buy"}
    desk.add(DAY.timestamp() - 60, "ABC", "sec: insider_buy", "a")
    asyncio.run(desk._order_time(None, DAY + timedelta(minutes=22), DAY, DAY.replace(hour=16, minute=0)))
    bot = desk.s["sec: insider_buy"]
    assert bot["spy"] is None and not bot["held"] and desk.equity("sec: insider_buy") == 1000
    assert desk.s["matrix"]["spy"] and desk.store.rows("select used from news_events")[0]["used"] == "read, this bot is stopped"


def test_a_live_bot_goes_on_hold_only_after_a_67_percent_fall(desk):
    b = desk.s["press: upgrade"]
    b.update(spy=2.0, spy_start=600.0)
    for price, held in ((600.0, False), (900.0, False), (300.0, False), (298.0, False), (296.0, True)):
        desk.prices["SPY"] = price
        desk.watch(DAY)
        assert bool(b.get("hold")) == held, price
    assert b["top"] == 1800 and not desk.buy("press: upgrade", "ABC", 1, 1, 100.0, 600.0, DAY, "x")
    assert not desk.s["sec: insider_buy"].get("hold")


def test_news_read_after_the_order_went_in_waits_for_the_next_one(desk):
    k = "sec: insider_buy"
    desk.add(DAY.timestamp() - 60, "ABC", k, "a", seen=DAY.timestamp() + 600)
    step(desk, DAY + timedelta(minutes=22))
    assert not desk.s[k]["held"]
    step(desk, DAY + timedelta(minutes=52))
    assert set(desk.s[k]["held"]) == {"ABC"}


def test_prices_come_from_the_whole_market_and_never_too_fresh(tmp_path, monkeypatch):
    asked = []

    class Web:
        async def get(self, url, params, headers):
            asked.append(params)

            class R:
                status_code = 200
                raise_for_status = staticmethod(lambda: None)
                json = staticmethod(lambda: {"bars": {"SPY": [{"t": "2026-12-30T14:35:00Z", "c": 1.0, "vw": 2.0}, {"t": "2026-12-30T15:05:00Z", "c": 3.0, "vw": 4.0}]}, "next_page_token": None})
            return R
    at = DAY
    early, due = (asyncio.run(news_desk.NewsDesk._candles(None, Web(), set(), at + x)) for x in (timedelta(minutes=20), news_desk.WAIT))
    assert [c for _, c, _ in early["SPY"]] == [1.0] and [c for _, c, _ in due["SPY"]] == [1.0, 3.0]
    assert all(p["feed"] == "sip" for p in asked)


def test_an_added_signal_trades_but_has_no_vote(tmp_path, desk, monkeypatch):
    rules = json.loads(news_desk.RULES.read_text())
    rules["signals"].append(RULE | {"signal": "sec: shelf", "sign": -1, "weight": None, "added": "2027-01-04"})
    news_desk.RULES.write_text(json.dumps(rules))
    d = news_desk.NewsDesk(desk.store)
    assert set(d.vote) == {"sec: insider_buy", "press: upgrade"}
    d.stats, d.px, d._candles, d._closes, d.adjusted = desk.stats, desk.px, desk._candles, desk._closes, {}
    monkeypatch.setattr(news_desk.random, "random", lambda: 0.0)
    t = DAY.timestamp()
    d.add(t - 60, "ABC", "sec: shelf", "a")
    d.add(t - 50, "ABC", "press: upgrade", "b")
    with d.store.write() as db:
        db.execute("update news_events set seen=t")
    step(d, DAY + timedelta(minutes=22))
    assert d.s["sec: shelf"]["held"]["ABC"]["side"] == -1 and d.s["press: upgrade"]["held"]
    assert not d.s["matrix"]["held"] and len(d.state["random"]) == 1


def test_the_extended_hours_twin_buys_at_the_first_quote_that_fits(tmp_path, desk):
    rules = json.loads(news_desk.RULES.read_text())
    rules["signals"].append(RULE | {"signal": "insider_buy, extended hours", "of": "sec: insider_buy"})
    news_desk.RULES.write_text(json.dumps(rules))
    d = news_desk.NewsDesk(desk.store)
    d.stats, d.px, d._candles, d._closes, d.adjusted = desk.stats, desk.px, desk._candles, desk._closes, {}
    evening, asked = datetime(2026, 12, 29, 18, 2, 0, tzinfo=NY), []
    step(d, datetime(2026, 12, 29, 9, 58, tzinfo=NY))  # the bot starts a day earlier, and never trades before its own start
    iso = lambda t: datetime.fromtimestamp(t, NY).isoformat()

    class Web:
        async def get(self, url, params, headers):
            assert params["feed"] == "sip"
            out = {}
            if url.endswith("/quotes"):
                asked.append(params["end"])
                wide = 5.0 if len(asked) == 1 else 0.2  # the first quote is too wide
                at = datetime.fromisoformat(params["end"].replace("Z", "+00:00")).timestamp()
                out = {"quotes": [{"t": datetime.fromtimestamp(at - 3, news_desk.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "bp": 97.0, "ap": 97.0 + wide, "bs": 500, "as": 500}]}
            else:
                rows = [{"t": iso(evening.timestamp() // 300 * 300 + 300 * n), "c": 97.0, "vw": 97.0, "v": 1000} for n in range(-5, 30)]
                out = {"bars": {"ABC": rows, "SPY": [r | {"c": 598.0} for r in rows]}}
            return type("R", (), {"raise_for_status": lambda s: None, "json": lambda s: out})()
    d.add(evening.timestamp(), "ABC", "sec: insider_buy", "a")
    with d.store.write() as db:
        db.execute("update news_events set seen=t")
    now = datetime(2026, 12, 30, 9, 58, tzinfo=NY)
    d.stats_day = now.date()
    asyncio.run(d.step(Web(), now))
    p, usual = d.s["insider_buy, extended hours"]["held"]["ABC"], d.s["sec: insider_buy"]["held"]["ABC"]
    assert p["price"] == pytest.approx(97.2) and p["opened"].startswith("2026-12-29T18:10") and p["m"] == 598.0
    assert usual["price"] == 100.0 and p["until"] == usual["until"] and len(asked) == 2

    # a stock that does not trade next morning: no usual order, but the evening's order was filled all the same
    d.s["insider_buy, extended hours"]["held"].clear(), d.s["sec: insider_buy"]["held"].clear()
    real = d._candles

    async def halted(client, names, now):
        return {s: [r for r in rows if s == "SPY" or r[0] < at.timestamp()] for s, rows in (await real(client, names, now)).items()}
    at = datetime(2026, 12, 31, 9, 35, tzinfo=NY)
    d._candles, evening = halted, datetime(2026, 12, 30, 18, 2, tzinfo=NY)
    d.add(evening.timestamp(), "ABC", "sec: insider_buy", "b")
    with d.store.write() as db:
        db.execute("update news_events set seen=t where used is null")
    step_to = at.replace(minute=58)
    d.stats_day = step_to.date()
    asyncio.run(d.step(Web(), step_to))
    assert not d.s["sec: insider_buy"]["held"] and d.s["insider_buy, extended hours"]["held"]["ABC"]["opened"].startswith("2026-12-30T18")
    assert "insider_buy, extended hours" not in d.vote


def test_the_extended_hours_matrix_votes_when_the_news_is_out(desk):
    rules = json.loads(news_desk.RULES.read_text())
    rules["signals"] += [RULE | {"signal": "sec: 13d", "mode": "follow"}, RULE | {"signal": "matrix, extended hours", "of": "matrix", "weight": None}]
    news_desk.RULES.write_text(json.dumps(rules))
    d = news_desk.NewsDesk(desk.store)
    d.stats, d.px, d._candles, d._closes, d.adjusted = desk.stats, desk.px, desk._candles, desk._closes, {}
    step(d, datetime(2026, 12, 29, 9, 58, tzinfo=NY))
    asked = []

    async def first(client, sym, rule, readable, marks, known):
        asked.append((sym, rule["sign"], readable))
        return marks[0], rule["sign"], 97.0, 598.0
    d._first_fill = first
    t = datetime(2026, 12, 29, 18, 2, tzinfo=NY).timestamp()
    d.add(t, "ABC", "sec: insider_buy", "a")
    d.add(t + 60, "ABC", "press: upgrade", "b")
    d.add(t, "XYZ", "sec: 13d", "c")  # waits for a first reaction, so it has no voice that evening
    d.add(t + 60, "XYZ", "press: upgrade", "d")
    with d.store.write() as db:
        db.execute("update news_events set seen=t")
    step(d, datetime(2026, 12, 30, 9, 58, tzinfo=NY))
    twin = d.s["matrix, extended hours"]["held"]
    assert twin["ABC"]["price"] == 97.0 and twin["ABC"]["opened"].startswith("2026-12-29T18") and "XYZ" not in twin
    assert set(d.s["matrix"]["held"]) >= {"ABC"} and asked == [("ABC", 1, t + 60)]
