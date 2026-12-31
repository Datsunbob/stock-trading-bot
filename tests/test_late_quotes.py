import asyncio
from datetime import datetime

from tradebots import data
from tradebots.config import NY


class Client:
    def __init__(self):
        self.asked = []

    async def get(self, url, params, headers):
        self.asked.append(dict(params))
        page = "page_token" in params
        bars = [{"t": "2027-01-04T14:40:00Z", "o": 91.5, "h": 91.7, "l": 91.5, "c": 91.6}] if page else [{"t": "2027-01-04T14:31:00Z", "o": 91.4, "h": 91.45, "l": 91.4, "c": 91.41}]
        return type("R", (), {"raise_for_status": lambda s: None, "json": lambda s: {"bars": {"BIL": bars}, "next_page_token": None if page else "x"}})()


def test_late_quotes():
    c = Client()
    assert asyncio.run(data.late_quotes(c, ["BIL"], datetime(2027, 1, 4, 9, 40, tzinfo=NY))) == {} and not c.asked
    q = asyncio.run(data.late_quotes(c, ["BIL"], datetime(2027, 1, 4, 10, 0, tzinfo=NY)))["BIL"]
    assert (q["price"], q["open"], q["high"], q["low"]) == (91.6, 91.4, 91.7, 91.4)
    assert c.asked[0]["end"].startswith("2027-01-04T09:44") and c.asked[0]["feed"] == "sip"
