"""Runs the live bot's early-order lookup on real past quotes, to check it before its first session. Reads prices only."""
from datetime import datetime

from .. import data
from ..config import NY
from ..news_desk import NewsDesk
from .early import moments


async def main(root):
    t, at = datetime(2026, 12, 30, 18, 4, tzinfo=NY).timestamp(), datetime(2026, 12, 31, 9, 35, tzinfo=NY).timestamp()
    marks = moments(t, at, {datetime(2026, 12, 30).toordinal(), datetime(2026, 12, 31).toordinal()})
    desk = NewsDesk.__new__(NewsDesk)
    async with data.new_client() as client:
        for s in ("KYMR", "NKE", "NVDA"):
            for mode in ("fixed", "follow"):
                r = await desk._first_fill(client, s, {"sign": 1, "mode": mode}, t, marks)
                print("TRY", s, mode, len(marks), r and (datetime.fromtimestamp(r[0], NY).isoformat(), *map(float, r[1:])), flush=True)
