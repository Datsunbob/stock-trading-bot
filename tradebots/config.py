"""Settings, all overridable by environment variables."""
import os
from pathlib import Path
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
UNIVERSE_SIZE = int(os.environ.get("UNIVERSE_SIZE", 500))
YEARS = int(os.environ.get("BACKTEST_YEARS", 7))
BOT_CASH = float(os.environ.get("BOT_CASH", 1000))       # paper dollars per bot
BOTS_PER_BOOK = int(os.environ.get("BOTS_PER_BOOK", 25))  # one long-only book, one leveraged book
ALPACA_KEY = os.environ.get("ALPACA_KEY_ID", "")
ALPACA_SECRET = os.environ.get("ALPACA_SECRET_KEY", "")
DASH_USER = os.environ.get("DASH_USER", "")
DASH_PASSWORD = os.environ.get("DASH_PASSWORD", "")
FEED_KEY = os.environ.get("FEED_KEY", "").strip()  # opens /feed.json only
LUCK_RUNS = int(os.environ.get("LUCK_RUNS", 20))
