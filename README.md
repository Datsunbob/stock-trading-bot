# Stock paper trading bots

Paper money only. Nothing here can place a real order.

- **500 instruments** chosen from about 850 stocks and ETFs by dollars traded and daily range (`universe.py`)
- **100 strategies, two books**: long only at 1x, and long/short with up to 3x long, 2x short in day trades and 2x overnight (`strategies.py`)
- **5-year backtest** of all 100,000 pairs on daily candles, ranked by PnL with a 1-10 risk factor (`engine.py`, `research.py`)
- **A paper bot with $1,000 for every pair that made money both before this year and this year**; the ones that also pass every stricter check are the core bots (`trader.py`)
- **Fast candles**: 50 strategies on 30 streamed names, 5 seconds to 4 hours; up to 1 hour they close by the end of the day (`fast.py`)
- **Dashboard** with candle reading from 5 seconds to 1 week (`server.py`, `web/`)

## What counts as a core bot
Good in the years before this one, good again this year, and a prospects score of 60 or more. Prospects combine how widely
the strategy works, its long-run risk-adjusted return, how many years were up, the trend, and `outlook/ticker_research.csv` if present.

## What the results do not show
- 100,000 tries produce many winners by luck. The dashboard's Reality check shows how many pass on shuffled prices.
- The instruments are today's popular names, so past results look better than they would have at the time.
- Second-level candles come from one exchange (IEX) and cover only a few weeks.
- Fast bots are tested on all-exchange prices from 1 minute up but trade live on IEX prints. Live, the 2 to 4 hour ones do not receive or pay dividends.
- Daily candles hide the order of moves inside a day. The backtest assumes the worse order.

## Run
`pip install -r requirements.txt pytest && pytest`, then `uvicorn tradebots.server:app`.
Settings: `ALPACA_KEY_ID`, `ALPACA_SECRET_KEY`, `DASH_USER`, `DASH_PASSWORD`, `DATA_DIR`, `BOT_CASH`, `BOTS_PER_BOOK`, `UNIVERSE_SIZE`.
