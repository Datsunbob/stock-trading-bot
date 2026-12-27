# Stock paper trading bots

Paper money only. Nothing here can place a real order.

- **500 instruments** chosen from about 850 stocks and ETFs by dollars traded and daily range (`universe.py`)
- **100 strategies, two books**: long only at 1x, and long/short with up to 3x long, 2x short in day trades and 2x overnight (`strategies.py`)
- **5-year backtest** of all 100,000 pairs on daily candles, ranked by PnL with a 1-10 risk factor (`engine.py`, `research.py`)
- **50 paper bots** with $1,000 each, trading the winners on live IEX prices (`trader.py`)
- **Dashboard** with candle reading from 1 minute to 1 week (`server.py`, `web/`)

## What counts as a winner
Good in the years before this one, good again this year, and a prospects score of 60 or more. Prospects combine how widely
the strategy works, its long-run risk-adjusted return, how many years were up, the trend, and `outlook/ticker_research.csv` if present.

## What the results do not show
- 100,000 tries produce many winners by luck. The dashboard's Reality check shows how many pass on shuffled prices.
- The instruments are today's popular names, so past results look better than they would have at the time.
- Daily candles hide the order of moves inside a day. The backtest assumes the worse order.

## Run
`pip install -r requirements.txt pytest && pytest`, then `uvicorn tradebots.server:app`.
Settings: `ALPACA_KEY_ID`, `ALPACA_SECRET_KEY`, `DASH_USER`, `DASH_PASSWORD`, `DATA_DIR`, `BOT_CASH`, `BOTS_PER_BOOK`, `UNIVERSE_SIZE`.
