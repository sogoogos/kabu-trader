# Kabu Trader

Swing trading system with real-time monitoring, signal scanning, and backtesting.
Ships with configs for Japan (TSE) and US markets — run both simultaneously
via docker-compose.

## Features

- **Backtest** - Test trading strategies against historical data with detailed performance metrics
- **Scan** - Scan stocks for current buy/sell signals
- **Monitor** - Real-time price monitoring with alerts during market hours
  (9:00-15:25 JST for Japan, 9:30-16:00 ET for US; see [Trading hours](#trading-hours))
- **LINE Alerts** - Get buy/sell signals sent to your phone via LINE (free)
- **Multi-market** - Run JP and US in separate containers with isolated paper
  trading ledgers (JPY vs USD capital pools, Nikkei vs S&P 500 benchmark)

## Setup

### Option A: Local (Python)

```bash
# Create a virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate    # macOS / Linux
# venv\Scripts\activate     # Windows

# Install dependencies
pip install yfinance pandas numpy rich scikit-learn openai
```

### Option B: Docker (recommended for cloud / 24/7 operation)

```bash
# Copy the example config and fill in your credentials
cp config/default.example.json config/default.json
# (config/us.json ships pre-filled — tune the watchlist/capital if you want)

# Build and start the live JP trader (paper services are behind the "paper"
# profile since 2026-10-23 and are not started by a plain `up`)
docker compose up -d

# Paper trading (JP + US), opt-in
docker compose --profile paper up -d kabu-trader-jp
docker compose --profile paper up -d kabu-trader-us

# Check logs
docker compose logs -f kabu-trader-jp
docker compose logs -f kabu-trader-us

# Check paper trading reports
docker compose exec kabu-trader-jp python -m kabu_trader.cli -c /app/config/default.json report
docker compose exec kabu-trader-us python -m kabu_trader.cli -c /app/config/us.json report

# Run a scan
docker compose exec kabu-trader-jp python -m kabu_trader.cli -c /app/config/default.json scan
docker compose exec kabu-trader-us python -m kabu_trader.cli -c /app/config/us.json scan

# Train ML models (one per market)
docker compose exec kabu-trader-jp python -m kabu_trader.cli -c /app/config/default.json train
docker compose exec kabu-trader-us python -m kabu_trader.cli -c /app/config/us.json train

# Stop
docker compose down
```

Each market has its own paper trading state directory (`paper_trading/` for JP,
`paper_trading_us/` for US) and its own trained ML model
(`models/default.pkl` for JP, `models/us.pkl` for US). Config, state, and
models are mounted as volumes and persist across container restarts.

The image installs its dependencies from `requirements.lock` (exact versions
with file hashes; the base image is pinned by digest), so a rebuild cannot
pick up a newer release by accident. `requirements.txt` lists the direct
dependencies and is what a local virtualenv installs. To upgrade, follow the
docstring of `scripts/make_lock.py`. To see whether a running container still
matches the lock:

```bash
docker exec kabu-trader-jp-live pip freeze | python scripts/make_lock.py --check
```

### Cloud Server Setup (Oracle Cloud / EC2 / etc.)

```bash
# SSH into your server
ssh -i your-key.key opc@your-server-ip

# Clone the repo
git clone https://github.com/YOUR_USERNAME/kabu-trader.git
cd kabu-trader

# Run the setup script (installs Docker, adds swap, sets timezone)
bash scripts/setup-server.sh

# Log out and back in (for Docker group)
exit
ssh -i your-key.key opc@your-server-ip
cd kabu-trader

# Edit config with your credentials
nano config/default.json

# Train ML model
docker compose run --rm kabu-trader train

# Start paper trading (runs 24/7)
docker compose up -d

# Check it's running
docker compose logs -f
```

## Usage

All commands default to `config/default.json` (the JP market). Pass
`-c config/us.json` for the US market, or set the `KABU_CONFIG` env var.

```bash
# Analyze news sentiment for all stocks (requires OpenAI API key)
python3 -m kabu_trader.cli sentiment
python3 -m kabu_trader.cli -c config/us.json sentiment  # US market

# Analyze specific stocks
python3 -m kabu_trader.cli sentiment -t 7203.T 9984.T
python3 -m kabu_trader.cli -c config/us.json sentiment -t AAPL MSFT

# Train the ML model (do this first for best results)
python3 -m kabu_trader.cli train

# Train with more history / specific stocks
python3 -m kabu_trader.cli train -d 1000
python3 -m kabu_trader.cli train -t 7203.T 6758.T 9984.T

# Backtest all watchlist stocks (1 year)
python3 -m kabu_trader.cli backtest

# Backtest specific stocks
python3 -m kabu_trader.cli backtest -t 7203.T 6758.T

# Backtest with longer history and trade details
python3 -m kabu_trader.cli backtest -d 730 -v

# Scan watchlist for current signals
python3 -m kabu_trader.cli scan

# Scan specific stocks
python3 -m kabu_trader.cli scan -t 7203.T 9984.T

# Start real-time monitor (loops during market hours)
python3 -m kabu_trader.cli monitor

# Run a single monitoring cycle
python3 -m kabu_trader.cli monitor --once

# Start monitor with paper trading (simulated money, no real trades)
python3 -m kabu_trader.cli monitor --paper

# Run a single paper trading cycle
python3 -m kabu_trader.cli monitor --paper --once

# Check paper trading results (works even when monitor is stopped)
python3 -m kabu_trader.cli report

# Reset paper trading state and start fresh (keeps a copy of the old ledger;
# refused when broker.enabled is true unless broker.paper is true)
python3 -m kabu_trader.cli report --reset --yes

# Show live IBKR account state — cash, positions, working orders, today's fills
# (requires the broker block in config to be enabled; see "IBKR Live Trading Setup")
python3 -m kabu_trader.cli broker

# Reconcile local PaperTrader positions vs the live broker.
# Alerts on LINE and by email and exits 1 on drift (2 if it could not run).
# Good as a daily cron after the close.
python3 -m kabu_trader.cli reconcile

# Use a custom config file
python3 -m kabu_trader.cli -c config/my_config.json backtest
```

When running through Docker, prefix any of the above with `docker compose exec kabu-trader-jp`:

```bash
docker compose exec kabu-trader-jp python -m kabu_trader.cli broker
docker compose exec kabu-trader-jp python -m kabu_trader.cli reconcile
```

### Trading hours

`monitor.trading_hours_start` and `monitor.trading_hours_end` (in `monitor.timezone`) say when the monitor trades. Outside them the market counts as closed: the exit check does not run and no order is sent, a stop-loss included. Nothing is queued; exits are looked at again when trading hours start. Inside them, new BUYs wait during the lunch break (11:30 to 12:30 for Tokyo, `monitor.lunch_break`); exits do not.

The example config uses 09:00 to 15:25 for Tokyo. The TSE has closed at 15:30 since 2024-11-05: continuous trading ends at 15:25, orders are only collected until 15:30, and the closing auction sets the price then. With `15:25` orders stop where continuous trading stops. Set a later end to keep sending into the auction, but not `15:30` itself: the end is inclusive and is checked at the moment an order is sent, so an order decided in the last second can arrive after the close and wait for the next session (`15:29` leaves a margin). An earlier end (the example used to say `15:00`, the close before that date) leaves the rest of the session without exits.

## Paper Trading (Dry Run)

Test the system with virtual money before risking real capital.

```bash
# Start paper trading
python3 -m kabu_trader.cli monitor --paper
```

- Starts with **¥1,000,000** (JP) or **$10,000** (US) virtual capital (tune via
  `backtest.initial_capital` in config)
- Simulates trades at real market prices when signals trigger
- Tracks stop loss (-5%) and take profit (+15%) automatically
- Max 5 concurrent positions, 10% of capital per trade
- Lot size 100 for JP (TSE round lots), 1 for US
- State saved per-market: `paper_trading/state.json` (JP) and
  `paper_trading_us/state.json` (US) — each survives restarts independently.
  The file is replaced atomically, and `state.json.prev` holds the ledger as
  it was one save earlier. If `state.json` is missing or damaged at start,
  the previous copy is loaded with a warning; if neither is usable the
  monitor refuses to start rather than begin with an empty ledger: it sends
  a LINE + email alert (at most every 6 hours across restarts, marker file
  `ledger_unusable.json`) and exits with status 2. If the marker cannot be
  written, the monitor waits 30 minutes before exiting so that the restart
  loop does not repeat the alert every minute; restart it by hand once the
  cause is fixed. During that wait `docker ps` shows the container as `Up`,
  not `Restarting`: go by the alert or by `Ledger unusable` /
  `Failed to init broker` in the log, not by the container status
- With a live broker, a ledger loaded from its previous copy is **on hold**:
  the copy may lack the last order, so no order is sent (stops included) and
  nothing is saved. The monitor says so by LINE + email at start and once
  per ticker per day when an exit is held back, and in every daily summary.
  To end the hold, compare
  positions and working orders with the broker (`reconcile`, `broker`), put
  the checked ledger in place as `state.json` (`cp state.json.prev
  state.json` if the copy matches) and restart the monitor. What happened
  during the hold is not kept: a fill of an order the copy still tracks is
  announced, then booked and announced again after the restart, and the
  high-water marks and daily snapshots of that period are missing
- LINE notifications tagged with `🧪 PAPER TEST` and `[JP]` / `[US]` so you
  can tell the markets apart
- Check results any time with `python3 -m kabu_trader.cli report` (or
  `-c config/us.json report` for the US ledger)

Recommended: run for 1-2 weeks before committing real money.

## Strategy: Composite Swing Trading

The system combines 11 indicators into a weighted composite score. Each indicator returns a normalized signal (-1.0 to +1.0), which is multiplied by its **weight** to determine how much influence it has.

### Indicators & Weights

| # | Indicator | What it detects | Default Weight |
|---|---|---|---|
| 1 | SMA Crossover (5/25) | Golden/death cross, trend direction | 1.5 |
| 2 | RSI (14) | Oversold / overbought | 1.5 |
| 3 | MACD | Momentum crossover | 2.0 |
| 4 | Bollinger Bands | Price extremes | 1.0 |
| 5 | Volume Spike | Unusual trading activity | 1.0 |
| 6 | Ichimoku Cloud (一目均衡表) | Trend + support/resistance | 2.5 |
| 7 | Money Flow Index (MFI) | Institutional buying/selling pressure | 2.0 |
| 8 | ADX | Trend strength confirmation | 2.0 |
| 9 | Relative Strength vs Nikkei | Outperformance vs market | 2.5 |
| 10 | ML Model (Gradient Boosting) | Predicted probability of +1.5% in 5 days | 3.0 |
| 11 | LLM News Sentiment (GPT) | News headline analysis | 2.5 |
| 12 | Earnings Surprise | Close-to-close gap around most recent earnings (14-day decay) | 2.0 |
| 13 | Sector Spillover | Anticipates own earnings from peer reports in the same sector group | 1.5 |
| 14 | Accumulation | Multi-day volume vs price divergence (institutional accumulation/distribution) | 1.5 |
| 15 | Interest-rate tilt | JGB 10y up ≥15bp/20d → banks +, real estate − (see [docs/INTEREST_RATES.md](docs/INTEREST_RATES.md)) | 0 (off; 1.5 on paper) |

Default weights are based on ML feature importance analysis. Higher weight = more influence on the final score.

### Customizing Weights

Edit `indicator_weights` in `config/default.json` to tune. Set a weight to `0` to disable an indicator entirely:

```json
"indicator_weights": {
  "sma": 1.5,
  "rsi": 1.5,
  "macd": 2.0,
  "bollinger": 1.0,
  "volume": 1.0,
  "ichimoku": 2.5,
  "mfi": 2.0,
  "adx": 2.0,
  "relative_strength": 2.5,
  "ml": 3.0,
  "sentiment": 2.5,
  "earnings": 2.0,
  "sector_spillover": 1.5,
  "accumulation": 1.5,
  "rates": 1.5
}
```

To random-search weights against a backtest:

```bash
python scripts/optimize_weights.py -c config/default.json -n 100 -d 365 -t 7203.T 6758.T 9984.T ...
```

Holds `sentiment`, `relative_strength`, `ml` fixed; randomizes the technical-indicator weights; prints the top-N by risk-adjusted return and writes the best set to `{config}.best_weights.json`.

### Interest Rates

The bot fetches JGB 2y/10y yields (Ministry of Finance CSV) and the US 10y (`^TNX`)
once a day. They appear in the `report` Market panel and the monthly notification, and
feed the `rates` scorer: when the JGB 10y has risen at least `rates_tilt_rise_bp`
(default 15bp) over 20 sessions, megabanks get a tailwind and real-estate names a
headwind. There is deliberately **no** index-level rate gate — since 2000 the sign of
"rates up → Nikkei down" flipped between sub-periods, so a gate would just be noise.
Evidence and the rejected variants are in [docs/INTEREST_RATES.md](docs/INTEREST_RATES.md).

### ML Model (auto-retrains weekly)

- **35 engineered features**: multi-timeframe returns, momentum, volatility regime, volume patterns, candlestick structure, mean reversion z-scores
- **Walk-forward validation**: trains on past, tests on future — never sees future data
- **Auto-retrains** every Sunday night at 20:00 JST during `monitor`
- Or manually: `python3 -m kabu_trader.cli train`

### LLM News Sentiment

Uses OpenAI (GPT-4o-mini) to analyze news headlines:

- Refreshes hourly + checks for breaking news every 60 seconds
- Breaking news triggers instant LINE notification if sentiment score >= 4
- Cost: ~$0.50-1.00/day for ~400 stocks (scales roughly linearly with watchlist size)

Configure in `config/default.json`:
```json
"llm_sentiment": {
  "enabled": true,
  "api_key": "sk-...",
  "model": "gpt-4o-mini"
}
```

Or use environment variable: `export OPENAI_API_KEY="sk-..."`

### Signal Thresholds

- **BUY** when composite score >= 4
- **STRONG BUY** when composite score >= 7 (LINE notification sent)
- **SELL** when composite score <= -4
- **STRONG SELL** when composite score <= -7 (LINE notification sent)

### Blocked BUYs

A BUY or STRONG BUY is turned into HOLD, and nothing is bought, when a gate
blocks it: the market-regime filter (`regime_filter_enabled`: US overnight
drop, VIX level, index below its moving average), the ML veto
(`buy_veto_ml_proba_below`), or the overbought veto (`buy_veto_overbought`:
RSI above `rsi_overbought`, or price above the upper Bollinger Band). SELL
signals are never blocked.

A blocked BUY is a HOLD, so it is in no alert and not in the signal list of
`signals.json`. To tell a day on which nothing scored high enough from a day
on which the gates blocked what did, the monitor prints one line per full
cycle and writes the same counts to `signals.json` under `summary`:

```text
Signals: 398 of 403 analysed, STRONG_BUY 1, BUY 12, SELL 30, STRONG_SELL 2, HOLD 353 (blocked BUYs 9: regime 0, ML 4, RSI 5, Bollinger 2); regime risk-on
```

- `398 of 403 analysed`: a ticker whose data was not fetched, or that has
  fewer than 30 bars, is skipped. A number well below the watchlist is a data
  problem, not a quiet market.
- `BUY` and `STRONG_BUY` are the signals left after the gates; the blocked
  ones are counted under `HOLD`. One BUY can be blocked by several gates, so
  the gates can add up to more than `blocked BUYs`.
- The line ends in `risk-off`, `risk-on` or `filter off`. `risk-on` is also
  what a filter that could not fetch its inputs reports: it fails open.

### The order in which a cycle's signals are traded

The signals of a cycle are traded SELLs first, then the BUYs from the highest
score down. Slots are few, so the order decides which BUY gets one:

- A position sold on its SELL signal frees its slot and its cash for the best
  BUY of the same cycle. A `STRONG_BUY` therefore does not rotate a loser out
  just before a SELL signal frees a slot, as long as that SELL fills at once.
  A live SELL that is left working keeps its slot until it fills.
- BUYs with the same score (scores are whole numbers, so that is common) are
  taken in an order that depends on the day and the ticker. It is the same in
  every cycle of a day and after a restart, and it favours no name over time.

Until this was changed the signals were traded in watchlist order, so with one
free slot the name listed first was bought whatever its score. TSE codes are
grouped by industry, which gave the low codes most of the slots. The alerts,
`signals.json` and the LINE messages keep the watchlist order.

### BUY signals that are not bought

A BUY signal left after the gates is not an order yet: the ledger turns it
down when the name is already held, no slot is free, one lot costs more than
`max_position_pct` allows, or the order costs more than the cash. Most of
these print nothing of their own, so the monitor adds one line per full cycle
that had a BUY signal, saying what became of each:

```text
BUY signals: 3 (bought 1, over the position cap 1, not enough cash 1)
```

Only the outcomes that occurred are listed, and they add up to the number in
front:

| Outcome | Meaning |
|---|---|
| `bought` | A fill was booked. |
| `order working` | The broker accepted the order; nothing has filled yet. |
| `no answer from the broker` | The order may or may not be there; it is tracked and looked for. |
| `refused by the broker` | Rejected, or the order could not be placed; no further BUY for the name that day. A fill reported with the refusal is still booked. |
| `lunch break` | Deferred to the afternoon session. |
| `no price` | No current price for the name in this cycle. |
| `already held` | The name is an open position. |
| `order already tracked` | An order for the name is still working. |
| `no free slot` | `max_positions` is reached and no slot was freed in this cycle (a rotation whose SELL has not filled yet counts here). |
| `ledger not ready` | The ledger is on hold or cannot be saved. With every slot taken the signal counts under `no free slot`, which is checked first. |
| `re-entry cooldown` | Sold less than `reentry_cooldown_days` ago. |
| `refused earlier today` | The broker rejected a BUY for the name today. |
| `over the position cap` | One lot costs more than `max_position_pct` of the capital. |
| `not enough cash` | The order costs more than the ledger's cash. |
| `not enough cash with the price buffer` | Live only: one lot does not fit the funds once `live_buy_price_buffer_pct` is added. |
| `not sent` | The market closed or the lunch break began before the order went out, or the broker is read-only. |
| `other` | An outcome this version of the monitor does not know. It should not occur. |

A rotation (`rotation_enabled`: a `STRONG_BUY` arrives while every slot is
taken, and a losing position is sold to make room) is started only when the
newcomer could be bought once the loser is sold. The checks above run before
the sale, on the cash as it will be after it. If one of them would turn the
BUY down, nothing is sold, the log says so, and the signal counts under that
outcome:

```text
Rotation 7203.T -> 6758.T not started: the BUY would be turned down after the sale (not enough cash)
```

So these outcomes now also count a `STRONG_BUY` that found every slot taken
and could not have been bought even after a sale. `no free slot` is what is
left: no position qualifies as the loser, the newcomer's score is not far
enough above it, or the SELL of the rotation has not filled.

On the paper ledger a sale is therefore always followed by its BUY. Live:

- The proceeds of the sale are counted on top of the ledger's cash, not on top
  of the broker's available funds: whether those show the proceeds at once has
  not been observed. A live rotation starts only when the broker's funds cover
  the BUY as they stand.
- Two things cannot be known beforehand: the price the SELL fills at, and
  whether the broker takes the BUY. A sale that was not followed by a BUY is
  announced like any other trade, marked `(rotated out)`, and so is the sale
  of a rotation that went through (one more LINE message per rotation).

Where a 100-share lot is large against the capital, `over the position cap`
and `not enough cash` can rule out most of a watchlist: a day of BUY signals
and no order is then a matter of sizing, not of signals.

## Risk Management

| Parameter | Default | Description |
|---|---|---|
| `initial_capital` | 1,000,000 | Starting capital in JPY |
| `position_size_pct` | 0.10 | 10% of capital per trade (sized off initial capital, not remaining cash) |
| `max_positions` | 5 | Maximum concurrent open positions |
| `stop_loss_pct` | 0.05 | -5% hard stop loss |
| `take_profit_pct` | 0.15 | +15% take profit |
| `commission_rate` | 0.001 | 0.1% commission per trade |
| `commission_min` | 0 | Per-order commission floor (IBKR Japan: 88 = ¥80 + tax, with rate 0.00088) |
| `dividend_tax_rate` | 0 | Withholding on dividends credited at ex-date (JP: 0.20315) |
| `trailing_stop_enabled` | `true` | Once a position is up `activate_pct`, exit if price falls `distance_pct` below the high |
| `trailing_stop_activate_pct` | 0.05 | Trailing stop arms after +5% gain |
| `trailing_stop_distance_pct` | 0.03 | Exits if price drops 3% below the high-water mark |
| `max_hold_days` | 30 | Force-close positions held longer than N days (`0` to disable) |
| `rotation_enabled` | `true` | When portfolio is full, swap losing positions for stronger STRONG_BUY signals. Nothing is sold unless the newcomer could be bought after the sale |
| `rotation_max_pnl_pct` | -0.02 | Only rotate positions losing more than 2% (avoids churn) |
| `rotation_min_hold_hours` | 24 | New positions are protected from rotation for 24h |
| `reentry_cooldown_days` | 1 | Don't re-buy a ticker for N days after exit (prevents take-profit / stop-loss re-entry churn) |

Every paper trade is also written to `paper_trading*/trades.csv` for spreadsheet review.

### Splits, dividends and very large losses

Splits and dividends of held positions are read from Yahoo once a day and
applied to the ledger (entry price, share count, high-water mark, entry ATR;
dividends are credited to cash).

A loss of five times the stop or more (-20% for a 4% stop) is not taken at
face value: a 2:1 split the ledger does not know yet looks like -50%. The exit
check asks for fresh corporate-actions data and, with a live broker, compares
the share count there with the ledger:

| What it finds | What happens |
|---|---|
| A split (or dividend) that explains the loss | Applied to the ledger; nothing is sold because of it. One alert. |
| No split in the data, and the broker holds the ledger's share count, **on the first day** the loss is seen | Probably a real loss, but not sold that day: on the ex-date of a split the data can be late and the broker may not show the new shares yet (they are credited two business days later). One alert ("Exit WITHHELD today, probably a real loss"). Sell by hand if it is real. |
| The same, on a later trading day | A real loss: a stop-loss exit is due. One alert ("Gap through the stop"). |
| Anything else: the data cannot be read, or the broker's share count differs or cannot be read | No exit of any kind for that position, time exit included. One alert per day and reason ("Exit WITHHELD, possible split"); asked again on every check. Sell by hand if it is a real loss. |

Without a broker (paper) the data alone decides, by the same first-day rule.
The first day is kept in memory: after a restart it starts again.

### Performance Report

`scripts/perf_report.py` reads the `trades.csv` ledgers and prints a per-environment
scorecard (win rate, profit factor, expectancy, avg win/loss, by-reason breakdown).
A `--since DATE` slice limits the stats to trades after a given date, so a strategy
change can be judged against the trades that happened after it was deployed:

```bash
python3 scripts/perf_report.py                       # all three envs, default deploy-date slice
python3 scripts/perf_report.py --since 2026-06-29
python3 scripts/perf_report.py JP=paper_trading/trades.csv US=paper_trading_us/trades.csv
```

Pure standard library, so it runs with the system `python3` on the server. To capture
a weekly snapshot automatically (Sat 02:00 UTC → `perf_reports/YYYY-MM-DD.txt`):

```bash
bash scripts/install_perf_report_cron.sh
```

## Default Watchlists

- **JP (`config/default.json`)** — JPX-Nikkei Index 400 constituents (~398
  names) across all major sectors. Refreshed from the official JPX PDF with
  `scripts/update_jp_watchlist.py`.
- **US (`config/us.json`)** — S&P 500 constituents (~503 names) covering the
  full US large-cap universe. Refreshed from a maintained CSV with
  `scripts/update_us_watchlist.py`.

Edit either file to customize the watchlist, strategy parameters, and risk
management settings.

## Configuration

JP settings live in `config/default.json`; US settings in `config/us.json`.
Key sections:

- **market** - `name`, `currency_symbol`, `currency_code`, `benchmark_ticker`
  (`^N225` / `^GSPC`), `benchmark_name`, `state_dir` (where paper trading
  state is persisted — relative paths resolve to the project root)
- **watchlist** - Array of ticker symbols (use `.T` suffix for TSE, raw
  symbols for US — e.g. `AAPL`, `MSFT`)
- **strategy.params** - Indicator periods and thresholds
- **backtest** - Capital, position sizing, stop loss / take profit, plus
  `shares_per_lot` (100 for JP round lots, 1 for US)
- **monitor** - Polling interval, trading hours, and `timezone`
  (`Asia/Tokyo` / `America/New_York`)
- **ml.model_name** - Filename stem under `models/` so JP and US don't
  overwrite each other (`default` → `models/default.pkl`, `us` →
  `models/us.pkl`)
- **line** - LINE Messaging API alert settings (the same LINE channel can
  be reused across markets — alerts are prefixed with `[JP]` / `[US]`)

## LINE Alerts Setup

Alerts are sent via LINE Messaging API (free tier: 200 messages/month). No extra packages needed.

### 1. Create a LINE Official Account & Messaging API Channel

1. Go to [LINE Developers Console](https://developers.line.biz/console/)
2. Log in with your LINE account
3. Create a **Provider** (any name, e.g., "Kabu Trader")
4. Create a **Messaging API Channel** under that provider
5. On the channel page, go to the **Messaging API** tab
6. Issue a **Channel Access Token** (long-lived) at the bottom of the page

### 2. Get your User ID

On the same channel page, go to the **Basic settings** tab. Your **User ID** is listed there (starts with `U`).

### 3. Add the bot as a friend

Scan the QR code shown on the **Messaging API** tab with your LINE app. You must be friends with the bot to receive messages.

### 4. Configure

**Option A: Edit `config/default.json`**

```json
"line": {
  "enabled": true,
  "channel_access_token": "your_channel_access_token",
  "user_id": "Uxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
}
```

**Option B: Use environment variables** (recommended for security)

Set `"enabled": true` in config, then:

```bash
export LINE_CHANNEL_ACCESS_TOKEN="your_channel_access_token"
export LINE_USER_ID="Uxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

### How it works

- LINE message is sent automatically when the monitor detects a BUY or SELL signal
- Each signal is sent only once per day per stock (no duplicate messages)
- Alerts work in both `monitor` and `monitor --once` modes

## IBKR Live Trading Setup

The `IBKRBroker` adapter (`kabu_trader/brokers/ibkr.py`) lets the trader submit real orders to Interactive Brokers. It is **disabled by default** — paper trading still runs as the accounting layer; when `broker.enabled: true`, real orders are submitted before the local paper-state mutation.

### Recommended rollout

| Stage | `enabled` | `paper` | `readonly` | port | What it does |
|---|---|---|---|---|---|
| 1 | true | true | true | 4002 | Connect to paper Gateway, no orders |
| 2 | true | true | false | 4002 | Submit paper orders to Gateway |
| 3 | true | false | false | 4001 | LIVE — real money. Only after stage 2 has run cleanly for several sessions. |

For the Stage 3 transition (funding, permissions, sizing, smoke test, rollback), see [docs/GO_LIVE.md](docs/GO_LIVE.md).

What the flags guarantee, for both adapters:

- **`enabled: true` never degrades to paper.** If the adapter cannot be built (missing `ibind` / `ib_insync` after an image rebuild, unknown `broker.type`), `monitor` sends a LINE + email alert and exits with status 2 before it opens the ledger. It does not continue as a simulator on that ledger. Under a restart policy the container keeps restarting; the alert repeats at most every 6 hours (marker file `broker_init_failed.json` in the state directory, removed on the next successful start).
- **`readonly: true` sends no orders.** The ledger skips every BUY and SELL with a log line (`not sent: broker.readonly is true`) and books nothing, so stops do not fire in this mode. `monitor` says so once at start by LINE + email (at most every 6 hours across restarts, marker `broker_readonly.json`) and in every daily summary, not once per skipped order. A working BUY left from an earlier run is not cancelled either. The adapters also refuse `place_order` / `cancel_order` themselves, as a last line of defence for any other caller.
- **`paper` is not verified against the account.** With the Web API adapter it only sets the banner and report label: orders go to whichever account the OAuth token controls. Check the account with `python -m kabu_trader.cli broker` before trusting it.
- **Every order confirmation prompt is answered "yes" (Web API adapter), and logged.** IBKR can put a question before it takes an order (a market order warning, a price cap, an order without market data) and takes the order only once the question is confirmed. The adapter confirms all of them: which ones this account gets is not known yet, and an order that waits for an answer is a stop that does not go out. Each prompt is written to the log as one line when the order request ends, whether the order went through or not: `IBKR order prompt for SELL 100 7203.T (<client order id>): ids ['o163'], fields [...], answered yes; it asked: '<text>'`. `ids` are IBKR's own ids for the message, `fields` the names of the fields the prompt came with. `answered yes` is the answer the confirming reply was sent with; `answered yes (the reply raised TimeoutError)` when that request did not come back, so the broker may not have got it; `not answered` when no reply was sent. Each text is cut at 600 characters, and the account id, however it is written, and anything else of the shape of an IBKR account id is replaced by `<account>` in the whole line. Amounts are not replaced: the text is the broker's own and may name the value of the order or a limit of the account, so read a line before you share it. The lines are what a list of prompts to confirm will be made from (issue #54); until then nothing is declined. `docker logs kabu-trader-jp-live 2>&1 | grep 'IBKR order prompt'` shows them; the log goes with the container, so read it before a deploy replaces the container.

### 1. Open accounts and install IB Gateway

1. Open an IBKR Japan account (covers both JP/TSE and US markets via one API)
2. Once your live account is approved, you also get a **paper account** with simulated $1M — use it for stages 1 and 2
3. The Gateway runs in Docker on your server (the [`gnzsnz/ib-gateway`](https://github.com/gnzsnz/ib-gateway-docker) image)

### 2. Credentials and run Gateway

Put your **paper** credentials in `~/.ibkr.env` (chmod 600):

```
TWS_USERID=your_paper_username
TWS_PASSWORD=your_paper_password
```

Then start Gateway with `--network host` so it listens on the host's port 4002:

```bash
docker run -d --name ib-gateway --restart unless-stopped --network host \
  --env-file ~/.ibkr.env -e TRADING_MODE=paper \
  -e READ_ONLY_API=yes \
  -e EXISTING_SESSION_DETECTED_ACTION=primary \
  -e AUTO_RESTART_TIME="11:55 PM" \
  -e RELOGIN_AFTER_TWOFA_TIMEOUT=yes \
  -e TWOFA_TIMEOUT_ACTION=restart \
  -e TWOFA_EXIT_INTERVAL=180 \
  -e TIME_ZONE="America/New_York" \
  -e TWS_SETTINGS_PATH=/home/ibgateway/settings \
  -v ~/ibkr-data:/home/ibgateway/settings \
  gnzsnz/ib-gateway:stable
```

`EXISTING_SESSION_DETECTED_ACTION=primary` is **important** — without it, Gateway hangs on a modal "Existing session detected" dialog after any reconnect, and every API call hangs until someone clicks the dialog manually.

The 2FA / re-auth block (`AUTO_RESTART_TIME`, `RELOGIN_AFTER_TWOFA_TIMEOUT`, `TWOFA_TIMEOUT_ACTION`, `TWOFA_EXIT_INTERVAL`) plus the persisted `~/ibkr-data` bind-mount is what stops 2FA from being a nightly chore — see [2FA / re-auth automation](#2fa--re-auth-automation) below.

For stage 2 (placing orders), drop `READ_ONLY_API` (default is `yes`, so you must explicitly set it to `no`) — keep the rest of the env block:

```bash
docker run -d --name ib-gateway --restart unless-stopped --network host \
  --env-file ~/.ibkr.env -e TRADING_MODE=paper \
  -e READ_ONLY_API=no \
  -e EXISTING_SESSION_DETECTED_ACTION=primary \
  -e AUTO_RESTART_TIME="11:55 PM" \
  -e RELOGIN_AFTER_TWOFA_TIMEOUT=yes \
  -e TWOFA_TIMEOUT_ACTION=restart \
  -e TWOFA_EXIT_INTERVAL=180 \
  -e TIME_ZONE="America/New_York" \
  -e TWS_SETTINGS_PATH=/home/ibgateway/settings \
  -v ~/ibkr-data:/home/ibgateway/settings \
  gnzsnz/ib-gateway:stable
```

**Approve 2FA on the IBKR mobile app** — the first login still needs a push approval (paper login uses IB Key push). Watch for the push and tap "Approve". With the re-auth block above, a *missed or timed-out* push now re-fires automatically, and the nightly restart no longer needs 2FA at all. Verify login completed:

```bash
docker logs ib-gateway | grep "Login has completed"
```

### 2FA / re-auth automation

IBKR's IB Key push needs a human tap and **cannot be disabled** on a live account. You can't automate the tap itself — but you *can* make the Gateway stop demanding one every night, and recover on its own when a push is missed. The env vars in the launch commands above do this:

| Variable | Value | What it does |
|---|---|---|
| `AUTO_RESTART_TIME` | `"11:55 PM"` (in `TIME_ZONE`) | IBC does a **soft restart** just before IBKR's nightly maintenance that reuses the session token — **no re-login, no 2FA**. Replaces the nightly forced logout, so 2FA drops from nightly to ~weekly (IBKR forces a true re-auth once a week). |
| `RELOGIN_AFTER_TWOFA_TIMEOUT` | `yes` | If the push **times out** (you didn't tap in time), IBC re-initiates login and **a fresh push is sent automatically** instead of leaving the Gateway stuck logged-out. |
| `TWOFA_TIMEOUT_ACTION` | `restart` | Backstop: if relogin doesn't recover, the process exits and `--restart unless-stopped` brings it back to retry login. |
| `TWOFA_EXIT_INTERVAL` | `180` | Seconds IBC waits for login to finish after you acknowledge 2FA (default 60). Raised so a slow tap doesn't time out. |

**The bind-mount is mandatory for this to work:** `-v ~/ibkr-data:/home/ibgateway/settings` (with `TWS_SETTINGS_PATH=/home/ibgateway/settings`). The autorestart token lives in that settings dir; without persistence a `docker rm`/recreate wipes it and you're back to nightly 2FA.

Watch the re-auth loop live:

```bash
docker logs -f ib-gateway 2>&1 | grep -iE "second factor|relogin|Login has completed"
```

A timed-out push should be followed by a relogin line and a second push; tap it and you'll see `Login has completed`. The monitor's broker watchdog still emails/LINEs you (`force_email=True`) if the Gateway stays down — keep it on to catch the ~weekly forced re-auth.

### 3. Enable in config

In `config/default.json` (or `config/us.json`):

```json
"broker": {
  "enabled": true,
  "type": "ibkr",
  "host": "127.0.0.1",
  "port": 4002,
  "client_id": 1,
  "paper": true,
  "readonly": true
}
```

Smoke-test before unlocking writes:

```bash
docker compose exec kabu-trader-jp python -c "from kabu_trader.brokers.ibkr import IBKRBroker; b=IBKRBroker(host='127.0.0.1', port=4002, paper=True, readonly=True); b.connect(); print(b.get_account_summary()); b.disconnect()"
```

You should see something like `{'AvailableFunds': 1000000.0, ...}`.

### Important: host network mode

The `kabu-trader-jp` service uses `network_mode: host` (see `docker-compose.yml`) specifically so it connects to Gateway via `127.0.0.1:4002`. **Don't change this.**

Why: IB Gateway's API enforces a TrustedIPs filter. Gateway's JVM listens IPv6 dual-stack, and an IPv4 connection from a docker bridge IP (e.g. `172.19.0.3`) is seen by Java as the IPv6-mapped form `::ffff:172.19.0.3`, which doesn't string-match the trusted-IP entry. Gateway accepts the TCP then silently closes — looks identical to a network timeout. IBC's launch script clears `JAVA_TOOL_OPTIONS` and filters out `-Djava.net.preferIPv4Stack=true` from `vmoptions`, so the IPv4-stack flag can't be forced through. Host networking sidesteps the whole problem by making the source IP `127.0.0.1` (always trusted, no IPv6 mapping).

### Daily reconciliation (recommended)

After each session, diff local positions (and cash) against the live broker and get an alert on drift, on LINE and by email:

```bash
# manual one-off
docker compose exec kabu-trader-jp python -m kabu_trader.cli reconcile

# automated: Mon–Fri at 07:00 UTC (16:00 JST, 30 min after the TSE close at 15:30).
# Not at the close itself: an order that fills in the closing auction is booked
# by the monitor a few minutes later, and until then ledger and broker differ.
# Amazon Linux 2023: `sudo dnf install -y cronie && sudo systemctl enable --now crond` first.
(crontab -l 2>/dev/null; echo "0 7 * * 1-5 cd ~/kabu-trader && /usr/bin/docker compose exec -T kabu-trader-jp python -m kabu_trader.cli reconcile >> /tmp/reconcile.log 2>&1") | crontab -
```

The reconcile exits 0 when local matches broker (positions held by both with same share count). It exits 1 and alerts on LINE **and** by email when:

- A ticker is in both but with different shares (real drift)
- A ticker is at the broker but not local (broker has something we don't know about)
- A ticker is local but not at the broker (a live SELL for it is refused, so its stop cannot execute)
- Cash differs by more than `broker.reconcile_cash_tolerance`, if that is set

It exits 2, also with an alert, when the comparison could not be made (ledger unusable, broker unreachable).

The broker's default positions read is cached on IBKR's side and can be stale or empty right after a fill or at the start of a session. When it disagrees with the ledger, reconcile reads the positions a second time, uncached, and uses the larger count per ticker (the rule the SELL path uses); a ledger position that still differs is also asked for by its contract id. A line starting with `Positions:` says so when the reads differ or one of them failed. A difference on a ticker whose order the ledger still tracks is reported like any other, with a note that a fill may not be booked yet.

The cash difference is always printed (`Cash: ledger minus broker = …`, the broker figure being `TotalCashValue`; the balances themselves are not printed) but only alerted on when `broker.reconcile_cash_tolerance` is set. The two are not expected to match to the yen: the ledger credits a dividend at its ex-date and the broker pays it weeks later. Watch the printed difference for a while before choosing a tolerance.

### Alerts when something fails

| Situation | Alert | Setting |
|---|---|---|
| A live SELL fails (broker positions unreadable, order not confirmed or refused, order ended unfilled, the exit raised) | First failure, then every 30 min while it keeps failing; at once when it starts failing in a different way. The exit itself is retried on every check | `backtest.sell_failure_alert_repeat_minutes` (default 30; 0 = every failure) |
| The broker does not answer an order (timeout, dropped connection, unreadable reply) | `not confirmed` at once: the order may or may not be there. Then `found at the broker` (in its order list) or `found among the executions` (it has filled); or, when neither has shown it, `was not placed, sending again` (SELL; `reached the broker, looking for it` if the broker then refuses the second order because the id is taken, and `ended unfilled at the broker, sending a new one` once the looks show that order neither working nor filled) or `still not confirmed` (BUY, kept for the day), or `part filled, its rest not found` (the executions showed a part of it: kept for the day, nothing more is sent). The alert that gives an order up says whether the executions showed nothing or could not be read. `executions exceed the order` if they show more shares under the order's id than it was for. `has fills that cannot be booked` if the executions show rows under an id the broker said is taken and they cannot be booked for the order (kept for the day, nothing more is sent). `cannot be looked for` after 15 min in which no look could count; the alert says why: the order list or the executions cannot be read, or, for an order whose id the broker said is taken, the list shows nothing under that id, rows under it that cannot be taken for the order, or another SELL for the ticker that has not ended (placed by hand, say) | `backtest.unconfirmed_order_checks` (default 2 looks) |
| An exit (stop, take-profit, signal, time) is due on a position whose BUY is partly filled and still working | The unfilled rest of the BUY is cancelled first, and the SELL goes out once the BUY has ended. `Live exit blocked by a working BUY`, once per order, when that does not happen: the broker does not take the cancel (an error, or an answer that is not its acknowledgement; asked again on every check), or it took the cancel and the order has still not ended a minute later (asked again then, and 2, 4, 8 … minutes after the request before, whatever the answer; not asked again while the broker reports the cancel as pending). The broker's acknowledgement says the request was taken, not that the order was cancelled, so the order is followed until it has ended | – |
| A step of the monitor loop raises | First time per step and kind of error, then after 1 h, 2 h, 4 h … up to once a day while it keeps failing (the exit check: every hour). A step that has not failed for 20 hours starts again at the first interval. The loop keeps running, and the daily summary counts the day's errors | `monitor.error_alert_repeat_seconds` (default 3600, the first interval) |
| Broker API down in the watchdog window | After 5 min, then every 30 min, and once on recovery | `broker.health_alert_after_seconds`, `broker.health_alert_repeat_seconds` |

All of these go to LINE and email. Because the loop now survives a failed step, one more rule applies: while the ledger cannot be saved (disk full, read-only filesystem) no new position is opened, since a position that exists only in memory is lost on a restart. Exits go on and are announced as usual; an alert says `Ledger could NOT be saved` (at most hourly) and another one when it is saved again, and the daily summary says `LEDGER NOT SAVED` meanwhile. Do not restart the monitor in that state before the cause is fixed.

An order is not sent a second time while the first one may be at the broker:

- **No answer from the broker.** Only the broker's own refusal counts as "not sent": an HTTP 4xx, an error in the reply, a declined confirmation. Anything else, a timeout above all, leaves open whether the order arrived. While an order is being placed each request is sent once: the library's automatic re-send is switched off, because the answer to a second copy of a request says nothing about the first. An order with an open outcome is tracked without an id, no other order for the ticker is sent, and every check looks for it in the broker's order list, by the client order id it was sent under: the rows of our orders carry it (as `order_ref`), so a row with another id or with none is somebody else's order, placed by hand say, and is never taken for it. (An order from an adapter that sends no id is looked for as the single working order of that ticker, side and size, or a single filled one, on a day for which the ledger has booked no fill of that side for the ticker.) One id can stand on several rows: a request the broker refuses because the id is taken leaves a row of its own in the session's list, with status `Inactive` and an order id that reads "not found". Among the rows under the id a working one is the order; failing that, one that ended some other way than `Inactive`; an `Inactive` row only when it is alone and no request under the id can have been refused. Found, it is followed like any working order and its fills are booked. The order list alone is not enough: IBKR shows an order that has ended only to the brokerage session that placed it, so a market order that filled at once is missing from the list whenever the session was started again in between, which is likely when a reply was lost. Before a look counts as "not there", the day's executions are therefore read as well (they are shown to every session and carry the client order id), and a fill found under the order's client order id is booked: in full, the order is done; in part, that part is booked and the looks go on for the rest (the order id an execution gives is of no use for it: the status of an order that is not in the session's list reads "not found"). However many orders are looked for, the executions endpoint is asked at most once in 5.5 s: IBKR allows it one request per 5 s and may shut out a client that goes faster, so within that time the last answer is used again. The first answer of a session, if empty, is asked for once more after that gap (the first call of a session answers empty). While the order list cannot be read the executions are still read, at most every 30 s per order, and nothing is counted. Not found on `backtest.unconfirmed_order_checks` looks at least 30 s apart (default 2, about two minutes with the 60 s exit check):
  - a SELL counts as not placed and is sent again, sized by an uncached positions read (shares the first order sold unseen are not sold twice) and under the same client order id. If the broker refuses it for a reason of its own, the next attempt gets an id of its own. If it refuses it because the id is taken, the first order reached the broker after all. That does not say it is working: IBKR keeps an id taken after its order has ended (seen on the account, 2026-12-22). So it is that first order that is tracked again, for its own size, and looked for the same way: a working row under its id is followed, a fill among the executions is booked. When the looks show neither (`unconfirmed_order_checks` of them, and never fewer than two), it has ended without a fill, and the next check sends a new SELL under a new id, again sized by an uncached positions read. Such a look counts only if all of this holds: the list shows rows under the id and all of them are `Inactive` (the refusal leaves such a row in the list of the session that was refused, so this is a list that shows the id); it shows no SELL for the ticker under another id or without one that has not ended; and the executions were read and show nothing under the id. Otherwise nothing is concluded and the order stays tracked for the day, with an alert after 15 min: a list with nothing under the id is not known to show the order either, and fills under the id say that an order under it did fill, even where they cannot be booked (a SELL that was sent again under the id before the refusal: its size is not known);
  - a BUY stays tracked until the end of the trading day, so that a fill that shows up later, in the order list or among the executions, is still booked. It is not sent again that day;
  - an order of which the executions have shown a part stays tracked for the day as well, SELL included: it exists, so a second order would be a twin. The alert asks to check the position and sell the rest at the broker if it is still held.
  - after the close and the day after: an order that reaches the broker after the close is held there and works in the next session, so an order whose reply was lost is not given up while the market is closed (the monitor goes on polling at night, and the date changes at midnight): it is still found if the list shows it, a fill among the executions is booked, and no look counts. In the session of a day after its own it is looked for as on its own day, from the first look, and never with fewer than two looks (the first list a session gives may not have it yet). A SELL that these do not show is sent again as above, sized by an uncached positions read and under the same client order id: if the first order is at the broker after all, the broker refuses the second, and the first is then looked for and followed (or, if it has ended, a new SELL follows under a new id, as on its own day: some minutes after the open instead of at once). A BUY, or an order of which a part is booked, is given up after those looks with the `status unknown` alert. A SELL that is given up some other way in that session (three checks in a row without an order list) is followed by the same replacement, and its alert says so. What the next SELL replaces is saved with the ledger (`resend` in `state.json`, written only while there is such an entry) and holds through the first trading day after its own, by the exchange calendar: an order can only be held for that one session. It used to live in memory, for its own day: a restart, or the next morning, made the SELL after it an ordinary one, under a new id that the broker cannot refuse.
- **An order whose status can no longer be read.** The status endpoint answers only for the orders the brokerage session knows: for an order that ended in another session it says "not found", and goes on saying so. A working order that fills while nobody looks, and whose session is then started again, would never be booked: a BUY would be shares at the broker without a stop. So while the status of a tracked order cannot be read, its fills are taken from the executions (at most every 30 s per order), told by the order id or, if no execution carries that id, by the client order id the order was sent under. A SELL that was sent again under the client order id of an earlier one and got an answer, or none at all, is told by its order id alone: the earlier order's executions may stand under the same client order id. For the same reason such a SELL is not looked for among the executions while it has no order id: it is looked for in the order list and sent again, or kept for the day, as described above. If it filled unseen, it ends with the alert that the broker holds nothing to sell. (A SELL the broker refused as a twin is not such an order: nothing came of it, and what is tracked is the first order, told by the id it alone was sent under.) The order list is asked as well, at most every 30 s per order: a later session was seen to list an order that had been cancelled in an earlier one. A row that says the order ended without being filled in full (cancelled, rejected, inactive) ends it the same day, with what the executions and the row say was filled, so that a SELL can be sent again. A row that says it filled is left to the executions, which carry the price. With neither a readable status nor such a row, an order that is not filled in full stays tracked as before, and no order is sent because of what the executions show. An order from an earlier day gets the same look before it is given up. It is given up only in the session, and not on one list: while the market is closed (the date changes at midnight, and the monitor polls all night) an order of an earlier day is ended by a status or a row that says it has ended and by nothing else, and in the session it takes two order lists without it, at least 30 s apart, because an order that reached the broker after the close is held, works in the next session, and may be missing from the first list a session gives. That goes for an order with an order id and for one that was answered without (it is looked for by its client order id). The first SELL for that ticker can therefore come about a minute after the open. For such an order the list is read at most every 30 s: an exit that cancels a working BUY polls it six times within three seconds, IBKR allows the list one request in five, and three failed reads in a row still give an order up in the session (so that a status that never changes cannot hold a stop for ever). The SELL after a SELL given up that way is sent under its client order id, so that the broker refuses it if the order is working after all.
- **A BUY the broker accepts and then ends without a fill** is not sent again that day. A SELL in the same situation is, since an exit has to keep trying.
- **A reply that cannot be booked** leaves the order tracked by its id, and one tracked order that cannot be followed no longer stops the others or the exit check.

Two timeouts keep a stalled connection from holding the (single-threaded) loop, and with it the exit checks: `line.timeout_seconds` (default 10) and `llm_sentiment.timeout_seconds` (default 60, with `llm_sentiment.max_retries`, default 1).

### Known gotchas

- **Nightly Gateway restart (~midnight ET)** invalidates the session. The IBKRBroker auto-reconnects on the next API call (throttled to one attempt per 30s), so a single missed signal is the worst case. With `AUTO_RESTART_TIME` set (see [2FA / re-auth automation](#2fa--re-auth-automation)), the nightly cycle becomes a soft restart that keeps the session — no re-login, no 2FA.
- **2FA push** is needed on the *first* login and on IBKR's ~weekly forced re-auth — not every night, once `AUTO_RESTART_TIME` is configured. A missed/timed-out push re-fires automatically when `RELOGIN_AFTER_TWOFA_TIMEOUT=yes`. The autorestart token only persists if the settings dir is bind-mounted (`-v ~/ibkr-data:/home/ibgateway/settings`).
- **Fill price** in PaperTrader is the signal price, not the actual broker fill. Volatile names can show cents of drift. Reading back `trade.fills` to override `entry_price` is on the to-do list.
- **`docker rm` wipes filesystem edits** inside the Gateway container (jts.ini, IBC config). For persistent custom config, use `CUSTOM_CONFIG=yes` and bind-mount the config files.

## Project Structure

```
kabu-trader/
  config/
    default.json          # Default configuration
  kabu_trader/
    __init__.py
    cli.py                # CLI entry point
    data_fetcher.py       # Stock data fetching via yfinance
    indicators.py         # Technical indicators (SMA, RSI, MACD, BB, Ichimoku, MFI, ADX, RS)
    ml_features.py        # ML feature engineering (35 features)
    ml_model.py           # Gradient Boosting model training and prediction
    llm_sentiment.py      # LLM-based news sentiment analysis (OpenAI)
    news_fetcher.py       # News headline fetcher via yfinance
    strategy.py           # Swing trading strategy engine
    backtester.py         # Backtesting engine with performance metrics
    monitor.py            # Real-time price monitor with alerts
    notifier.py           # LINE notifications via Messaging API
  models/
    default.pkl           # Trained ML model (generated by train command)
```

## Disclaimer

This software is for educational and research purposes only. It does not constitute financial advice. Trading stocks involves risk, and past performance does not guarantee future results. Always do your own research before making investment decisions.
