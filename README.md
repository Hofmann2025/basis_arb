# ES/SPY Basis Arbitrage Backtest System

ES futures vs SPY ETF basis arbitrage strategy — exploiting mean-reverting mispricing between E-mini S&P 500 futures and the SPY ETF using a theoretical cost-of-carry model.

## Performance (Real Data, 2021-01 to 2025-01)

| Metric | Value |
|--------|-------|
| Total Return | 10.39% |
| Annualized Return | 2.54% |
| Max Drawdown | 0.26% |
| Profit Factor | **7.98** |
| Win Rate | **72.9%** |
| Avg P&L / Trade | **$1,640** |
| Total Trades | 48 |
| Avg Holding | 5.0 days |

> Returns include cash interest on idle capital (SOFR rate). Trade-only alpha: $78,725 on $5M capital.

## How It Works

### Theoretical Basis Model

The fair value of ES futures follows cost-of-carry:

```
F_theory = S_index × (1 + r × T) - PV(dividends)
```

Where:
- `S_index = SPY_price × 10` (SPY to index conversion)
- `r` = SOFR rate (risk-free rate from NY Fed)
- `T` = time to expiry in years
- `PV(dividends)` = expected SPY dividends discounted to present

**Mispricing** = `F_actual - F_theory`

### Signal Generation

Z-score of mispricing over a rolling window:

```
z = (mispricing - mean) / std
```

| Signal | Condition | Action |
|--------|-----------|--------|
| Entry Long ES | z < -2.0 | Buy ES, Short SPY |
| Entry Short ES | z > +2.0 | Sell ES, Buy SPY |
| Exit | \|z\| < 0.5 | Close position |
| Stop | holding > 15 days | Close position |

### Optimized Parameters

Found via grid search over 60 parameter combinations:

```yaml
lookback_window: 10     # rolling window for z-score
entry_threshold: 2.0    # entry at 2σ deviation
exit_threshold: 0.5     # exit when mispricing reverts to 0.5σ
max_hold_days: 15       # maximum holding period
```

## Quick Start

### 1. Setup

```bash
cd basis_arb
pip install -r requirements.txt
cp .env.example .env  # add your POLYGON_API_KEY
```

### 2. Download Data

```bash
python main_backtest.py download
```

Downloads:
- **SPY** daily OHLCV from Polygon.io (free tier, 2021+)
- **ES futures** continuous contract from Yahoo Finance (free)
- **SOFR** rates from NY Fed API
- **SPY dividends** from Polygon.io

### 3. Run Backtest

```bash
# Theoretical basis model (recommended)
python main_backtest.py run --report

# Simple mode (raw basis z-score, no cost-of-carry model)
python main_backtest.py run --simple --report

# Custom parameters
python main_backtest.py run --report --capital 10000000 --start 2022-01-01 --end 2025-01-01
```

### 4. Parameter Optimization

```bash
python param_sweep.py
```

Sweeps lookback, entry/exit thresholds, max hold days across 69 combinations.

### 5. Run Tests

```bash
pytest -v
```

81 tests covering financial logic, P&L accounting, signal generation, and position management.

## Project Structure

```
basis_arb/
├── main_backtest.py          # CLI entry point
├── main_monitor.py           # Live monitoring entry point
├── param_sweep.py            # Parameter optimization
├── config/
│   ├── __init__.py           # Config loader (YAML + env vars)
│   └── config.yaml           # All parameters
├── data/
│   ├── downloader.py         # Polygon.io API (SPY, dividends)
│   ├── yfinance_loader.py    # Yahoo Finance (ES futures)
│   ├── sofr.py               # NY Fed SOFR rates
│   ├── dividends.py          # Dividend prediction (no look-ahead bias)
│   ├── storage.py            # Parquet storage layer
│   └── synthetic.py          # Synthetic ES data generator (OU process)
├── models/
│   ├── theoretical_basis.py  # Cost-of-carry fair value model
│   ├── signals.py            # Z-score signal generation + position sizing
│   └── calendar_spread.py    # Phase 2: calendar spread model
├── backtest/
│   ├── engine.py             # Bar-by-bar backtest engine
│   ├── position.py           # Position tracking (dividends, borrow, P&L)
│   ├── costs.py              # Transaction cost model (commissions, spread, borrow)
│   └── metrics.py            # Sharpe, Sortino, Calmar, drawdown, trade stats
├── analysis/
│   ├── report.py             # Text reports, trade logs, CSV export
│   └── visualize.py          # Equity curve, basis analysis, P&L distribution
├── live/
│   ├── monitor.py            # Real-time basis monitoring
│   └── execution.py          # IB API execution (placeholder)
└── tests/                    # 81 unit + integration tests
```

## Data Sources

| Data | Source | Cost |
|------|--------|------|
| ES Futures (continuous) | Yahoo Finance `ES=F` | Free |
| SPY OHLCV | Polygon.io | Free (2021+) |
| SPY Dividends | Polygon.io | Free |
| SOFR Rates | NY Fed API | Free |

## Transaction Cost Model

| Cost Component | Value |
|----------------|-------|
| ES commission | $2.50 / contract / side |
| ES bid-ask spread | 0.25 pts × $50 = $12.50 |
| SPY bid-ask spread | $0.01 / share |
| SPY borrow rate | 0.3% annual (for short positions) |
| ES margin | $13,000 / contract |

## P&L Accounting

- Cash changes only from: interest (SOFR on idle cash) and realized P&L on position close
- Unrealized P&L tracked separately for equity/drawdown reporting
- Dividends and borrow costs accumulate inside positions, realized on close
- No daily mark-to-market cash sweeps (avoids double-counting)

## Key Design Decisions

- **No look-ahead bias**: Dividend predictor uses only trailing data as of each bar date
- **O(1) per-bar z-score**: Incremental computation, not full rolling recalc
- **Drawdown halt with cooldown**: 8% drawdown triggers 10-day trading halt, then resumes
- **Contract roll handling**: Continuous contract split into quarterly segments, roll detection resets tracking

## License

MIT
