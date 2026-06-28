# Taiwan Swing Trading AI System

An end-to-end machine learning system that predicts short-term BUY/HOLD/SELL signals
for Taiwan tech/semiconductor stocks, combining technical analysis, institutional
fund flows, macro indicators, and fundamental data.

## Overview

This project builds a complete pipeline — from raw data ingestion to daily
AI-generated trading signals — for ~920 Taiwan technology and semiconductor stocks.
It is designed as a personal research and portfolio project demonstrating data
engineering, feature engineering, and applied machine learning skills.

**Key results:**
- 16+ years of historical data (2010–present), 3M+ daily price records
- 119 engineered features across 10 categories
- XGBoost 3-class classifier with honest walk-forward validation
- SELL signal precision: 66.6% | BUY signal precision: 58.5%
- Fully automated daily pipeline via Windows Task Scheduler

## Architecture

Data Sources (FinMind API, Yahoo Finance, Kaggle)

↓

SQLite Database (stock prices, institutional flows, financials,

monthly revenue, margin trading, futures positions)

↓

Feature Engineering (119 features: technical, momentum, volatility,

volume, institutional, macro, fundamental)

↓

XGBoost Model (3-class: BUY / HOLD / SELL, walk-forward validated)

↓

Daily Automated Pipeline (gap detection → update → rebuild → predict)

↓

Ranked Signal Output (confidence-scored buy/sell recommendations)

## Feature Categories (119 total)

| Category | Examples | Count |
|---|---|---|
| Trend | Moving averages, golden cross, new highs/lows, relative strength | 22 |
| Momentum | RSI, MACD, Stochastic, Williams %R | 15 |
| Volatility | Bollinger Bands, ATR, historical volatility | 8 |
| Volume | Volume ratios, OBV, price-volume divergence | 7 |
| Institutional Flows | Foreign/trust/dealer net buying, consecutive buy streaks | 10 |
| Taiwan Market | TAIEX index trend, RSI, bull/bear regime | 7 |
| US Markets | SOX, NASDAQ, S&P 500, VIX, TSM ADR, USD/TWD | 19 |
| Fundamentals | ROE, margins, asset turnover, leverage | 13 |
| Monthly Revenue | YoY growth, acceleration | 3 |
| Margin Trading & Futures | Margin/short balances, foreign futures positioning | 13 |

## Model

- **Algorithm:** XGBoost multi-class classifier (`multi:softprob`)
- **Labels:** BUY (≥5% rise in 3 trading days), SELL (≥5% drop), HOLD (otherwise)
- **Validation:** Walk-forward time-series cross-validation (5 folds) — the model
  is only ever evaluated on data it has never seen during training, avoiding
  look-ahead bias
- **Training data:** ~2.7M labeled samples across ~920 stocks

## Daily Automation

`daily_run.py` is triggered automatically every day via Windows Task Scheduler:

1. Detects any gap between the database's latest date and today
2. Backfills missing price, institutional, margin, and futures data
3. Rebuilds the full feature matrix
4. Retrains the model weekly (Mondays)
5. Generates ranked BUY/SELL signals with confidence scores

This removes the need for any manual intervention — the system self-heals
data gaps (e.g. after the machine was offline) and always produces an
up-to-date prediction.

## Tech Stack

- **Language:** Python 3.14
- **ML:** XGBoost, scikit-learn
- **Data:** pandas, NumPy, SQLite
- **Data sources:** FinMind API, yfinance, Kaggle historical datasets
- **Automation:** Windows Task Scheduler, subprocess orchestration

## Project Structure

├── database.py              # SQLite schema and connection management

├── fetcher.py                # FinMind/TWSE API data fetchers

├── pipeline.py                # Daily incremental data pipeline

├── features.py                # Feature engineering (119 features)

├── model.py                   # XGBoost training, validation, prediction

├── fundamentals_fetcher.py    # Quarterly financial statement updates

├── revenue_fetcher.py         # Monthly revenue updates

├── margin_fetcher.py          # Margin trading data updates

├── futures_fetcher.py         # Foreign institutional futures positioning

├── update_all.py              # Orchestrates all data source updates

├── daily_run.py                # Self-healing daily automation entry point

└── stress_test.py             # Model validation on historical market crash days

## Honest Limitations

- Free-tier API rate limits constrain how much historical depth can be
  backfilled in a single run; the pipeline includes automatic retry/backoff
  logic to handle this gracefully
- Walk-forward validation shows realistic (not inflated) precision —
  short-term price prediction is inherently noisy, and this system is
  designed as a screening/research tool rather than a guaranteed trading
  strategy
- Currently scoped to ~920 Taiwan technology/semiconductor stocks

## Disclaimer

This project is for educational and research purposes only. It does not
constitute financial advice. Past model performance does not guarantee
future results.

---

*Built as an independent project to apply machine learning and data
engineering skills to a real-world, high-noise prediction problem.*