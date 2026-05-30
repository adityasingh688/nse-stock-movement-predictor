# NSE Stock Movement Prediction Project

This project predicts short-term Indian stock movement using technical indicators, point-in-time fundamental features, XGBoost, walk-forward validation, and a simple strategy backtest.

It is designed as a realistic first version of a stock ML project: it predicts future return, creates buy/hold signals, compares performance through a backtest, and shows results in a dashboard.

## Features

- Downloads NSE stock data with `yfinance`
- Builds technical indicators such as RSI, MACD, EMA, SMA, Bollinger Band width, ATR, ADX, OBV, ROC, momentum, volatility, and lag features
- Adds quarterly fundamental features with a reporting lag, including revenue growth, earnings growth, debt/equity, current ratio, net margin, operating cash flow ratio, and free cash flow margin
- Adds a latest-news sentiment snapshot for the dashboard using Yahoo Finance headlines and a lightweight sentiment scorer
- Predicts 3-day future log return
- Uses walk-forward yearly validation
- Avoids LSTM-style ticker sequence mixing by keeping ticker histories separate during feature and target creation
- Includes transaction costs in the strategy backtest
- Reports accuracy, precision, recall, F1, RMSE, R2, strategy return, Sharpe ratio, profit factor, and max drawdown
- Saves model, predictions, metrics, and equity curve
- Includes a Streamlit dashboard

## Setup

```bash
pip install -r requirements.txt
```

## Data Provider

The project is configured to use EODHD first:

```yaml
market_data_provider: "eodhd"
```

Set your EODHD API key before training:

```bash
$env:EODHD_API_KEY="your_api_key_here"
```

If `EODHD_API_KEY` is not set, the project automatically falls back to `yfinance` so the app can still run for development.

## Train

```bash
python main.py train
```

Refresh latest sentiment only:

```bash
python main.py sentiment
```

Outputs are saved in:

```text
data/results/
```

## Dashboard

```bash
streamlit run app/dashboard.py
```

## Project Structure

```text
config/settings.yaml      project settings and stock universe
src/data_loader.py        downloads market and stock data
src/features.py           creates technical indicators
src/fundamentals.py       creates point-in-time fundamental features
src/sentiment.py          creates latest-news sentiment snapshot
src/targets.py            creates future-return labels
src/models.py             model definition
src/backtest.py           strategy return simulation
src/metrics.py            prediction and trading metrics
src/train.py              end-to-end training pipeline
app/dashboard.py          Streamlit dashboard
main.py                   command entrypoint
```

## Important Note

This is an educational research project, not financial advice. Stock prediction is uncertain, and live trading requires licensed data, stronger validation, transaction cost modeling, slippage assumptions, historical news archives, and risk controls.
