import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (
    EQUITY_CURVE_PATH,
    LATEST_FUNDAMENTALS_PATH,
    METRICS_PATH,
    PREDICTIONS_PATH,
    SENTIMENT_PATH,
)


def format_money(value: float) -> str:
    if pd.isna(value):
        return "Not available"
    crore = value / 10_000_000
    return f"Rs {crore:,.2f} Cr"


def format_percent(value: float) -> str:
    if pd.isna(value):
        return "Not available"
    return f"{value:.2%}"


def format_number(value: float) -> str:
    if pd.isna(value):
        return "Not available"
    return f"{value:.2f}"


st.set_page_config(page_title="NSE Stock Movement Predictor", layout="wide")

st.title("NSE Stock Movement Predictor")
st.caption("ML signals, transparent backtesting, and risk metrics for Indian equities.")

if not PREDICTIONS_PATH.exists() or not METRICS_PATH.exists():
    st.warning("No results found yet. Run `python main.py train` first.")
    st.stop()

predictions = pd.read_csv(PREDICTIONS_PATH, parse_dates=["date"])
metrics = pd.read_csv(METRICS_PATH)
equity = pd.read_csv(EQUITY_CURVE_PATH, parse_dates=["date"])
sentiment = pd.read_csv(SENTIMENT_PATH) if SENTIMENT_PATH.exists() else pd.DataFrame()
latest_fundamentals = (
    pd.read_csv(LATEST_FUNDAMENTALS_PATH) if LATEST_FUNDAMENTALS_PATH.exists() else pd.DataFrame()
)

model_name = st.selectbox("Model", metrics["model"].tolist())
metric_row = metrics[metrics["model"] == model_name].iloc[0]
model_predictions = predictions[predictions["model"] == model_name].copy()
model_equity = equity[equity["model"] == model_name].copy()
model_equity["equity"] = (1 + model_equity["strategy_return"].fillna(0)).cumprod()

cols = st.columns(6)
cols[0].metric("Accuracy", f"{metric_row['accuracy']:.2%}")
cols[1].metric("F1", f"{metric_row['f1']:.2%}")
cols[2].metric("Return", f"{metric_row['strategy_return_pct']:.2f}%")
cols[3].metric("Sharpe", f"{metric_row['sharpe']:.2f}")
cols[4].metric("Profit Factor", f"{metric_row['profit_factor']:.2f}")
cols[5].metric("Max Drawdown", f"{metric_row['max_drawdown_pct']:.2f}%")

left, right = st.columns([2, 1])

with left:
    st.subheader("Strategy Equity Curve")
    st.line_chart(model_equity.set_index("date")["equity"])

with right:
    ticker = st.selectbox("Stock", sorted(model_predictions["ticker"].unique()))
    latest = model_predictions[model_predictions["ticker"] == ticker].sort_values("date").tail(1).iloc[0]
    signal = "BUY" if latest["pred_direction"] == 1 else "HOLD / AVOID"
    st.subheader(ticker)
    if "pred_probability" in latest and pd.notna(latest.get("pred_probability")):
        st.metric("Positive Move Probability", f"{latest['pred_probability']:.2%}")
    else:
        st.metric("Latest Predicted 3-Day Return", f"{latest['pred_return']:.2%}")
    st.metric("Signal", signal)
    st.caption(f"Last tested date: {latest['date'].date()}")

    st.subheader("Fundamental Snapshot")
    fundamental_source = latest
    if not latest_fundamentals.empty:
        ticker_fundamentals = latest_fundamentals[latest_fundamentals["ticker"] == ticker]
        if not ticker_fundamentals.empty:
            fundamental_source = ticker_fundamentals.iloc[0]

    fundamental_snapshot = pd.DataFrame(
        [
            {"Metric": "Revenue", "Value": format_money(fundamental_source["total_revenue"])},
            {"Metric": "Net Income", "Value": format_money(fundamental_source["net_income"])},
            {
                "Metric": "Revenue Growth YoY",
                "Value": format_percent(fundamental_source["revenue_growth_yoy"]),
            },
            {
                "Metric": "Earnings Growth YoY",
                "Value": format_percent(fundamental_source["earnings_growth_yoy"]),
            },
            {"Metric": "Net Margin", "Value": format_percent(fundamental_source["net_margin"])},
            {"Metric": "Debt / Equity", "Value": format_number(fundamental_source["debt_to_equity"])},
        ]
    )
    st.dataframe(fundamental_snapshot, hide_index=True, use_container_width=True)

    if not sentiment.empty:
        ticker_sentiment = sentiment[sentiment["ticker"] == ticker]
        if not ticker_sentiment.empty:
            sentiment_row = ticker_sentiment.iloc[0]
            st.subheader("Latest News Mood")
            st.metric("Sentiment Score", f"{sentiment_row['sentiment_score']:.2f}")
            st.caption(str(sentiment_row["latest_headline"]))

st.subheader("Model Comparison")
st.dataframe(
    metrics[
        [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "strategy_return_pct",
            "sharpe",
            "profit_factor",
            "max_drawdown_pct",
            "r2",
        ]
    ].style.format(
        {
            "accuracy": "{:.2%}",
            "precision": "{:.2%}",
            "recall": "{:.2%}",
            "f1": "{:.2%}",
            "strategy_return_pct": "{:.2f}%",
            "sharpe": "{:.2f}",
            "profit_factor": "{:.2f}",
            "max_drawdown_pct": "{:.2f}%",
            "r2": "{:.4f}",
        },
        na_rep="classification only",
    ),
    use_container_width=True,
)

st.subheader("Latest Signals")
latest_signals = (
    model_predictions.sort_values("date")
    .groupby("ticker", as_index=False)
    .tail(1)
    .sort_values("signal_score", ascending=False)
)
signal_columns = [
    "date",
    "ticker",
    "Close",
    "signal_score",
    "pred_direction",
    "future_return",
    "total_revenue",
    "net_income",
    "revenue_growth_yoy",
    "earnings_growth_yoy",
    "debt_to_equity",
]
st.dataframe(
    latest_signals[signal_columns].rename(
        columns={"signal_score": "model_score", "future_return": "actual_future_return"}
    ),
    use_container_width=True,
)

if not sentiment.empty:
    st.subheader("Latest Sentiment")
    st.dataframe(sentiment, use_container_width=True)
