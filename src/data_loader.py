import os

import pandas as pd
import requests
import yfinance as yf


EODHD_BASE_URL = "https://eodhd.com/api"


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def _to_eodhd_symbol(ticker: str) -> str:
    if ticker.endswith(".NS"):
        return ticker.replace(".NS", ".NSE")
    if ticker == "^NSEI":
        return "NSEI.INDX"
    return ticker


def _normalize_ohlcv_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    df = df.rename(
        columns={
            "date": "date",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "adjusted_close": "Adj Close",
            "volume": "Volume",
        }
    )
    if "Adj Close" not in df.columns:
        df["Adj Close"] = df["Close"]
    df["date"] = pd.to_datetime(df["date"])
    df["ticker"] = ticker
    return df[["date", "Open", "High", "Low", "Close", "Adj Close", "Volume", "ticker"]]


def download_price_data_eodhd(ticker: str, start: str, end: str, api_key: str) -> pd.DataFrame:
    response = requests.get(
        f"{EODHD_BASE_URL}/eod/{_to_eodhd_symbol(ticker)}",
        params={"from": start, "to": end, "period": "d", "api_token": api_key, "fmt": "json"},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    if not payload or isinstance(payload, dict):
        return pd.DataFrame()
    return _normalize_ohlcv_columns(pd.DataFrame(payload), ticker)


def download_price_data_yfinance(ticker: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    df = _flatten_columns(df)
    df = df.rename_axis("date").reset_index()
    df["ticker"] = ticker
    return df


def download_price_data(
    ticker: str, start: str, end: str, provider: str = "yfinance"
) -> pd.DataFrame:
    api_key = os.getenv("EODHD_API_KEY")
    if provider == "eodhd" and api_key:
        try:
            return download_price_data_eodhd(ticker, start, end, api_key)
        except Exception:
            pass

    return download_price_data_yfinance(ticker, start, end)


def download_market_returns(
    benchmark: str, start: str, end: str, provider: str = "yfinance"
) -> pd.Series:
    market = download_price_data(benchmark, start, end, provider=provider).set_index("date")
    return market["Close"].pct_change().rename("market_return")


def load_universe(
    tickers: list[str], start: str, end: str, provider: str = "yfinance"
) -> pd.DataFrame:
    frames = []
    for ticker in tickers:
        df = download_price_data(ticker, start, end, provider=provider)
        if not df.empty:
            frames.append(df)

    if not frames:
        raise ValueError("No price data was downloaded. Check tickers, dates, and internet access.")

    return pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"])
