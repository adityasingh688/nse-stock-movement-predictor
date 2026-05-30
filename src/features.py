import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, StochasticOscillator, ROCIndicator
from ta.trend import MACD, EMAIndicator, SMAIndicator, ADXIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator


def add_indicators_for_ticker(df: pd.DataFrame, market_returns: pd.Series) -> pd.DataFrame:
    df = df.sort_values("date").copy()
    indexed = df.set_index("date")

    indexed["rsi"] = RSIIndicator(indexed["Close"]).rsi()

    macd = MACD(indexed["Close"])
    indexed["macd"] = macd.macd()
    indexed["macd_signal"] = macd.macd_signal()

    indexed["ema_20"] = EMAIndicator(indexed["Close"], 20).ema_indicator()
    indexed["ema_50"] = EMAIndicator(indexed["Close"], 50).ema_indicator()
    indexed["sma_20"] = SMAIndicator(indexed["Close"], 20).sma_indicator()
    indexed["sma_50"] = SMAIndicator(indexed["Close"], 50).sma_indicator()

    bb = BollingerBands(indexed["Close"])
    indexed["bb_width"] = bb.bollinger_hband() - bb.bollinger_lband()

    stoch = StochasticOscillator(indexed["High"], indexed["Low"], indexed["Close"])
    indexed["stoch_k"] = stoch.stoch()
    indexed["stoch_d"] = stoch.stoch_signal()

    indexed["atr"] = AverageTrueRange(indexed["High"], indexed["Low"], indexed["Close"]).average_true_range()
    indexed["adx"] = ADXIndicator(indexed["High"], indexed["Low"], indexed["Close"]).adx()
    indexed["obv"] = OnBalanceVolumeIndicator(indexed["Close"], indexed["Volume"]).on_balance_volume()
    indexed["roc"] = ROCIndicator(indexed["Close"]).roc()

    indexed["momentum_10"] = indexed["Close"] - indexed["Close"].shift(10)
    indexed["return_1"] = indexed["Close"].pct_change()
    indexed["return_5"] = indexed["Close"].pct_change(5)
    indexed["volatility_5"] = indexed["return_1"].rolling(5).std()
    indexed["price_change"] = indexed["Close"].pct_change()
    indexed["volume_change"] = indexed["Volume"].pct_change()

    indexed["market_return"] = market_returns.reindex(indexed.index)
    indexed["relative_strength"] = indexed["return_1"] - indexed["market_return"]

    indexed["ema_spread"] = indexed["ema_20"] - indexed["ema_50"]
    indexed["trend_strength"] = indexed["ema_spread"] / indexed["Close"]
    indexed["volatility_regime"] = indexed["volatility_5"] / indexed["Close"]

    indexed["close_lag_1"] = indexed["Close"].shift(1)
    indexed["close_lag_3"] = indexed["Close"].shift(3)
    indexed["close_lag_5"] = indexed["Close"].shift(5)
    indexed["volume_lag_1"] = indexed["Volume"].shift(1)
    indexed["volume_lag_3"] = indexed["Volume"].shift(3)

    indexed["high_low_spread"] = (indexed["High"] - indexed["Low"]) / indexed["Close"]
    indexed["open_close_spread"] = (indexed["Close"] - indexed["Open"]) / indexed["Open"]
    indexed["rolling_mean_5"] = indexed["Close"].rolling(5).mean()
    indexed["rolling_std_5"] = indexed["Close"].rolling(5).std()
    indexed["rolling_mean_10"] = indexed["Close"].rolling(10).mean()
    indexed["rolling_std_10"] = indexed["Close"].rolling(10).std()

    indexed = indexed.replace([np.inf, -np.inf], np.nan)
    return indexed.reset_index()


def build_features(prices: pd.DataFrame, market_returns: pd.Series) -> pd.DataFrame:
    frames = [
        add_indicators_for_ticker(group, market_returns)
        for _, group in prices.groupby("ticker", sort=False)
    ]
    return pd.concat(frames, ignore_index=True).sort_values(["date", "ticker"])
