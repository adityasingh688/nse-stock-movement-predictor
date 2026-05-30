import pandas as pd


def build_daily_strategy_returns(
    predictions: pd.DataFrame,
    threshold: float,
    top_n: int,
    transaction_cost_bps: float,
    score_column: str = "pred_return",
) -> pd.Series:
    df = predictions.sort_values(["ticker", "date"]).copy()
    df["daily_return"] = df.groupby("ticker")["Close"].pct_change()
    df["selected"] = df[score_column] > threshold
    df["rank"] = df.groupby("date")[score_column].rank(method="first", ascending=False)
    df["signal"] = ((df["selected"]) & (df["rank"] <= top_n)).astype(float)
    df["signal"] = df.groupby("ticker")["signal"].shift(1).fillna(0)

    df["turnover"] = df.groupby("ticker")["signal"].diff().abs().fillna(df["signal"])
    cost = transaction_cost_bps / 10_000
    df["strategy_return"] = df["signal"] * df["daily_return"] - df["turnover"] * cost

    return df.groupby("date")["strategy_return"].mean().fillna(0)
