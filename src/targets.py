import numpy as np
import pandas as pd


def add_targets(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    frames = []
    for _, group in df.groupby("ticker", sort=False):
        group = group.sort_values("date").copy()
        group["future_close"] = group["Close"].shift(-horizon)
        group["future_return"] = np.log(group["future_close"] / group["Close"])
        group["target"] = (group["future_return"] > 0).astype(int)
        frames.append(group)

    return pd.concat(frames, ignore_index=True).dropna()
