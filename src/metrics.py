import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def max_drawdown(equity_curve: pd.Series) -> float:
    running_max = equity_curve.cummax()
    drawdown = equity_curve / running_max - 1
    return float(drawdown.min())


def sharpe_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    returns = returns.dropna()
    if returns.std() == 0 or returns.empty:
        return 0.0
    return float(np.sqrt(periods_per_year) * returns.mean() / returns.std())


def profit_factor(returns: pd.Series) -> float:
    gains = returns[returns > 0].sum()
    losses = returns[returns < 0].sum()
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return float(gains / abs(losses))


def summarize_predictions(
    predictions: pd.DataFrame,
    daily_returns: pd.Series,
    model_name: str,
    score_column: str = "pred_return",
    include_regression_metrics: bool = True,
) -> dict:
    actual_direction = (predictions["future_return"] > 0).astype(int)
    predicted_direction = predictions["pred_direction"].astype(int)
    equity_curve = (1 + daily_returns.fillna(0)).cumprod()

    mse = mean_squared_error(predictions["future_return"], predictions["pred_return"])
    total_return = equity_curve.iloc[-1] - 1 if not equity_curve.empty else 0

    return {
        "model": model_name,
        "accuracy": accuracy_score(actual_direction, predicted_direction),
        "precision": precision_score(actual_direction, predicted_direction, zero_division=0),
        "recall": recall_score(actual_direction, predicted_direction, zero_division=0),
        "f1": f1_score(actual_direction, predicted_direction, zero_division=0),
        "mse": mse if include_regression_metrics else np.nan,
        "rmse": float(np.sqrt(mse)) if include_regression_metrics else np.nan,
        "mae": (
            mean_absolute_error(predictions["future_return"], predictions["pred_return"])
            if include_regression_metrics
            else np.nan
        ),
        "r2": (
            r2_score(predictions["future_return"], predictions["pred_return"])
            if include_regression_metrics
            else np.nan
        ),
        "strategy_return_pct": float(total_return * 100),
        "sharpe": sharpe_ratio(daily_returns),
        "profit_factor": profit_factor(daily_returns),
        "max_drawdown_pct": max_drawdown(equity_curve) * 100 if not equity_curve.empty else 0,
        "average_daily_return": float(daily_returns.mean()),
        "daily_volatility": float(daily_returns.std()),
        "average_score": float(predictions[score_column].mean()),
    }
