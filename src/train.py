import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.backtest import build_daily_strategy_returns
from src.config import (
    CLASSIFIER_MODEL_PATH,
    EQUITY_CURVE_PATH,
    LATEST_FUNDAMENTALS_PATH,
    METRICS_PATH,
    PREDICTIONS_PATH,
    REGRESSOR_MODEL_PATH,
    RESULTS_DIR,
    SENTIMENT_PATH,
)
from src.data_loader import download_market_returns, load_universe
from src.features import build_features
from src.fundamentals import add_fundamental_features, fetch_latest_fundamentals
from src.metrics import summarize_predictions
from src.models import build_xgb_classifier, build_xgb_regressor
from src.sentiment import fetch_latest_sentiment
from src.targets import add_targets


def run_training(settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    provider = settings.get("market_data_provider", "yfinance")

    market_returns = download_market_returns(
        settings["benchmark"], settings["start_date"], settings["end_date"], provider=provider
    )
    prices = load_universe(
        settings["tickers"], settings["start_date"], settings["end_date"], provider=provider
    )
    featured = build_features(prices, market_returns)
    featured = add_fundamental_features(
        featured,
        tickers=settings["tickers"],
        reporting_lag_days=settings["fundamental_reporting_lag_days"],
        provider=provider,
    )
    data = add_targets(featured, settings["horizon"])

    years = sorted(data["date"].dt.year.unique())
    if len(years) < 4:
        raise ValueError("Need at least four years of data for walk-forward validation.")

    all_predictions = []
    feature_names = settings["features"]

    for index in range(3, len(years)):
        train_years = years[:index]
        test_year = years[index]

        train = data[data["date"].dt.year.isin(train_years)].copy()
        test = data[data["date"].dt.year == test_year].copy()

        lower = train["future_return"].quantile(0.01)
        upper = train["future_return"].quantile(0.99)
        train = train[(train["future_return"] >= lower) & (train["future_return"] <= upper)]

        scaler = StandardScaler()
        x_train = scaler.fit_transform(train[feature_names])
        x_test = scaler.transform(test[feature_names])

        regressor = build_xgb_regressor()
        regressor.fit(x_train, train["future_return"])

        reg_predictions = test.copy()
        reg_predictions["model"] = "XGBoost Regressor"
        reg_predictions["pred_return"] = regressor.predict(x_test)
        reg_predictions["pred_direction"] = (reg_predictions["pred_return"] > 0).astype(int)
        reg_predictions["signal_score"] = reg_predictions["pred_return"]
        reg_predictions["test_year"] = test_year
        all_predictions.append(reg_predictions)

        classifier = build_xgb_classifier()
        classifier.fit(x_train, train["target"])

        cls_predictions = test.copy()
        cls_predictions["model"] = "XGBoost Classifier"
        cls_predictions["pred_probability"] = classifier.predict_proba(x_test)[:, 1]
        cls_predictions["pred_direction"] = (cls_predictions["pred_probability"] >= 0.5).astype(int)
        cls_predictions["pred_return"] = cls_predictions["pred_probability"] - 0.5
        cls_predictions["signal_score"] = cls_predictions["pred_probability"]
        cls_predictions["test_year"] = test_year
        all_predictions.append(cls_predictions)

    predictions = pd.concat(all_predictions, ignore_index=True)
    metric_rows = []
    equity_frames = []

    for model_name, model_predictions in predictions.groupby("model", sort=False):
        threshold = settings["prediction_threshold"]
        score_column = "signal_score"
        if model_name == "XGBoost Classifier":
            threshold = 0.5

        daily_returns = build_daily_strategy_returns(
            model_predictions,
            threshold=threshold,
            top_n=settings["top_n"],
            transaction_cost_bps=settings["transaction_cost_bps"],
            score_column=score_column,
        )
        metric_rows.append(
            summarize_predictions(
                model_predictions,
                daily_returns,
                model_name=model_name,
                score_column=score_column,
                include_regression_metrics=model_name == "XGBoost Regressor",
            )
        )
        equity_frames.append(
            pd.DataFrame(
                {
                    "date": daily_returns.index,
                    "strategy_return": daily_returns.values,
                    "model": model_name,
                }
            )
        )

    metrics = pd.DataFrame(metric_rows)

    final_scaler = StandardScaler()
    final_x = final_scaler.fit_transform(data[feature_names])
    final_regressor = build_xgb_regressor()
    final_regressor.fit(final_x, data["future_return"])

    final_classifier = build_xgb_classifier()
    final_classifier.fit(final_x, data["target"])

    joblib.dump(
        {"model": final_regressor, "scaler": final_scaler, "features": feature_names},
        REGRESSOR_MODEL_PATH,
    )
    joblib.dump(
        {"model": final_classifier, "scaler": final_scaler, "features": feature_names},
        CLASSIFIER_MODEL_PATH,
    )
    predictions.to_csv(PREDICTIONS_PATH, index=False)
    metrics.to_csv(METRICS_PATH, index=False)
    pd.concat(equity_frames, ignore_index=True).to_csv(EQUITY_CURVE_PATH, index=False)

    try:
        fetch_latest_sentiment(settings["tickers"]).to_csv(SENTIMENT_PATH, index=False)
    except Exception:
        pass

    try:
        fetch_latest_fundamentals(settings["tickers"], provider=provider).to_csv(
            LATEST_FUNDAMENTALS_PATH, index=False
        )
    except Exception:
        pass

    return metrics, predictions
