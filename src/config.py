from pathlib import Path

import yaml


ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config" / "settings.yaml"
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = DATA_DIR / "results"
REGRESSOR_MODEL_PATH = RESULTS_DIR / "xgb_regressor.joblib"
CLASSIFIER_MODEL_PATH = RESULTS_DIR / "xgb_classifier.joblib"
PREDICTIONS_PATH = RESULTS_DIR / "predictions.csv"
METRICS_PATH = RESULTS_DIR / "metrics.csv"
EQUITY_CURVE_PATH = RESULTS_DIR / "equity_curve.csv"
SENTIMENT_PATH = RESULTS_DIR / "latest_sentiment.csv"
LATEST_FUNDAMENTALS_PATH = RESULTS_DIR / "latest_fundamentals.csv"


def load_settings(path: Path = CONFIG_PATH) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)
