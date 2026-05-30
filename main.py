import argparse

from src.config import load_settings
from src.config import LATEST_FUNDAMENTALS_PATH, SENTIMENT_PATH
from src.fundamentals import fetch_latest_fundamentals
from src.sentiment import fetch_latest_sentiment
from src.train import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="NSE stock movement prediction project")
    parser.add_argument(
        "command", choices=["train", "sentiment", "fundamentals"], help="Command to run"
    )
    args = parser.parse_args()

    settings = load_settings()

    if args.command == "train":
        metrics, _ = run_training(settings)
        print("\nTraining complete.")
        print(metrics.round(4).sort_values("strategy_return_pct", ascending=False).to_string(index=False))

    if args.command == "sentiment":
        sentiment = fetch_latest_sentiment(settings["tickers"])
        SENTIMENT_PATH.parent.mkdir(parents=True, exist_ok=True)
        sentiment.to_csv(SENTIMENT_PATH, index=False)
        print("\nLatest sentiment refreshed.")
        print(sentiment[["ticker", "news_count", "sentiment_score"]].round(4).to_string(index=False))

    if args.command == "fundamentals":
        fundamentals = fetch_latest_fundamentals(
            settings["tickers"], provider=settings.get("market_data_provider", "yfinance")
        )
        LATEST_FUNDAMENTALS_PATH.parent.mkdir(parents=True, exist_ok=True)
        fundamentals.to_csv(LATEST_FUNDAMENTALS_PATH, index=False)
        print("\nLatest fundamentals refreshed.")
        print(
            fundamentals[
                ["ticker", "total_revenue", "net_income", "net_margin", "debt_to_equity"]
            ].round(4).to_string(index=False)
        )


if __name__ == "__main__":
    main()
