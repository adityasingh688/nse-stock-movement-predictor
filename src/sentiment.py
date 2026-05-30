from __future__ import annotations

import pandas as pd
import yfinance as yf


POSITIVE_WORDS = {
    "beat",
    "beats",
    "bullish",
    "buy",
    "gain",
    "gains",
    "growth",
    "higher",
    "improve",
    "improves",
    "positive",
    "profit",
    "rally",
    "record",
    "strong",
    "surge",
    "up",
    "upgrade",
}

NEGATIVE_WORDS = {
    "bearish",
    "cut",
    "decline",
    "declines",
    "downgrade",
    "drop",
    "falls",
    "fraud",
    "loss",
    "lower",
    "miss",
    "negative",
    "probe",
    "risk",
    "sell",
    "slump",
    "weak",
}


def score_text(text: str) -> float:
    words = [word.strip(".,:;!?()[]{}\"'").lower() for word in text.split()]
    if not words:
        return 0.0

    positive = sum(word in POSITIVE_WORDS for word in words)
    negative = sum(word in NEGATIVE_WORDS for word in words)
    scored_words = positive + negative
    if scored_words == 0:
        return 0.0

    return (positive - negative) / scored_words


def _extract_title(item: dict) -> str:
    if "title" in item:
        return item.get("title") or ""

    content = item.get("content") or {}
    return content.get("title") or content.get("summary") or ""


def fetch_latest_sentiment(tickers: list[str]) -> pd.DataFrame:
    rows = []
    for ticker in tickers:
        try:
            news_items = yf.Ticker(ticker).news or []
        except Exception:
            news_items = []

        titles = [_extract_title(item) for item in news_items]
        titles = [title for title in titles if title]
        scores = [score_text(title) for title in titles]

        rows.append(
            {
                "ticker": ticker,
                "news_count": len(titles),
                "sentiment_score": sum(scores) / len(scores) if scores else 0.0,
                "positive_news_count": sum(score > 0 for score in scores),
                "negative_news_count": sum(score < 0 for score in scores),
                "latest_headline": titles[0] if titles else "No recent Yahoo Finance headline found",
            }
        )

    return pd.DataFrame(rows)
