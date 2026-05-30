from __future__ import annotations

import os

import numpy as np
import pandas as pd
import requests
import yfinance as yf


EODHD_BASE_URL = "https://eodhd.com/api"

FUNDAMENTAL_FEATURES = [
    "total_revenue",
    "net_income",
    "revenue_growth_yoy",
    "earnings_growth_yoy",
    "debt_to_equity",
    "current_ratio",
    "net_margin",
    "operating_cashflow_to_revenue",
    "fcf_margin",
]

YF_ALIASES = {
    "total_revenue": ["Total Revenue", "Operating Revenue"],
    "net_income": ["Net Income", "Net Income Common Stockholders"],
    "total_debt": ["Total Debt", "Long Term Debt And Capital Lease Obligation"],
    "stockholders_equity": ["Stockholders Equity", "Total Equity Gross Minority Interest"],
    "current_assets": ["Current Assets", "Total Current Assets"],
    "current_liabilities": ["Current Liabilities", "Total Current Liabilities"],
    "operating_cashflow": ["Operating Cash Flow", "Total Cash From Operating Activities"],
    "capital_expenditure": ["Capital Expenditure", "Capital Expenditures"],
}


def _to_eodhd_symbol(ticker: str) -> str:
    if ticker.endswith(".NS"):
        return ticker.replace(".NS", ".NSE")
    return ticker


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator.replace([np.inf, -np.inf], np.nan) / denominator.replace(0, np.nan)


def _get_yf_statement_value(statement: pd.DataFrame, names: list[str], period) -> float:
    if statement is None or statement.empty:
        return np.nan

    normalized_index = {str(index).strip().lower(): index for index in statement.index}
    for name in names:
        key = name.strip().lower()
        if key in normalized_index and period in statement.columns:
            return statement.loc[normalized_index[key], period]

    return np.nan


def _get_eodhd_statement_value(section: dict, names: list[str], period_key: str) -> float:
    statement = section.get(period_key) or {}
    normalized = {str(key).strip().lower(): value for key, value in statement.items()}
    for name in names:
        value = normalized.get(name.strip().lower())
        if value not in (None, ""):
            return value
    return np.nan


def _finalize_fundamentals(fundamentals: pd.DataFrame) -> pd.DataFrame:
    if fundamentals.empty:
        return pd.DataFrame(columns=["date", "ticker", *FUNDAMENTAL_FEATURES])

    fundamentals = fundamentals.sort_values("date")
    numeric_columns = [
        "total_revenue",
        "net_income",
        "total_debt",
        "stockholders_equity",
        "current_assets",
        "current_liabilities",
        "operating_cashflow",
        "capital_expenditure",
    ]
    for column in numeric_columns:
        if column not in fundamentals.columns:
            fundamentals[column] = np.nan
        fundamentals[column] = pd.to_numeric(fundamentals[column], errors="coerce")

    fundamentals["revenue_growth_yoy"] = fundamentals["total_revenue"].pct_change(
        4, fill_method=None
    )
    fundamentals["earnings_growth_yoy"] = fundamentals["net_income"].pct_change(
        4, fill_method=None
    )
    fundamentals["debt_to_equity"] = _safe_divide(
        fundamentals["total_debt"], fundamentals["stockholders_equity"]
    )
    fundamentals["current_ratio"] = _safe_divide(
        fundamentals["current_assets"], fundamentals["current_liabilities"]
    )
    fundamentals["net_margin"] = _safe_divide(
        fundamentals["net_income"], fundamentals["total_revenue"]
    )
    fundamentals["free_cashflow"] = (
        fundamentals["operating_cashflow"] + fundamentals["capital_expenditure"]
    )
    fundamentals["operating_cashflow_to_revenue"] = _safe_divide(
        fundamentals["operating_cashflow"], fundamentals["total_revenue"]
    )
    fundamentals["fcf_margin"] = _safe_divide(
        fundamentals["free_cashflow"], fundamentals["total_revenue"]
    )

    fundamentals = fundamentals.replace([np.inf, -np.inf], np.nan)
    return fundamentals[["date", "ticker", *FUNDAMENTAL_FEATURES]]


def fetch_quarterly_fundamentals_eodhd(
    ticker: str, reporting_lag_days: int, api_key: str
) -> pd.DataFrame:
    response = requests.get(
        f"{EODHD_BASE_URL}/fundamentals/{_to_eodhd_symbol(ticker)}",
        params={"api_token": api_key, "fmt": "json"},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    financials = payload.get("Financials") or {}
    income = ((financials.get("Income_Statement") or {}).get("quarterly") or {})
    balance = ((financials.get("Balance_Sheet") or {}).get("quarterly") or {})
    cashflow = ((financials.get("Cash_Flow") or {}).get("quarterly") or {})
    period_keys = sorted(set(income) | set(balance) | set(cashflow))

    rows = []
    for period_key in period_keys:
        rows.append(
            {
                "date": pd.to_datetime(period_key) + pd.Timedelta(days=reporting_lag_days),
                "ticker": ticker,
                "total_revenue": _get_eodhd_statement_value(
                    income, ["totalRevenue", "total revenue"], period_key
                ),
                "net_income": _get_eodhd_statement_value(
                    income, ["netIncome", "net income"], period_key
                ),
                "total_debt": _get_eodhd_statement_value(
                    balance, ["shortLongTermDebtTotal", "totalDebt", "longTermDebt"], period_key
                ),
                "stockholders_equity": _get_eodhd_statement_value(
                    balance, ["totalStockholderEquity", "totalStockholdersEquity"], period_key
                ),
                "current_assets": _get_eodhd_statement_value(
                    balance, ["totalCurrentAssets"], period_key
                ),
                "current_liabilities": _get_eodhd_statement_value(
                    balance, ["totalCurrentLiabilities"], period_key
                ),
                "operating_cashflow": _get_eodhd_statement_value(
                    cashflow, ["totalCashFromOperatingActivities", "operatingCashFlow"], period_key
                ),
                "capital_expenditure": _get_eodhd_statement_value(
                    cashflow, ["capitalExpenditures", "capitalExpenditure"], period_key
                ),
            }
        )

    return _finalize_fundamentals(pd.DataFrame(rows))


def fetch_quarterly_fundamentals_yfinance(ticker: str, reporting_lag_days: int) -> pd.DataFrame:
    yf_ticker = yf.Ticker(ticker)
    financials = yf_ticker.quarterly_financials
    balance = yf_ticker.quarterly_balance_sheet
    cashflow = yf_ticker.quarterly_cashflow

    periods = set()
    for statement in [financials, balance, cashflow]:
        if statement is not None and not statement.empty:
            periods.update(statement.columns)

    rows = []
    for period in sorted(periods):
        rows.append(
            {
                "date": pd.to_datetime(period) + pd.Timedelta(days=reporting_lag_days),
                "ticker": ticker,
                "total_revenue": _get_yf_statement_value(
                    financials, YF_ALIASES["total_revenue"], period
                ),
                "net_income": _get_yf_statement_value(financials, YF_ALIASES["net_income"], period),
                "total_debt": _get_yf_statement_value(balance, YF_ALIASES["total_debt"], period),
                "stockholders_equity": _get_yf_statement_value(
                    balance, YF_ALIASES["stockholders_equity"], period
                ),
                "current_assets": _get_yf_statement_value(
                    balance, YF_ALIASES["current_assets"], period
                ),
                "current_liabilities": _get_yf_statement_value(
                    balance, YF_ALIASES["current_liabilities"], period
                ),
                "operating_cashflow": _get_yf_statement_value(
                    cashflow, YF_ALIASES["operating_cashflow"], period
                ),
                "capital_expenditure": _get_yf_statement_value(
                    cashflow, YF_ALIASES["capital_expenditure"], period
                ),
            }
        )

    return _finalize_fundamentals(pd.DataFrame(rows))


def fetch_quarterly_fundamentals(
    ticker: str, reporting_lag_days: int, provider: str = "yfinance"
) -> pd.DataFrame:
    api_key = os.getenv("EODHD_API_KEY")
    if provider == "eodhd" and api_key:
        try:
            return fetch_quarterly_fundamentals_eodhd(ticker, reporting_lag_days, api_key)
        except Exception:
            pass

    return fetch_quarterly_fundamentals_yfinance(ticker, reporting_lag_days)


def add_fundamental_features(
    data: pd.DataFrame,
    tickers: list[str],
    reporting_lag_days: int,
    provider: str = "yfinance",
) -> pd.DataFrame:
    frames = []
    for ticker in tickers:
        fundamentals = fetch_quarterly_fundamentals(ticker, reporting_lag_days, provider=provider)
        group = data[data["ticker"] == ticker].sort_values("date").copy()

        if fundamentals.empty:
            for feature in FUNDAMENTAL_FEATURES:
                group[feature] = np.nan
            frames.append(group)
            continue

        merged = pd.merge_asof(
            group,
            fundamentals.drop(columns=["ticker"]),
            on="date",
            direction="backward",
        )
        merged["ticker"] = ticker
        frames.append(merged)

    result = pd.concat(frames, ignore_index=True)
    for feature in FUNDAMENTAL_FEATURES:
        if result[feature].notna().any():
            by_ticker = result.groupby("ticker")[feature].transform("median")
            result[feature] = result[feature].fillna(by_ticker)
        result[feature] = result[feature].fillna(0)

    return result


def fetch_latest_fundamentals(tickers: list[str], provider: str = "yfinance") -> pd.DataFrame:
    rows = []
    for ticker in tickers:
        fundamentals = fetch_quarterly_fundamentals(ticker, reporting_lag_days=0, provider=provider)
        if fundamentals.empty:
            row = {"ticker": ticker}
            row.update({feature: np.nan for feature in FUNDAMENTAL_FEATURES})
            rows.append(row)
            continue

        latest = fundamentals.sort_values("date").tail(1).iloc[0].to_dict()
        latest["ticker"] = ticker
        rows.append(latest)

    return pd.DataFrame(rows)
