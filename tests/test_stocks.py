"""Tests for stock ticker validation, OHLCV cleaning, analytics, and invalid symbol handling."""

from __future__ import annotations

import pandas as pd
import pytest

from services.analytics import compute_historical_stats
from services.stock_data import (
    StockDataError,
    _normalize_ohlcv_dataframe,
    dataframe_to_chart_payload,
    normalize_ticker,
    search_popular_tickers,
    validate_period,
)


def test_normalize_ticker_valid_and_invalid():
    assert normalize_ticker("aapl") == "AAPL"
    assert normalize_ticker(" reliance.ns ") == "RELIANCE.NS"
    assert normalize_ticker("^nsei") == "^NSEI"

    for bad in ("", "   ", "AAPL; DROP TABLE", "bad ticker!", "$bad"):
        with pytest.raises(StockDataError):
            normalize_ticker(bad)


def test_validate_period():
    assert validate_period("6mo") == "6mo"
    assert validate_period("5Y") == "5y"
    with pytest.raises(StockDataError):
        validate_period("100y")


def test_search_popular_tickers():
    india = search_popular_tickers("RELIANCE")
    assert any(item["symbol"] == "RELIANCE.NS" for item in india)
    indices = search_popular_tickers("NIFTY")
    assert any(item["symbol"] == "^NSEI" for item in indices)


def test_normalize_ohlcv_and_stats(sample_ohlcv_df):
    dirty = sample_ohlcv_df.copy()
    dirty.iloc[5, dirty.columns.get_loc("Open")] = float("nan")
    dirty.iloc[10, dirty.columns.get_loc("Close")] = float("nan")

    clean = _normalize_ohlcv_dataframe(dirty)
    assert not clean.empty
    assert clean.isna().sum().sum() == 0

    stats = compute_historical_stats(clean)
    assert stats["total_records"] == len(clean)
    assert stats["max_close"] >= stats["avg_close"] >= stats["min_close"]
    assert stats["annualized_volatility_percent"] > 0

    chart = dataframe_to_chart_payload(clean, max_points=50)
    assert len(chart["dates"]) == len(chart["close"])
    assert len(chart["dates"]) <= 51


def test_empty_dataframe_returns_empty():
    assert _normalize_ohlcv_dataframe(pd.DataFrame()).empty
