"""Real-time and historical stock market data integration powered by yfinance."""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from typing import Any

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# Valid ticker pattern: e.g. AAPL, RELIANCE.NS, ^NSEI, BRK-B
TICKER_PATTERN = re.compile(r"^[\^A-Z0-9][A-Z0-9.\-]{0,18}$")

PERIOD_OPTIONS: dict[str, str] = {
    "1mo": "1 Month",
    "3mo": "3 Months",
    "6mo": "6 Months",
    "1y": "1 Year",
    "2y": "2 Years",
    "5y": "5 Years",
}

POPULAR_TICKERS: list[dict[str, str]] = [
    # Indian Market
    {"symbol": "RELIANCE.NS", "name": "Reliance Industries Ltd.", "market": "India (NSE)"},
    {"symbol": "TCS.NS", "name": "Tata Consultancy Services", "market": "India (NSE)"},
    {"symbol": "INFY.NS", "name": "Infosys Limited", "market": "India (NSE)"},
    {"symbol": "HDFCBANK.NS", "name": "HDFC Bank Limited", "market": "India (NSE)"},
    {"symbol": "ICICIBANK.NS", "name": "ICICI Bank Limited", "market": "India (NSE)"},
    # US Market
    {"symbol": "AAPL", "name": "Apple Inc.", "market": "US (NASDAQ)"},
    {"symbol": "TSLA", "name": "Tesla, Inc.", "market": "US (NASDAQ)"},
    {"symbol": "MSFT", "name": "Microsoft Corporation", "market": "US (NASDAQ)"},
    {"symbol": "GOOGL", "name": "Alphabet Inc.", "market": "US (NASDAQ)"},
    {"symbol": "AMZN", "name": "Amazon.com, Inc.", "market": "US (NASDAQ)"},
    # Market Indices
    {"symbol": "^NSEI", "name": "NIFTY 50 Index", "market": "Index (India)"},
    {"symbol": "^BSESN", "name": "S&P BSE SENSEX", "market": "Index (India)"},
    {"symbol": "^GSPC", "name": "S&P 500 Index", "market": "Index (US)"},
    {"symbol": "^IXIC", "name": "NASDAQ Composite", "market": "Index (US)"},
]

# Short-lived in-memory TTL cache to avoid redundant API hits during navigation
_CACHE_TTL_SECONDS = 300
_cache_lock = threading.Lock()
_history_cache: dict[tuple[str, str], tuple[float, pd.DataFrame, dict[str, Any]]] = {}


class StockDataError(RuntimeError):
    """Raised when ticker validation or yfinance data fetching fails."""


def normalize_ticker(symbol: str) -> str:
    """Validate and normalize a ticker symbol."""
    if not symbol or not isinstance(symbol, str):
        raise StockDataError("Please enter a valid stock ticker symbol.")
    cleaned = symbol.strip().upper()
    if not TICKER_PATTERN.match(cleaned):
        raise StockDataError(
            f"Invalid ticker symbol '{symbol}'. Use formats like AAPL, RELIANCE.NS, or ^NSEI."
        )
    return cleaned


def validate_period(period: str | None, default: str = "1y") -> str:
    """Validate the historical data period parameter."""
    if not period:
        return default
    cleaned = period.strip().lower()
    if cleaned not in PERIOD_OPTIONS:
        raise StockDataError(
            f"Unsupported period '{period}'. Choose from: {', '.join(PERIOD_OPTIONS.keys())}."
        )
    return cleaned


def search_popular_tickers(query: str) -> list[dict[str, str]]:
    """Filter the curated ticker directory by symbol, name, or market."""
    if not query or not query.strip():
        return POPULAR_TICKERS
    q = query.strip().lower()
    matches = [
        item
        for item in POPULAR_TICKERS
        if q in item["symbol"].lower()
        or q in item["name"].lower()
        or q in item["market"].lower()
    ]
    return matches


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        num = float(val)
        return default if (math.isnan(num) or math.isinf(num)) else num
    except (TypeError, ValueError):
        return default


def _currency_symbol(code: str | None) -> str:
    mapping = {
        "USD": "$",
        "INR": "₹",
        "EUR": "€",
        "GBP": "£",
        "JPY": "¥",
    }
    return mapping.get((code or "USD").upper(), f"{(code or '').upper()} ")


def _extract_metadata(ticker_obj: yf.Ticker, symbol: str, df: pd.DataFrame) -> dict[str, Any]:
    """Safely extract real ticker metadata without fabricating values."""
    full_info: dict[str, Any] = {}
    try:
        raw = ticker_obj.info
        if isinstance(raw, dict):
            full_info = raw
    except Exception as exc:
        logger.debug("Could not fetch full info for %s: %s", symbol, exc)

    company_name = (
        full_info.get("longName")
        or full_info.get("shortName")
        or next((p["name"] for p in POPULAR_TICKERS if p["symbol"] == symbol), None)
        or symbol
    )
    exchange = full_info.get("exchange") or "N/A"
    currency = full_info.get("currency")
    if not currency:
        if symbol.endswith(".NS") or symbol.endswith(".BO") or symbol in {"^NSEI", "^BSESN"}:
            currency = "INR"
        else:
            currency = "USD"

    latest_row = df.iloc[-1]
    prev_row = df.iloc[-2] if len(df) >= 2 else df.iloc[-1]
    latest_close = round(_safe_float(latest_row["Close"]), 2)
    prev_close = _safe_float(prev_row["Close"], latest_close)
    day_change = latest_close - prev_close
    day_change_pct = (day_change / prev_close * 100.0) if prev_close > 0 else 0.0
    latest_date = str(df.index[-1])[:10]

    return {
        "ticker_symbol": symbol,
        "company_name": str(company_name),
        "exchange": str(exchange),
        "currency": str(currency),
        "currency_symbol": _currency_symbol(currency),
        "sector": full_info.get("sector") or None,
        "industry": full_info.get("industry") or None,
        "latest_date": latest_date,
        "latest_close": latest_close,
        "latest_open": round(_safe_float(latest_row["Open"]), 2),
        "latest_high": round(_safe_float(latest_row["High"]), 2),
        "latest_low": round(_safe_float(latest_row["Low"]), 2),
        "latest_volume": int(_safe_float(latest_row["Volume"])),
        "day_change": round(day_change, 2),
        "day_change_percent": round(day_change_pct, 2),
        "total_records": int(len(df)),
    }


def _normalize_ohlcv_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean and normalize a yfinance OHLCV DataFrame."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return pd.DataFrame()

    df = df[required].copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.sort_index(inplace=True)
    df = df[~df.index.duplicated(keep="last")]

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.dropna(subset=["Close"], inplace=True)
    df[["Open", "High", "Low"]] = df[["Open", "High", "Low"]].ffill().bfill()
    df["Volume"] = df["Volume"].fillna(0).clip(lower=0)
    return df


def fetch_stock_history(
    symbol: str,
    period: str = "1y",
    *,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch historical OHLCV data and metadata from yfinance.

    Never fabricates stock prices; raises StockDataError on invalid symbols or API failure.
    """
    ticker = normalize_ticker(symbol)
    valid_period = validate_period(period, default="1y")
    cache_key = (ticker, valid_period)

    if use_cache:
        with _cache_lock:
            entry = _history_cache.get(cache_key)
            if entry and (time.time() - entry[0]) < _CACHE_TTL_SECONDS:
                return entry[1].copy(), dict(entry[2])

    try:
        ticker_obj = yf.Ticker(ticker)
        # Use split- and dividend-adjusted OHLCV prices so corporate actions
        # do not introduce artificial cliffs into training or evaluation.
        raw_df = ticker_obj.history(period=valid_period, interval="1d", auto_adjust=True)
    except Exception as exc:
        logger.warning("yfinance API error for %s (%s): %s", ticker, valid_period, exc)
        raise StockDataError(
            f"Unable to reach market data provider for '{ticker}'. Please check your connection and try again."
        ) from exc

    df = _normalize_ohlcv_dataframe(raw_df)
    if df.empty:
        raise StockDataError(
            f"No historical market data found for ticker '{ticker}'. "
            "Verify the symbol (e.g., AAPL, MSFT, RELIANCE.NS, TCS.NS, ^NSEI)."
        )

    metadata = _extract_metadata(ticker_obj, ticker, df)
    metadata["period"] = valid_period
    metadata["period_label"] = PERIOD_OPTIONS[valid_period]
    metadata["price_adjusted"] = True

    with _cache_lock:
        _history_cache[cache_key] = (time.time(), df.copy(), dict(metadata))

    return df, metadata


def dataframe_to_chart_payload(df: pd.DataFrame, max_points: int = 400) -> dict[str, list[Any]]:
    """Convert an OHLCV DataFrame into a JSON-serializable Chart.js payload."""
    if df.empty:
        return {"dates": [], "open": [], "high": [], "low": [], "close": [], "volume": []}

    sampled = df
    if len(df) > max_points:
        step = max(1, math.ceil(len(df) / max_points))
        sampled = pd.concat([df.iloc[::step], df.iloc[[-1]]])
        sampled = sampled[~sampled.index.duplicated(keep="last")]

    return {
        "dates": [d.strftime("%Y-%m-%d") for d in sampled.index],
        "open": [round(_safe_float(v), 2) for v in sampled["Open"]],
        "high": [round(_safe_float(v), 2) for v in sampled["High"]],
        "low": [round(_safe_float(v), 2) for v in sampled["Low"]],
        "close": [round(_safe_float(v), 2) for v in sampled["Close"]],
        "volume": [int(_safe_float(v)) for v in sampled["Volume"]],
    }
