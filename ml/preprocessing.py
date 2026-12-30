"""Leak-free time-series preprocessing for LSTM stock price forecasting.

Supports:
- ``log_return`` (recommended default): Stationary log returns scaled with
  ``StandardScaler`` fit strictly on the training split, avoiding distribution
  shift and systematic level bias when stocks exit historical price ranges.
- ``raw_price`` (legacy comparison mode): Raw closing prices scaled with
  ``MinMaxScaler`` fit strictly on the training split.

Always uses a strict 3-way chronological split:
    Train (70%) -> Validation (15%) -> Unseen Test (15%)
Validation is used exclusively for early stopping, LR scheduling, and best
checkpoint selection. The Test set is never touched during training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


class PreprocessingError(ValueError):
    """Raised when the dataset is insufficient or invalid for LSTM training."""


@dataclass
class PreparedSeries:
    """Container for strictly chronological, leak-free LSTM datasets."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray

    val_dates: list[str]
    val_actuals: np.ndarray
    val_prev_close: np.ndarray

    test_dates: list[str]
    test_actuals: np.ndarray
    test_prev_close: np.ndarray

    all_dates: list[str]
    all_closes: np.ndarray
    feature_names: list[str]
    scaler: Any
    target_scaler: Any

    lookback: int
    train_end: int
    val_end: int
    split_index: int  # alias for test start index (for compatibility)
    train_size: int
    val_size: int
    test_size: int

    last_close_history: np.ndarray
    last_return_history: np.ndarray
    feature_mode: str
    target_mode: str


def _clean_close_series(df: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    if df is None or df.empty:
        raise PreprocessingError("Historical dataset is empty.")
    if "Close" not in df.columns:
        raise PreprocessingError("Dataset is missing the required 'Close' column.")

    work = df[["Close"]].copy()
    work.index = pd.to_datetime(work.index)
    if work.index.tz is not None:
        work.index = work.index.tz_localize(None)
    work.sort_index(inplace=True)
    work = work[~work.index.duplicated(keep="last")]
    work["Close"] = pd.to_numeric(work["Close"], errors="coerce")
    work["Close"] = work["Close"].ffill().bfill()
    work.dropna(subset=["Close"], inplace=True)

    closes = work["Close"].to_numpy(dtype=np.float64)
    if np.any(closes <= 0):
        raise PreprocessingError("Closing prices must be strictly positive for log-return modeling.")
    dates = [d.strftime("%Y-%m-%d") for d in work.index]
    return dates, closes


def _build_return_features(log_returns: np.ndarray, feature_mode: str) -> tuple[np.ndarray, list[str]]:
    if feature_mode in {"ret_tech", "close_sma"}:
        s = pd.Series(log_returns, dtype=np.float64)
        ma5 = s.rolling(window=5, min_periods=1).mean().to_numpy()
        ma20 = s.rolling(window=20, min_periods=1).mean().to_numpy()
        vol5 = s.rolling(window=5, min_periods=1).std(ddof=0).fillna(0.0).to_numpy()
        return np.column_stack([log_returns, ma5, ma20, vol5]), [
            "LogReturn",
            "Ret_SMA5",
            "Ret_SMA20",
            "Ret_Vol5",
        ]
    return log_returns.reshape(-1, 1), ["LogReturn"]


def _build_raw_features(closes: np.ndarray, feature_mode: str) -> tuple[np.ndarray, list[str]]:
    if feature_mode in {"ret_tech", "close_sma"}:
        s = pd.Series(closes, dtype=np.float64)
        sma5 = s.rolling(window=5, min_periods=1).mean().to_numpy()
        sma20 = s.rolling(window=20, min_periods=1).mean().to_numpy()
        return np.column_stack([closes, sma5, sma20]), ["Close", "SMA_5", "SMA_20"]
    return closes.reshape(-1, 1), ["Close"]


def prepare_time_series(
    df: pd.DataFrame,
    *,
    lookback: int = 60,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    feature_mode: str = "ret_tech",
    target_mode: str = "log_return",
) -> PreparedSeries:
    """Clean data, split chronologically (Train/Val/Test), fit scalers on TRAIN ONLY, and window.

    Zero data leakage guarantees:
    1. Chronological 3-way split happens BEFORE fitting any scaler.
    2. Feature and target scalers are fit strictly on ``[:train_end]``.
    3. Every input sequence strictly precedes its target timestamp.
    4. Validation and Test splits are never shuffled or leaked into training.
    """
    dates, closes = _clean_close_series(df)
    target_mode = target_mode if target_mode in {"log_return", "raw_price"} else "log_return"
    feature_mode = feature_mode if feature_mode in {"ret_only", "ret_tech", "close", "close_sma"} else "ret_tech"

    if target_mode == "log_return":
        log_returns = np.diff(np.log(closes))
        feat_matrix, feature_names = _build_return_features(log_returns, feature_mode)
        series_dates = dates[1:]
        prev_closes = closes[:-1]
        actual_closes = closes[1:]
        raw_target = log_returns.reshape(-1, 1)
    else:
        log_returns = np.diff(np.log(closes))
        feat_matrix, feature_names = _build_raw_features(closes, feature_mode)
        series_dates = dates
        prev_closes = np.concatenate([[closes[0]], closes[:-1]])
        actual_closes = closes
        raw_target = closes.reshape(-1, 1)

    total_rows = len(feat_matrix)
    if total_rows < 30:
        raise PreprocessingError(
            f"Only {total_rows} usable trading records available. Choose a longer historical period (at least 3 Months)."
        )

    effective_lookback = int(lookback)
    train_end = int(total_rows * train_ratio)
    val_end = int(total_rows * (train_ratio + val_ratio))

    max_allowed_lookback = max(10, train_end - 5)
    if effective_lookback > max_allowed_lookback:
        raise PreprocessingError(
            f"Lookback window ({effective_lookback} days) is too large for {len(closes)} trading records "
            f"(training split has {train_end} rows). Reduce lookback to {max_allowed_lookback} or fewer, "
            "or select a longer historical period."
        )

    if val_end - train_end < 2:
        raise PreprocessingError("Validation split must contain at least 2 trading records.")
    if total_rows - val_end < 2:
        raise PreprocessingError("Testing split must contain at least 2 trading records.")

    # Fit scalers strictly on TRAIN ONLY
    if target_mode == "log_return":
        scaler = StandardScaler()
        target_scaler = StandardScaler()
    else:
        scaler = MinMaxScaler(feature_range=(0.0, 1.0))
        target_scaler = MinMaxScaler(feature_range=(0.0, 1.0))

    scaler.fit(feat_matrix[:train_end])
    target_scaler.fit(raw_target[:train_end])

    scaled_features = scaler.transform(feat_matrix)
    scaled_target = target_scaler.transform(raw_target).reshape(-1)

    def _window_range(start_idx: int, end_idx: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
        xs, ys, idxs = [], [], []
        for idx in range(max(effective_lookback, start_idx), end_idx):
            xs.append(scaled_features[idx - effective_lookback : idx, :])
            ys.append(scaled_target[idx])
            idxs.append(idx)
        return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), idxs

    X_train, y_train, _ = _window_range(effective_lookback, train_end)
    X_val, y_val, val_idxs = _window_range(train_end, val_end)
    X_test, y_test, test_idxs = _window_range(val_end, total_rows)

    return PreparedSeries(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        val_dates=[series_dates[i] for i in val_idxs],
        val_actuals=actual_closes[val_idxs],
        val_prev_close=prev_closes[val_idxs],
        test_dates=[series_dates[i] for i in test_idxs],
        test_actuals=actual_closes[test_idxs],
        test_prev_close=prev_closes[test_idxs],
        all_dates=dates,
        all_closes=closes,
        feature_names=feature_names,
        scaler=scaler,
        target_scaler=target_scaler,
        lookback=effective_lookback,
        train_end=train_end,
        val_end=val_end,
        split_index=val_end,
        train_size=int(len(X_train)),
        val_size=int(len(X_val)),
        test_size=int(len(X_test)),
        last_close_history=closes[-max(effective_lookback, 25) :].copy(),
        last_return_history=log_returns[-max(effective_lookback, 25) :].copy(),
        feature_mode=feature_mode,
        target_mode=target_mode,
    )


def summarize_preprocessing(prepared: PreparedSeries) -> dict[str, Any]:
    """Return JSON-serializable metadata describing the prepared split."""
    return {
        "feature_names": prepared.feature_names,
        "feature_mode": prepared.feature_mode,
        "target_mode": prepared.target_mode,
        "lookback": prepared.lookback,
        "train_end": prepared.train_end,
        "val_end": prepared.val_end,
        "train_samples": prepared.train_size,
        "val_samples": prepared.val_size,
        "test_samples": prepared.test_size,
        "total_records": len(prepared.all_closes),
    }
