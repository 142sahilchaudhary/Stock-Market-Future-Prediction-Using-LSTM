"""Evaluation metrics, directional accuracy, bias, and comparison tables."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prev_close: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Compute MAE, RMSE, MAPE, R² Score, Mean Bias, and Directional Accuracy."""
    actual = np.asarray(y_true, dtype=np.float64).reshape(-1)
    predicted = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("Actual and predicted arrays must be non-empty and equal length.")

    if not np.all(np.isfinite(predicted)):
        raise ValueError("Model generated non-finite predictions.")

    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(math.sqrt(mean_squared_error(actual, predicted)))
    mean_bias = float(np.mean(predicted - actual))

    nonzero_mask = np.abs(actual) > 1e-8
    if np.any(nonzero_mask):
        mape = float(
            np.mean(np.abs((actual[nonzero_mask] - predicted[nonzero_mask]) / actual[nonzero_mask])) * 100.0
        )
    else:
        mape = None

    r2: float | None = None
    if len(actual) >= 2 and float(np.var(actual)) > 1e-12:
        raw_r2 = float(r2_score(actual, predicted))
        if math.isfinite(raw_r2):
            r2 = round(raw_r2, 4)

    directional_accuracy: float | None = None
    if prev_close is not None:
        prev = np.asarray(prev_close, dtype=np.float64).reshape(-1)
        if len(prev) == len(actual):
            actual_dir = np.sign(actual - prev)
            pred_dir = np.sign(predicted - prev)
            directional_accuracy = round(float(np.mean(actual_dir == pred_dir) * 100.0), 2)

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 4) if mape is not None and math.isfinite(mape) else None,
        "r2_score": r2,
        "mean_bias": round(mean_bias, 4) if math.isfinite(mean_bias) else None,
        "directional_accuracy": directional_accuracy,
    }


def build_comparison_table(
    dates: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    max_rows: int = 120,
) -> list[dict[str, Any]]:
    """Build an aligned Actual vs. Predicted error comparison table."""
    actual = np.asarray(y_true, dtype=np.float64).reshape(-1)
    predicted = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    rows: list[dict[str, Any]] = []
    for d, act, pred in zip(dates[-max_rows:], actual[-max_rows:], predicted[-max_rows:]):
        abs_err = abs(pred - act)
        pct_err = (abs_err / act * 100.0) if abs(act) > 1e-8 else 0.0
        rows.append(
            {
                "date": str(d),
                "actual": round(float(act), 2),
                "predicted": round(float(pred), 2),
                "abs_error": round(float(abs_err), 2),
                "pct_error": round(float(pct_err), 2),
            }
        )
    return rows
