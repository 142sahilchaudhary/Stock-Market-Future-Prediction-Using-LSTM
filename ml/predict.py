"""End-to-end LSTM evaluation and recursive multi-step future forecasting."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ml.evaluation import build_comparison_table, calculate_metrics
from ml.lstm_model import StockLSTM, save_model
from ml.preprocessing import PreparedSeries, prepare_time_series
from ml.train import TrainingError, train_lstm_model


def _generate_forecast_dates(last_date_str: str, horizon: int) -> list[str]:
    """Generate future weekday trading session dates after the latest close."""
    last_dt = pd.to_datetime(last_date_str)
    future_index = pd.bdate_range(start=last_dt + pd.Timedelta(days=1), periods=horizon)
    return [d.strftime("%Y-%m-%d") for d in future_index]


def _predict_split_prices(
    model: StockLSTM,
    X_split: np.ndarray,
    prev_close: np.ndarray,
    prepared: PreparedSeries,
    device: str = "cpu",
) -> np.ndarray:
    """Predict prices for a chronological split using exact target inverse scaling."""
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X_split, dtype=torch.float32, device=device)
        scaled_preds = model(X_t).cpu().numpy().reshape(-1, 1)

    raw_preds = prepared.target_scaler.inverse_transform(scaled_preds).reshape(-1)
    if not np.all(np.isfinite(raw_preds)):
        raise TrainingError("Inverse-transformed predictions contain invalid numbers.")

    if prepared.target_mode == "log_return":
        prices = prev_close * np.exp(raw_preds)
    else:
        prices = raw_preds

    if not np.all(np.isfinite(prices)):
        raise TrainingError("Reconstructed price predictions contain invalid numbers.")
    return np.maximum(0.01, prices)


def _recursive_future_forecast(
    model: StockLSTM,
    prepared: PreparedSeries,
    horizon: int,
    device: str = "cpu",
) -> list[float]:
    """Recursively predict the next ``horizon`` trading days step-by-step."""
    model.eval()
    forecasts: list[float] = []

    if prepared.target_mode == "log_return":
        ret_buf = list(prepared.last_return_history.astype(np.float64))
        last_price = float(prepared.all_closes[-1])

        def _build_ret_window(returns: list[float]) -> np.ndarray:
            win_r = np.asarray(returns[-prepared.lookback :], dtype=np.float64)
            if prepared.feature_mode in {"ret_tech", "close_sma"}:
                s = pd.Series(returns, dtype=np.float64)
                ma5 = s.rolling(window=5, min_periods=1).mean().to_numpy()[-prepared.lookback :]
                ma20 = s.rolling(window=20, min_periods=1).mean().to_numpy()[-prepared.lookback :]
                vol5 = (
                    s.rolling(window=5, min_periods=1)
                    .std(ddof=0)
                    .fillna(0.0)
                    .to_numpy()[-prepared.lookback :]
                )
                raw_win = np.column_stack([win_r, ma5, ma20, vol5])
            else:
                raw_win = win_r.reshape(-1, 1)
            return prepared.scaler.transform(raw_win).astype(np.float32)

        with torch.no_grad():
            for _ in range(horizon):
                window = _build_ret_window(ret_buf)
                tensor = torch.tensor(window, dtype=torch.float32, device=device).unsqueeze(0)
                pred_scaled = model(tensor).cpu().numpy().reshape(-1, 1)
                pred_ret = float(prepared.target_scaler.inverse_transform(pred_scaled)[0, 0])
                if not math.isfinite(pred_ret):
                    raise TrainingError("Future forecast produced a non-finite return value.")
                next_price = max(0.01, last_price * math.exp(pred_ret))
                forecasts.append(round(next_price, 2))
                ret_buf.append(pred_ret)
                last_price = next_price
        return forecasts

    # Legacy raw_price recursive forecasting
    close_buf = list(prepared.last_close_history.astype(np.float64))

    def _build_price_window(closes: list[float]) -> np.ndarray:
        win_c = np.asarray(closes[-prepared.lookback :], dtype=np.float64)
        if prepared.feature_mode in {"ret_tech", "close_sma"}:
            s = pd.Series(closes, dtype=np.float64)
            sma5 = s.rolling(window=5, min_periods=1).mean().to_numpy()[-prepared.lookback :]
            sma20 = s.rolling(window=20, min_periods=1).mean().to_numpy()[-prepared.lookback :]
            raw_win = np.column_stack([win_c, sma5, sma20])
        else:
            raw_win = win_c.reshape(-1, 1)
        return prepared.scaler.transform(raw_win).astype(np.float32)

    with torch.no_grad():
        for _ in range(horizon):
            window = _build_price_window(close_buf)
            tensor = torch.tensor(window, dtype=torch.float32, device=device).unsqueeze(0)
            pred_scaled = model(tensor).cpu().numpy().reshape(-1, 1)
            pred_price = float(prepared.target_scaler.inverse_transform(pred_scaled)[0, 0])
            if not math.isfinite(pred_price):
                raise TrainingError("Future forecast produced a non-finite price value.")
            pred_price = max(0.01, pred_price)
            forecasts.append(round(pred_price, 2))
            close_buf.append(pred_price)

    return forecasts


def run_lstm_forecast(
    df: pd.DataFrame,
    *,
    ticker_symbol: str,
    forecast_horizon: int = 7,
    lookback: int = 60,
    epochs: int = 60,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    hidden_size: int = 32,
    num_layers: int = 1,
    dropout: float = 0.2,
    feature_mode: str = "ret_tech",
    target_mode: str = "log_return",
    models_dir: str | Path | None = None,
    user_id: str | None = None,
) -> dict[str, Any]:
    """Run the full leak-free LSTM pipeline: preprocess -> train (val early stop) -> test -> forecast."""
    if forecast_horizon not in {1, 7, 15, 30}:
        raise ValueError("Forecast horizon must be 1, 7, 15, or 30 trading days.")

    prepared = prepare_time_series(
        df,
        lookback=lookback,
        train_ratio=0.70,
        val_ratio=0.15,
        feature_mode=feature_mode,
        target_mode=target_mode,
    )

    model, training_info = train_lstm_model(
        prepared,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        device="cpu",
    )

    val_predicted = _predict_split_prices(model, prepared.X_val, prepared.val_prev_close, prepared)
    val_metrics = calculate_metrics(prepared.val_actuals, val_predicted, prev_close=prepared.val_prev_close)

    test_predicted = _predict_split_prices(model, prepared.X_test, prepared.test_prev_close, prepared)
    metrics = calculate_metrics(prepared.test_actuals, test_predicted, prev_close=prepared.test_prev_close)
    naive_metrics = calculate_metrics(prepared.test_actuals, prepared.test_prev_close)
    comparison_table = build_comparison_table(prepared.test_dates, prepared.test_actuals, test_predicted)

    future_prices = _recursive_future_forecast(model, prepared, forecast_horizon, device="cpu")
    forecast_dates = _generate_forecast_dates(prepared.all_dates[-1], forecast_horizon)

    current_price = round(float(prepared.all_closes[-1]), 2)
    final_pred = future_prices[-1]
    pct_change = ((final_pred - current_price) / current_price * 100.0) if current_price > 0 else 0.0

    # Save trained checkpoint to disk
    model_path_str: str | None = None
    if models_dir is not None:
        safe_ticker = "".join(ch if ch.isalnum() else "_" for ch in ticker_symbol.upper())
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        owner_prefix = f"{str(user_id)[-6:]}_" if user_id else ""
        filename = f"{owner_prefix}{safe_ticker}_{stamp}.pt"
        saved_path = save_model(
            model,
            Path(models_dir) / filename,
            metadata={
                "ticker_symbol": ticker_symbol.upper(),
                "saved_at": stamp,
                "target_mode": prepared.target_mode,
                "metrics": metrics,
                "val_metrics": val_metrics,
                "lookback": prepared.lookback,
                "feature_names": prepared.feature_names,
            },
        )
        model_path_str = saved_path.name

    # Compact historical slice for MongoDB storage
    max_hist = 250
    hist_dates = prepared.all_dates[-max_hist:]
    hist_closes = [round(float(v), 2) for v in prepared.all_closes[-max_hist:]]

    range_warning = False
    if prepared.target_mode == "raw_price":
        train_max = float(prepared.target_scaler.data_max_[0])
        train_min = float(prepared.target_scaler.data_min_[0])
        recent_max = float(np.max(prepared.all_closes[-prepared.lookback :]))
        recent_min = float(np.min(prepared.all_closes[-prepared.lookback :]))
        range_warning = recent_max > train_max * 1.05 or recent_min < train_min * 0.95

    return {
        "ticker_symbol": ticker_symbol.upper(),
        "current_price": current_price,
        "latest_date": prepared.all_dates[-1],
        "predicted_prices": future_prices,
        "forecast_dates": forecast_dates,
        "forecast_horizon": forecast_horizon,
        "predicted_change_percent": round(pct_change, 2),
        "model_name": training_info["model_name"],
        "model_file": model_path_str,
        "target_mode": prepared.target_mode,
        "metrics": metrics,
        "val_metrics": val_metrics,
        "naive_metrics": naive_metrics,
        "comparison_table": comparison_table,
        "training_info": training_info,
        "test_series": {
            "test_dates": prepared.test_dates,
            "test_actual": [round(float(v), 2) for v in prepared.test_actuals],
            "test_predicted": [round(float(v), 2) for v in test_predicted],
        },
        "historical_series": {
            "dates": hist_dates,
            "close": hist_closes,
        },
        "hyperparameters": {
            "epochs": training_info["epochs"],
            "max_epochs": training_info["max_epochs"],
            "batch_size": training_info["batch_size"],
            "learning_rate": training_info["learning_rate"],
            "hidden_size": training_info["hidden_size"],
            "num_layers": training_info["num_layers"],
            "dropout": training_info["dropout"],
            "lookback": prepared.lookback,
            "feature_mode": prepared.feature_mode,
            "target_mode": prepared.target_mode,
        },
        "range_warning": range_warning,
    }
