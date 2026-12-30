"""LSTM stock prediction workspace and training/forecast execution endpoints."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from flask import Blueprint, current_app, jsonify, render_template, request, url_for
from flask_login import current_user, login_required

from database.collections import (
    ModelTrainingRepository,
    PredictionHistoryRepository,
    PredictionRepository,
    StockRepository,
    UserActivityRepository,
)
from ml.predict import run_lstm_forecast
from ml.preprocessing import PreprocessingError
from ml.train import TrainingError
from services.analytics import compute_historical_stats, generate_rule_based_summary
from services.stock_data import PERIOD_OPTIONS, POPULAR_TICKERS, StockDataError, fetch_stock_history

logger = logging.getLogger(__name__)

predictions_bp = Blueprint("predictions", __name__)


def _parse_int(val, default: int, min_val: int, max_val: int) -> int:
    try:
        parsed = int(val)
    except (TypeError, ValueError):
        return default
    return max(min_val, min(max_val, parsed))


def _parse_float(val, default: float, min_val: float, max_val: float) -> float:
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return default
    return max(min_val, min(max_val, parsed))


@predictions_bp.route("/predict", methods=["GET"])
@login_required
def predict_page():
    default_symbol = (request.args.get("symbol") or "AAPL").strip().upper()
    default_period = (request.args.get("period") or "2y").strip().lower()
    if default_period not in PERIOD_OPTIONS:
        default_period = "2y"

    return render_template(
        "prediction.html",
        default_symbol=default_symbol,
        default_period=default_period,
        period_options=PERIOD_OPTIONS,
        popular_tickers=POPULAR_TICKERS,
    )


@predictions_bp.route("/api/predict", methods=["POST"])
@login_required
def api_run_prediction():
    payload = request.get_json(silent=True) or request.form.to_dict() or {}

    symbol = str(payload.get("symbol", "")).strip().upper()
    period = str(payload.get("period", "2y")).strip().lower()
    horizon = _parse_int(payload.get("horizon", 7), 7, 1, 30)
    if horizon not in {1, 7, 15, 30}:
        return jsonify({"error": "Forecast horizon must be 1, 7, 15, or 30 trading days."}), 400

    epochs = _parse_int(payload.get("epochs", 60), 60, 5, 150)
    batch_size = _parse_int(payload.get("batch_size", 32), 32, 8, 128)
    learning_rate = _parse_float(payload.get("learning_rate", 0.001), 0.001, 0.0001, 0.05)
    hidden_size = _parse_int(payload.get("hidden_size", 32), 32, 16, 128)
    num_layers = _parse_int(payload.get("num_layers", 1), 1, 1, 3)
    lookback = _parse_int(payload.get("lookback", 60), 60, 10, 120)
    dropout = _parse_float(payload.get("dropout", 0.2), 0.2, 0.0, 0.5)
    target_mode = str(payload.get("target_mode", "log_return")).strip().lower()
    if target_mode not in {"log_return", "raw_price"}:
        target_mode = "log_return"
    feature_mode = str(payload.get("feature_mode", "ret_tech")).strip().lower()
    if feature_mode not in {"ret_tech", "ret_only", "close", "close_sma"}:
        feature_mode = "ret_tech"

    # 1. Fetch real historical data (split- & dividend-adjusted)
    try:
        df, metadata = fetch_stock_history(symbol, period)
        hist_stats = compute_historical_stats(df)
    except StockDataError as exc:
        return jsonify({"error": str(exc)}), 400

    # 2. Run PyTorch LSTM training (val early stopping) & unseen test evaluation
    try:
        result = run_lstm_forecast(
            df,
            ticker_symbol=metadata["ticker_symbol"],
            forecast_horizon=horizon,
            lookback=lookback,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            feature_mode=feature_mode,
            target_mode=target_mode,
            models_dir=current_app.config["MODELS_DIR"],
            user_id=current_user.id,
        )
    except (PreprocessingError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except TrainingError as exc:
        logger.error("LSTM training failed for %s: %s", symbol, exc)
        return jsonify({"error": f"Model training failed: {exc}"}), 500
    except Exception as exc:
        logger.exception("Unexpected prediction error for %s", symbol)
        return jsonify({"error": "Unexpected error while running LSTM forecast."}), 500

    # 3. Generate transparent rule-based summary
    summary = generate_rule_based_summary(
        ticker_symbol=metadata["ticker_symbol"],
        company_name=metadata["company_name"],
        currency_symbol=metadata["currency_symbol"],
        period_label=metadata["period_label"],
        hist_stats=hist_stats,
        metrics=result["metrics"],
        training_info=result["training_info"],
        current_price=result["current_price"],
        predicted_prices=result["predicted_prices"],
        forecast_dates=result["forecast_dates"],
        forecast_horizon=horizon,
    )

    # 4. Persist strictly inside MongoDB
    stock_doc = StockRepository.upsert(
        ticker_symbol=metadata["ticker_symbol"],
        company_name=metadata["company_name"],
        exchange=metadata["exchange"],
        extra={
            "currency": metadata.get("currency"),
            "sector": metadata.get("sector"),
            "industry": metadata.get("industry"),
        },
    )

    prediction_doc = PredictionRepository.create(
        {
            "user_id": current_user.id,
            "stock_id": stock_doc["_id"],
            "ticker_symbol": metadata["ticker_symbol"],
            "company_name": metadata["company_name"],
            "exchange": metadata["exchange"],
            "currency": metadata["currency"],
            "currency_symbol": metadata["currency_symbol"],
            "period": metadata["period"],
            "period_label": metadata["period_label"],
            "latest_data_date": result["latest_date"],
            "current_price": result["current_price"],
            "predicted_prices": result["predicted_prices"],
            "forecast_dates": result["forecast_dates"],
            "predicted_change_percent": result["predicted_change_percent"],
            "forecast_horizon": result["forecast_horizon"],
            "model_name": result["model_name"],
            "model_file": result["model_file"],
            "target_mode": result["target_mode"],
            "price_adjusted": bool(metadata.get("price_adjusted", True)),
            "metrics": result["metrics"],
            "val_metrics": result["val_metrics"],
            "naive_metrics": result["naive_metrics"],
            "comparison_table": result["comparison_table"],
            "hyperparameters": result["hyperparameters"],
            "historical_stats": hist_stats,
            "summary": summary,
            "range_warning": result["range_warning"],
            "prediction_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        }
    )

    PredictionHistoryRepository.create(
        {
            "user_id": current_user.id,
            "prediction_id": prediction_doc["_id"],
            "ticker_symbol": metadata["ticker_symbol"],
            "historical_data": result["historical_series"],
            "predicted_data": {
                "test_dates": result["test_series"]["test_dates"],
                "test_predicted": result["test_series"]["test_predicted"],
                "forecast_dates": result["forecast_dates"],
                "forecast_prices": result["predicted_prices"],
            },
            "actual_data": {
                "test_dates": result["test_series"]["test_dates"],
                "test_actual": result["test_series"]["test_actual"],
            },
            "model_metrics": result["metrics"],
            "naive_metrics": result["naive_metrics"],
            "comparison_table": result["comparison_table"],
        }
    )

    ModelTrainingRepository.create(
        {
            "user_id": current_user.id,
            "prediction_id": prediction_doc["_id"],
            "ticker_symbol": metadata["ticker_symbol"],
            "model_name": result["model_name"],
            "target_mode": result["target_mode"],
            "loss_function": result["training_info"].get("loss_function"),
            "epochs": result["training_info"]["epochs"],
            "max_epochs": result["training_info"].get("max_epochs"),
            "best_epoch": result["training_info"]["best_epoch"],
            "early_stopped": bool(result["training_info"].get("early_stopped", False)),
            "total_params": result["training_info"].get("total_params"),
            "train_samples": result["training_info"]["train_samples"],
            "val_samples": result["training_info"].get("val_samples"),
            "test_samples": result["training_info"]["test_samples"],
            "training_loss": result["training_info"]["training_loss"],
            "validation_loss": result["training_info"]["validation_loss"],
            "final_train_loss": result["training_info"]["final_train_loss"],
            "final_val_loss": result["training_info"]["final_val_loss"],
            "mae": result["metrics"]["mae"],
            "rmse": result["metrics"]["rmse"],
            "mape": result["metrics"]["mape"],
            "r2_score": result["metrics"]["r2_score"],
            "directional_accuracy": result["metrics"].get("directional_accuracy"),
            "mean_bias": result["metrics"].get("mean_bias"),
            "hyperparameters": result["hyperparameters"],
        }
    )

    UserActivityRepository.log(
        current_user.id,
        "PREDICTION_GENERATED",
        f"Ran {result['model_name']} forecast for {metadata['ticker_symbol']} ({horizon}D).",
    )

    pid = str(prediction_doc["_id"])
    return jsonify(
        {
            "prediction_id": pid,
            "ticker_symbol": metadata["ticker_symbol"],
            "company_name": metadata["company_name"],
            "currency": metadata["currency"],
            "currency_symbol": metadata["currency_symbol"],
            "period_label": metadata["period_label"],
            "latest_date": result["latest_date"],
            "current_price": result["current_price"],
            "predicted_prices": result["predicted_prices"],
            "forecast_dates": result["forecast_dates"],
            "forecast_horizon": horizon,
            "predicted_change_percent": result["predicted_change_percent"],
            "model_name": result["model_name"],
            "target_mode": result["target_mode"],
            "metrics": result["metrics"],
            "val_metrics": result["val_metrics"],
            "naive_metrics": result["naive_metrics"],
            "comparison_table": result["comparison_table"],
            "training_info": result["training_info"],
            "test_series": result["test_series"],
            "historical_series": result["historical_series"],
            "historical_stats": hist_stats,
            "summary": summary,
            "range_warning": result["range_warning"],
            "summary_url": url_for("history.summary", prediction_id=pid),
            "pdf_url": url_for("history.download_pdf", prediction_id=pid),
        }
    ), 201
