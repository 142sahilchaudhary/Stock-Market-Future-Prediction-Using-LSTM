"""Tests for leak-free 3-way preprocessing, log-return LSTM, metrics, isolation, and PDF export."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from database.collections import PredictionRepository
from ml.evaluation import build_comparison_table, calculate_metrics
from ml.predict import run_lstm_forecast
from ml.preprocessing import PreprocessingError, prepare_time_series
from services.report_service import generate_prediction_pdf
from tests.conftest import register_and_login


def test_preprocessing_has_no_data_leakage_log_return(sample_ohlcv_df):
    prep = prepare_time_series(
        sample_ohlcv_df,
        lookback=30,
        train_ratio=0.70,
        val_ratio=0.15,
        feature_mode="ret_only",
        target_mode="log_return",
    )
    closes = sample_ohlcv_df["Close"].to_numpy()
    log_rets = np.diff(np.log(closes))
    train_rets = log_rets[: prep.train_end]

    # StandardScaler mean/std MUST equal strictly the training log returns
    assert np.isclose(prep.target_scaler.mean_[0], np.mean(train_rets))
    assert np.isclose(prep.target_scaler.scale_[0], np.std(train_rets))

    # Strict chronological ordering across Train -> Val -> Test
    assert prep.val_dates[0] < prep.test_dates[0]
    assert prep.train_size > 0 and prep.val_size > 0 and prep.test_size > 0
    assert len(prep.test_prev_close) == len(prep.test_actuals) == len(prep.test_dates)


def test_preprocessing_has_no_data_leakage_raw_price(sample_ohlcv_df):
    prep = prepare_time_series(
        sample_ohlcv_df,
        lookback=30,
        train_ratio=0.70,
        val_ratio=0.15,
        feature_mode="close",
        target_mode="raw_price",
    )
    train_closes = sample_ohlcv_df["Close"].to_numpy()[: prep.train_end]
    assert np.isclose(prep.scaler.data_min_[0], np.min(train_closes))
    assert np.isclose(prep.scaler.data_max_[0], np.max(train_closes))


def test_preprocessing_rejects_excessive_lookback(sample_ohlcv_df):
    with pytest.raises(PreprocessingError):
        prepare_time_series(sample_ohlcv_df.iloc[:60], lookback=60)


def test_calculate_metrics_and_comparison_table():
    prev = np.array([99.0, 100.0, 105.0, 110.0])
    actual = np.array([100.0, 105.0, 110.0, 108.0])
    pred = np.array([101.0, 104.0, 111.0, 109.0])
    m = calculate_metrics(actual, pred, prev_close=prev)
    assert m["mae"] == 1.0
    assert m["rmse"] == 1.0
    assert m["mape"] > 0
    assert m["r2_score"] > 0.9
    assert m["mean_bias"] == 0.5
    assert m["directional_accuracy"] == 100.0

    rows = build_comparison_table(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"], actual, pred)
    assert len(rows) == 4
    assert set(rows[0].keys()) == {"date", "actual", "predicted", "abs_error", "pct_error"}


def test_lstm_end_to_end_log_return_and_raw_price(sample_ohlcv_df, tmp_path):
    res = run_lstm_forecast(
        sample_ohlcv_df,
        ticker_symbol="AAPL",
        forecast_horizon=7,
        lookback=30,
        epochs=6,
        batch_size=16,
        hidden_size=16,
        num_layers=1,
        feature_mode="ret_tech",
        target_mode="log_return",
        models_dir=tmp_path,
        user_id="abc123",
    )
    assert len(res["predicted_prices"]) == 7
    assert len(res["forecast_dates"]) == 7
    assert res["model_file"] is not None
    assert (tmp_path / res["model_file"]).exists()
    assert res["target_mode"] == "log_return"
    assert res["metrics"]["directional_accuracy"] is not None
    assert res["naive_metrics"]["mae"] >= 0
    assert len(res["comparison_table"]) == res["training_info"]["test_samples"]
    assert res["training_info"]["feature_names"] == ["LogReturn", "Ret_SMA5", "Ret_SMA20", "Ret_Vol5"]

    # Legacy raw_price comparison mode still works
    res_raw = run_lstm_forecast(
        sample_ohlcv_df,
        ticker_symbol="MSFT",
        forecast_horizon=15,
        lookback=25,
        epochs=4,
        batch_size=16,
        hidden_size=16,
        num_layers=1,
        feature_mode="close",
        target_mode="raw_price",
    )
    assert len(res_raw["predicted_prices"]) == 15
    assert res_raw["target_mode"] == "raw_price"


def test_api_predict_history_isolation_and_pdf(client, sample_ohlcv_df):
    register_and_login(client, username="trader1", email="trader1@example.com", password="Password123")

    fake_meta = {
        "ticker_symbol": "AAPL",
        "company_name": "Apple Inc.",
        "exchange": "NASDAQ",
        "currency": "USD",
        "currency_symbol": "$",
        "period": "1y",
        "period_label": "1 Year",
        "sector": "Technology",
        "industry": "Consumer Electronics",
        "price_adjusted": True,
        "latest_date": str(sample_ohlcv_df.index[-1])[:10],
        "latest_close": round(float(sample_ohlcv_df["Close"].iloc[-1]), 2),
    }

    with patch("routes.predictions.fetch_stock_history", return_value=(sample_ohlcv_df, fake_meta)):
        resp = client.post(
            "/api/predict",
            json={
                "symbol": "AAPL",
                "period": "1y",
                "horizon": 7,
                "lookback": 30,
                "epochs": 6,
                "batch_size": 16,
                "hidden_size": 16,
                "num_layers": 1,
                "target_mode": "log_return",
                "feature_mode": "ret_tech",
            },
        )
    assert resp.status_code == 201
    data = resp.get_json()
    pid = data["prediction_id"]
    assert data["ticker_symbol"] == "AAPL"
    assert len(data["predicted_prices"]) == 7
    assert "comparison_table" in data and len(data["comparison_table"]) > 0
    assert "naive_metrics" in data
    assert data["metrics"]["directional_accuracy"] is not None

    # Dashboard reflects live MongoDB count
    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert b"AAPL" in dash.data

    # Summary page renders new comparison table
    summary_resp = client.get(f"/predictions/{pid}/summary")
    assert summary_resp.status_code == 200
    assert b"Detailed Data Summary" in summary_resp.data
    assert b"Actual vs. Predicted Comparison" in summary_resp.data

    # PDF downloads valid PDF bytes
    pdf_resp = client.get(f"/predictions/{pid}/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.mimetype == "application/pdf"
    assert pdf_resp.data[:4] == b"%PDF"

    # Cross-user isolation: switch to trader2
    client.post("/auth/logout")
    register_and_login(client, username="trader2", email="trader2@example.com", password="Password123")
    assert client.get(f"/predictions/{pid}/summary").status_code == 404
    assert client.get(f"/predictions/{pid}/pdf").status_code == 404
    client.post(f"/predictions/{pid}/delete")

    # Verify trader1's record was NOT deleted
    from database.collections import UserRepository

    t1 = UserRepository.find_by_username("trader1")
    assert PredictionRepository.find_user_prediction(t1["_id"], pid) is not None


def test_pdf_generator_standalone(sample_ohlcv_df):
    pred = {
        "ticker_symbol": "RELIANCE.NS",
        "company_name": "Reliance Industries Ltd.",
        "currency": "INR",
        "current_price": 2950.5,
        "predicted_prices": [2960.0, 2975.25, 2980.1],
        "forecast_dates": ["2026-01-02", "2026-01-05", "2026-01-06"],
        "predicted_change_percent": 1.0,
        "forecast_horizon": 3,
        "model_name": "LSTM-1L-32U-LogRet",
        "historical_stats": {
            "start_date": "2025-01-02",
            "end_date": "2025-12-31",
            "total_records": 250,
            "avg_close": 2880.0,
            "max_close": 3100.0,
            "min_close": 2650.0,
            "avg_volume": 4500000,
            "historical_change_percent": 8.4,
            "annualized_volatility_percent": 21.5,
        },
        "metrics": {"mae": 12.4, "rmse": 16.2, "mape": 0.42, "r2_score": 0.91, "directional_accuracy": 58.3},
        "summary": {"final_analysis": "Statistical estimate only."},
    }
    hist = {
        "historical_data": {
            "dates": [d.strftime("%Y-%m-%d") for d in sample_ohlcv_df.index[-30:]],
            "close": [float(v) for v in sample_ohlcv_df["Close"].iloc[-30:]],
        },
        "predicted_data": {"test_dates": [], "test_predicted": []},
    }
    pdf = generate_prediction_pdf(pred, hist, None)
    assert pdf[:4] == b"%PDF"
    assert len(pdf) > 5000
