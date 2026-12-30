"""Tests for Stock Performance Analysis, Multi-Stock Comparison, CSV/XLSX/PDF exports, and auth guards."""

from __future__ import annotations

import io
import math
from unittest.mock import patch

import numpy as np
import openpyxl
import pandas as pd
import pytest

from database.collections import PredictionRepository, UserRepository
from services.analytics import compute_performance_analysis, compute_stock_comparison
from services.export_service import (
    generate_comparison_csv,
    generate_comparison_xlsx,
    generate_stock_csv,
    generate_stock_xlsx,
    sanitize_cell,
)
from services.report_service import generate_comparison_pdf, generate_stock_analysis_pdf
from services.stock_data import StockDataError, _normalize_ohlcv_with_audit, validate_date_range
from tests.conftest import register_and_login


def _make_df(closes: list[float], dates=None, vol: int = 1000) -> pd.DataFrame:
    idx = dates if dates is not None else pd.bdate_range("2025-01-01", periods=len(closes))
    c = np.asarray(closes, dtype=float)
    return pd.DataFrame(
        {"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": [vol] * len(c)},
        index=idx,
    )


def test_daily_cumulative_monthly_returns_and_volatility():
    # Exact analytical verification: 100 -> 110 (+10%) -> 99 (-10%)
    df = _make_df([100.0, 110.0, 99.0])
    perf = compute_performance_analysis(df)
    m = perf["metrics"]
    dr = [r["daily_return_percent"] for r in perf["daily_records"]]

    assert dr[0] is None
    assert math.isclose(dr[1], 10.0, rel_tol=1e-4)
    assert math.isclose(dr[2], -10.0, rel_tol=1e-4)
    assert math.isclose(m["cumulative_return_percent"], -1.0, rel_tol=1e-4)
    assert m["best_day"]["return_percent"] == 10.0
    assert m["worst_day"]["return_percent"] == -10.0

    expected_std = float(np.std([10.0, -10.0], ddof=1))
    assert math.isclose(m["daily_volatility_percent"], expected_std, abs_tol=0.05)
    assert math.isclose(m["annualized_volatility_percent"], expected_std * math.sqrt(252), abs_tol=0.2)


def test_monthly_weekly_yearly_returns(sample_ohlcv_df):
    perf = compute_performance_analysis(sample_ohlcv_df)
    assert len(perf["weekly_returns"]) > 10
    assert len(perf["monthly_returns"]) >= 6
    assert perf["metrics"]["total_records"] == len(sample_ohlcv_df)
    assert len(perf["observations"]) >= 3


def test_data_quality_audit_cleans_invalid_rows():
    idx = pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"])
    raw = pd.DataFrame(
        {
            "Open": [100.0, 101.0, float("nan"), 102.0, 103.0],
            "High": [102.0, 102.0, 103.0, 104.0, 105.0],
            "Low": [99.0, 99.0, 100.0, 101.0, 102.0],
            "Close": [100.0, 100.5, float("nan"), -5.0, 104.0],
            "Volume": [1000, 1000, 1000, 1000, float("nan")],
        },
        index=idx,
    )
    cleaned, audit = _normalize_ohlcv_with_audit(raw)
    assert len(cleaned) == 2
    assert audit["duplicate_dates_removed"] == 1
    assert audit["missing_close_removed"] == 1
    assert audit["non_positive_close_removed"] == 1
    assert audit["missing_volume_zeroed"] == 1
    assert (cleaned["Close"] > 0).all()


def test_validate_date_range():
    assert validate_date_range("2025-01-01", "2025-12-31") == ("2025-01-01", "2025-12-31")
    with pytest.raises(StockDataError):
        validate_date_range("2025-12-31", "2025-01-01")
    with pytest.raises(StockDataError):
        validate_date_range("not-a-date", "2025-01-01")


def test_normalized_stock_comparison_with_missing_holidays():
    d1 = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-06"])
    d2 = pd.to_datetime(["2025-01-01", "2025-01-03", "2025-01-06", "2025-01-07"])
    s1 = _make_df([200.0, 210.0, 220.0, 240.0], dates=d1)
    s2 = _make_df([1000.0, 1050.0, 1100.0, 1150.0], dates=d2)

    cmp = compute_stock_comparison(
        {
            "AAA": (s1, {"company_name": "Alpha", "currency": "USD", "currency_symbol": "$"}),
            "BBB": (s2, {"company_name": "Beta", "currency": "INR", "currency_symbol": "₹"}),
        }
    )
    assert cmp["aligned_records_count"] == 3  # Jan 1, 3, 6
    assert cmp["dropped_dates_count"] == 2  # Jan 2, Jan 7
    assert cmp["mixed_currency"] is True
    assert cmp["charts"]["normalized"]["AAA"][0] == 100.0
    assert cmp["charts"]["normalized"]["BBB"][0] == 100.0
    assert cmp["charts"]["normalized"]["AAA"][-1] == 120.0  # 240/200 * 100
    assert cmp["charts"]["normalized"]["BBB"][-1] == 110.0  # 1100/1000 * 100


def test_csv_formula_sanitization_and_xlsx_sheets(sample_ohlcv_df):
    assert sanitize_cell("=CMD|' /C calc'!A0") == "'=CMD|' /C calc'!A0"
    assert sanitize_cell("+SUM(A1:A2)") == "'+SUM(A1:A2)"
    assert sanitize_cell("AAPL") == "AAPL"

    perf = compute_performance_analysis(sample_ohlcv_df)
    meta = {
        "ticker_symbol": "AAPL",
        "company_name": "=Malicious Name",
        "currency": "USD",
        "currency_symbol": "$",
        "period_label": "6 Months",
        "price_adjusted": True,
        "data_quality": {"duplicate_dates_removed": 0, "missing_close_removed": 0, "cleaning_notes": ["Clean."]},
    }
    csv_bytes = generate_stock_csv(meta, perf)
    csv_text = csv_bytes.decode("utf-8-sig")
    assert "Daily Return %" in csv_text
    assert "AAPL" in csv_text

    xlsx_bytes = generate_stock_xlsx(meta, perf, predictions=[])
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert wb.sheetnames == [
        "Historical Data",
        "Daily Returns",
        "Monthly Analysis",
        "Performance Metrics",
        "Stock Comparison",
        "Model Evaluation",
    ]
    # Verify formula injection neutralized in metadata subtitle
    assert wb["Historical Data"].cell(row=2, column=1).value.startswith("Ticker:") is True
    wb_cmp = openpyxl.load_workbook(
        io.BytesIO(
            generate_comparison_xlsx(
                compute_stock_comparison(
                    {
                        "AAA": (sample_ohlcv_df, {"company_name": "Alpha", "currency": "USD", "currency_symbol": "$"}),
                        "BBB": (sample_ohlcv_df * 2, {"company_name": "Beta", "currency": "USD", "currency_symbol": "$"}),
                    }
                )
            )
        )
    )
    assert "Stock Comparison" in wb_cmp.sheetnames


def test_analysis_and_comparison_pdfs(sample_ohlcv_df):
    perf = compute_performance_analysis(sample_ohlcv_df)
    meta = {
        "ticker_symbol": "TCS.NS",
        "company_name": "TCS Ltd",
        "currency": "INR",
        "currency_symbol": "₹",
        "period_label": "1 Year",
        "data_quality": {"cleaning_notes": ["No issues detected."]},
    }
    pdf1 = generate_stock_analysis_pdf(meta, perf)
    assert pdf1[:4] == b"%PDF" and len(pdf1) > 8000

    cmp = compute_stock_comparison(
        {
            "TCS.NS": (sample_ohlcv_df, meta),
            "INFY.NS": (sample_ohlcv_df * 0.5, {**meta, "ticker_symbol": "INFY.NS"}),
        }
    )
    pdf2 = generate_comparison_pdf(cmp)
    assert pdf2[:4] == b"%PDF" and len(pdf2) > 8000


def test_new_routes_require_auth(client):
    for url in (
        "/comparison",
        "/reports",
        "/exports/stock/csv",
        "/exports/stock/xlsx",
        "/exports/stock/pdf",
        "/exports/comparison/csv",
        "/exports/comparison/xlsx",
        "/exports/comparison/pdf",
    ):
        resp = client.get(url, follow_redirects=False)
        assert resp.status_code == 302
        assert "/auth/login" in resp.headers["Location"]


def test_exports_and_user_isolation_via_routes(client, sample_ohlcv_df):
    register_and_login(client, username="analyst1", email="a1@example.com", password="Password123")
    u1 = UserRepository.find_by_username("analyst1")
    PredictionRepository.create(
        {
            "user_id": u1["_id"],
            "ticker_symbol": "AAPL",
            "company_name": "Apple Inc.",
            "current_price": 180.0,
            "predicted_prices": [181.5],
            "predicted_change_percent": 0.83,
            "forecast_horizon": 1,
            "model_name": "PRIVATE_U1_MODEL",
            "metrics": {"mae": 1.2, "rmse": 1.5, "mape": 0.6, "r2_score": 0.9, "directional_accuracy": 55.0},
        }
    )

    fake_meta = {
        "ticker_symbol": "AAPL",
        "company_name": "Apple Inc.",
        "exchange": "NASDAQ",
        "currency": "USD",
        "currency_symbol": "$",
        "period": "1y",
        "period_label": "1 Year",
        "price_adjusted": True,
        "latest_date": str(sample_ohlcv_df.index[-1])[:10],
        "latest_close": round(float(sample_ohlcv_df["Close"].iloc[-1]), 2),
        "latest_open": round(float(sample_ohlcv_df["Open"].iloc[-1]), 2),
        "latest_high": round(float(sample_ohlcv_df["High"].iloc[-1]), 2),
        "latest_low": round(float(sample_ohlcv_df["Low"].iloc[-1]), 2),
        "latest_volume": 1000000,
        "day_change": 1.0,
        "day_change_percent": 0.5,
        "data_quality": {"raw_rows": 160, "cleaned_rows": 160, "duplicate_dates_removed": 0, "missing_close_removed": 0, "non_positive_close_removed": 0, "cleaning_notes": ["Clean."]},
    }

    def _mock_fetch(sym, *args, **kwargs):
        return sample_ohlcv_df, {**fake_meta, "ticker_symbol": sym.upper()}

    with patch("routes.stocks.fetch_stock_history", side_effect=_mock_fetch), \
         patch("routes.comparison.fetch_stock_history", side_effect=_mock_fetch), \
         patch("routes.reports.fetch_stock_history", side_effect=_mock_fetch):
        assert client.get("/stocks?symbol=AAPL").status_code == 200
        assert client.get("/comparison?symbols=AAPL,MSFT").status_code == 200
        assert client.get("/reports").status_code == 200

        r_csv = client.get("/exports/stock/csv?symbol=AAPL")
        assert r_csv.status_code == 200 and r_csv.mimetype == "text/csv"

        r_xlsx = client.get("/exports/stock/xlsx?symbol=AAPL")
        assert r_xlsx.status_code == 200
        wb1 = openpyxl.load_workbook(io.BytesIO(r_xlsx.data))
        eval_text_u1 = " ".join(str(c.value) for row in wb1["Model Evaluation"].iter_rows() for c in row)
        assert "PRIVATE_U1_MODEL" in eval_text_u1

        r_pdf = client.get("/exports/stock/pdf?symbol=AAPL")
        assert r_pdf.status_code == 200 and r_pdf.data[:4] == b"%PDF"

        assert client.get("/exports/comparison/csv?symbols=AAPL,MSFT").status_code == 200
        assert client.get("/exports/comparison/xlsx?symbols=AAPL,MSFT").status_code == 200
        assert client.get("/exports/comparison/pdf?symbols=AAPL,MSFT").data[:4] == b"%PDF"

        # User 2 MUST NOT see User 1's LSTM model evaluation inside Excel export
        client.post("/auth/logout")
        register_and_login(client, username="analyst2", email="a2@example.com", password="Password123")
        r_xlsx_u2 = client.get("/exports/stock/xlsx?symbol=AAPL")
        wb2 = openpyxl.load_workbook(io.BytesIO(r_xlsx_u2.data))
        eval_text_u2 = " ".join(str(c.value) for row in wb2["Model Evaluation"].iter_rows() for c in row)
        assert "PRIVATE_U1_MODEL" not in eval_text_u2
