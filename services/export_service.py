"""Secure CSV and multi-sheet Excel (XLSX) export service powered by Pandas & openpyxl.

Includes spreadsheet formula-injection protection for text fields and clean formatting
optimized for Excel and Power BI Desktop ingestion.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

HEADER_FILL = PatternFill(start_color="0B1224", end_color="0B1224", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=10)
TITLE_FONT = Font(color="0B1224", bold=True, size=13)
META_FONT = Font(color="475569", italic=True, size=9)


def sanitize_cell(value: Any) -> Any:
    """Prevent CSV/Excel formula injection on user- or externally-sourced strings."""
    if isinstance(value, str) and value and value[0] in _FORMULA_PREFIXES:
        return "'" + value
    return value


def _sanitize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(sanitize_cell)
    return out


def _style_sheet(ws, title: str, subtitle: str, header_row: int = 3) -> None:
    """Apply consistent StockPrediction dark-navy headers, title metadata, freeze panes, and widths."""
    ws.insert_rows(1, 2)
    ws.cell(row=1, column=1, value=sanitize_cell(title)).font = TITLE_FONT
    ws.cell(row=2, column=1, value=sanitize_cell(subtitle)).font = META_FONT

    max_col = max(1, ws.max_column)
    for col_idx in range(1, max_col + 1):
        cell = ws.cell(row=header_row, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        # Auto-size column width cleanly
        max_len = len(str(cell.value or ""))
        for row_idx in range(header_row + 1, min(ws.max_row + 1, header_row + 150)):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(42, max(12, max_len + 3))

    ws.freeze_panes = ws.cell(row=header_row + 1, column=1)


def _apply_number_formats(ws, header_row: int = 3) -> None:
    """Apply readable Excel number formatting based on column headers."""
    for col_idx in range(1, ws.max_column + 1):
        header = str(ws.cell(row=header_row, column=col_idx).value or "").lower()
        fmt = None
        if "volume" in header or "records" in header or "days" in header or "epochs" in header:
            fmt = "#,##0"
        elif "return" in header or "volatility" in header or "mape" in header or "accuracy" in header or "%" in header:
            fmt = "0.00"
        elif "r²" in header or "r2" in header:
            fmt = "0.0000"
        elif any(k in header for k in ("price", "open", "high", "low", "close", "mae", "rmse", "bias", "normalized")):
            fmt = "#,##0.00"
        elif "date" in header:
            fmt = "yyyy-mm-dd"
        if fmt:
            for row_idx in range(header_row + 1, ws.max_row + 1):
                cell = ws.cell(row=row_idx, column=col_idx)
                if isinstance(cell.value, (int, float)):
                    cell.number_format = fmt


def _model_eval_df(predictions: list[dict[str, Any]] | None) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for p in predictions or []:
        m = p.get("metrics") or {}
        nm = p.get("naive_metrics") or {}
        created = p.get("created_at")
        created_str = (
            created.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")
            if isinstance(created, datetime)
            else str(created or "")
        )
        rows.append(
            {
                "Prediction Date (UTC)": created_str,
                "Ticker": p.get("ticker_symbol", ""),
                "Model": p.get("model_name", ""),
                "Target Mode": p.get("target_mode", "log_return"),
                "Forecast Horizon (Days)": p.get("forecast_horizon"),
                "Reference Price": p.get("current_price"),
                "Projected End Price": (p.get("predicted_prices") or [None])[-1],
                "Projected Change %": p.get("predicted_change_percent"),
                "MAE": m.get("mae"),
                "RMSE": m.get("rmse"),
                "MAPE %": m.get("mape"),
                "R2 Score": m.get("r2_score"),
                "Directional Accuracy %": m.get("directional_accuracy"),
                "Mean Bias": m.get("mean_bias"),
                "Naive Baseline MAE": nm.get("mae"),
                "Naive Baseline R2": nm.get("r2_score"),
            }
        )
    if not rows:
        return pd.DataFrame(
            [{"Note": "No saved LSTM model evaluations found for this selection."}]
        )
    return pd.DataFrame(rows)


def generate_stock_csv(
    metadata: dict[str, Any],
    analysis: dict[str, Any],
) -> bytes:
    """Export cleaned daily stock data, returns, and rolling volatility as UTF-8 CSV."""
    output = io.StringIO()
    writer = csv.writer(output)
    ticker = metadata.get("ticker_symbol", "STOCK")
    period_label = metadata.get("period_label", "")
    currency = metadata.get("currency", "USD")

    headers = [
        "Date",
        "Ticker",
        "Currency",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Daily Return %",
        "Cumulative Return %",
        "Rolling Annualized Volatility %",
    ]
    writer.writerow(headers)

    records = analysis.get("daily_records") or []
    if not records:
        writer.writerow([sanitize_cell(f"No data available for {ticker} ({period_label})")])
    else:
        for r in records:
            writer.writerow(
                [
                    r["date"],
                    sanitize_cell(ticker),
                    sanitize_cell(currency),
                    r["open"],
                    r["high"],
                    r["low"],
                    r["close"],
                    r["volume"],
                    r["daily_return_percent"],
                    r["cumulative_return_percent"],
                    r["rolling_volatility_percent"],
                ]
            )
    return output.getvalue().encode("utf-8-sig")


def generate_stock_xlsx(
    metadata: dict[str, Any],
    analysis: dict[str, Any],
    *,
    comparison: dict[str, Any] | None = None,
    predictions: list[dict[str, Any]] | None = None,
) -> bytes:
    """Generate a 6-sheet Excel workbook ready for Excel analysis and Power BI import.

    Sheets:
      1. Historical Data
      2. Daily Returns
      3. Monthly Analysis
      4. Performance Metrics
      5. Stock Comparison
      6. Model Evaluation
    """
    ticker = metadata.get("ticker_symbol", "STOCK")
    company = metadata.get("company_name", ticker)
    currency = metadata.get("currency", "USD")
    period_label = metadata.get("period_label", "")
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    subtitle = f"Ticker: {ticker} ({company}) | Currency: {currency} | Period: {period_label} | Generated: {generated}"

    daily_records = analysis.get("daily_records") or []
    if daily_records:
        hist_df = pd.DataFrame(
            [
                {
                    "Date": r["date"],
                    "Ticker": ticker,
                    "Currency": currency,
                    "Open": r["open"],
                    "High": r["high"],
                    "Low": r["low"],
                    "Close": r["close"],
                    "Volume": r["volume"],
                }
                for r in daily_records
            ]
        )
        returns_df = pd.DataFrame(
            [
                {
                    "Date": r["date"],
                    "Ticker": ticker,
                    "Close": r["close"],
                    "Daily Return %": r["daily_return_percent"],
                    "Cumulative Return %": r["cumulative_return_percent"],
                    "Rolling Annualized Volatility %": r["rolling_volatility_percent"],
                }
                for r in daily_records
            ]
        )
    else:
        hist_df = pd.DataFrame([{"Note": "No historical records available."}])
        returns_df = pd.DataFrame([{"Note": "No return records available."}])

    monthly_rows = analysis.get("monthly_returns") or []
    if monthly_rows:
        monthly_df = pd.DataFrame(
            [
                {
                    "Month": m["period"],
                    "Month End Date": m["end_date"],
                    "Ticker": ticker,
                    "Closing Price": m["close"],
                    "Monthly Return %": m["return_percent"],
                }
                for m in monthly_rows
            ]
        )
    else:
        monthly_df = pd.DataFrame([{"Note": "Insufficient history for monthly returns."}])

    m = analysis.get("metrics") or {}
    quality = metadata.get("data_quality") or {}
    metrics_rows = [
        {"Metric": "Ticker Symbol", "Value": ticker},
        {"Metric": "Company Name", "Value": company},
        {"Metric": "Currency", "Value": currency},
        {"Metric": "Start Date", "Value": m.get("start_date", "")},
        {"Metric": "End Date", "Value": m.get("end_date", "")},
        {"Metric": "Trading Records", "Value": m.get("total_records", 0)},
        {"Metric": "Starting Close Price", "Value": m.get("start_close")},
        {"Metric": "Latest Close Price", "Value": m.get("latest_close")},
        {"Metric": "Average Close Price", "Value": m.get("avg_close")},
        {"Metric": "Maximum Close Price", "Value": m.get("max_close")},
        {"Metric": "Minimum Close Price", "Value": m.get("min_close")},
        {"Metric": "Cumulative Return %", "Value": m.get("cumulative_return_percent")},
        {"Metric": "Latest Weekly Return %", "Value": m.get("latest_weekly_return")},
        {"Metric": "Latest Monthly Return %", "Value": m.get("latest_monthly_return")},
        {"Metric": "Latest Yearly Return %", "Value": m.get("latest_yearly_return")},
        {"Metric": "Average Daily Return %", "Value": m.get("avg_daily_return_percent")},
        {"Metric": "Daily Volatility %", "Value": m.get("daily_volatility_percent")},
        {"Metric": "Annualized Volatility %", "Value": m.get("annualized_volatility_percent")},
        {"Metric": "Average Daily Volume", "Value": m.get("avg_volume")},
        {"Metric": "Positive Days / Win Rate %", "Value": m.get("win_rate_percent")},
        {
            "Metric": "Best Daily Return %",
            "Value": (m.get("best_day") or {}).get("return_percent"),
        },
        {
            "Metric": "Worst Daily Return %",
            "Value": (m.get("worst_day") or {}).get("return_percent"),
        },
        {"Metric": "Adjusted Prices (Splits/Dividends)", "Value": "Yes" if metadata.get("price_adjusted") else "No"},
        {"Metric": "Duplicate Dates Removed", "Value": quality.get("duplicate_dates_removed", 0)},
        {"Metric": "Missing Close Rows Removed", "Value": quality.get("missing_close_removed", 0)},
    ]
    metrics_df = pd.DataFrame(metrics_rows)

    if comparison and comparison.get("summary"):
        comp_df = pd.DataFrame(
            [
                {
                    "Ticker": row["symbol"],
                    "Company": row["company_name"],
                    "Currency": row["currency"],
                    "Start Close": row["start_close"],
                    "Latest Close": row["latest_close"],
                    "Average Close": row["avg_close"],
                    "Cumulative Return %": row["cumulative_return_percent"],
                    "Daily Volatility %": row["daily_volatility_percent"],
                    "Annualized Volatility %": row["annualized_volatility_percent"],
                    "Average Volume": row["avg_volume"],
                    "Best Day %": row["best_day_percent"],
                    "Worst Day %": row["worst_day_percent"],
                }
                for row in comparison["summary"]
            ]
        )
    else:
        comp_df = pd.DataFrame(
            [{"Note": "Use the Stock Comparison export to populate multi-stock comparison metrics."}]
        )

    eval_df = _model_eval_df(predictions)

    sheets = [
        ("Historical Data", hist_df, f"StockPrediction — Historical Data ({ticker})"),
        ("Daily Returns", returns_df, f"StockPrediction — Daily Returns & Volatility ({ticker})"),
        ("Monthly Analysis", monthly_df, f"StockPrediction — Monthly Return Analysis ({ticker})"),
        ("Performance Metrics", metrics_df, f"StockPrediction — Performance Metrics Summary ({ticker})"),
        ("Stock Comparison", comp_df, "StockPrediction — Multi-Stock Comparison"),
        ("Model Evaluation", eval_df, f"StockPrediction — LSTM Model Evaluation ({ticker})"),
    ]

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, df, sheet_title in sheets:
            clean_df = _sanitize_dataframe(df)
            clean_df.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            _style_sheet(ws, sheet_title, subtitle, header_row=3)
            _apply_number_formats(ws, header_row=3)
    buffer.seek(0)
    return buffer.getvalue()


def generate_comparison_csv(comparison: dict[str, Any]) -> bytes:
    """Export aligned multi-stock comparison time series as UTF-8 CSV."""
    records = comparison.get("aligned_records") or []
    output = io.StringIO()
    if not records:
        writer = csv.writer(output)
        writer.writerow(["Note"])
        writer.writerow(["No overlapping comparison records available."])
        return output.getvalue().encode("utf-8-sig")

    fieldnames = list(records[0].keys())
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for row in records:
        writer.writerow({k: sanitize_cell(v) for k, v in row.items()})
    return output.getvalue().encode("utf-8-sig")


def generate_comparison_xlsx(
    comparison: dict[str, Any],
    predictions: list[dict[str, Any]] | None = None,
) -> bytes:
    """Export aligned multi-stock comparison, summary metrics, and LSTM evaluations as XLSX."""
    symbols_txt = ", ".join(comparison.get("symbols") or [])
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    subtitle = (
        f"Stocks: {symbols_txt} | Aligned Period: {comparison.get('start_date', '')} to "
        f"{comparison.get('end_date', '')} | Generated: {generated}"
    )

    summary_rows = comparison.get("summary") or []
    summary_df = (
        pd.DataFrame(
            [
                {
                    "Ticker": r["symbol"],
                    "Company": r["company_name"],
                    "Currency": r["currency"],
                    "Start Close": r["start_close"],
                    "Latest Close": r["latest_close"],
                    "Average Close": r["avg_close"],
                    "Max Close": r["max_close"],
                    "Min Close": r["min_close"],
                    "Cumulative Return %": r["cumulative_return_percent"],
                    "Avg Daily Return %": r["avg_daily_return_percent"],
                    "Daily Volatility %": r["daily_volatility_percent"],
                    "Annualized Volatility %": r["annualized_volatility_percent"],
                    "Average Volume": r["avg_volume"],
                    "Best Day %": r["best_day_percent"],
                    "Worst Day %": r["worst_day_percent"],
                }
                for r in summary_rows
            ]
        )
        if summary_rows
        else pd.DataFrame([{"Note": "No comparison summary data available."}])
    )

    aligned_records = comparison.get("aligned_records") or []
    aligned_df = (
        pd.DataFrame(aligned_records)
        if aligned_records
        else pd.DataFrame([{"Note": "No aligned time-series data available."}])
    )

    eval_df = _model_eval_df(predictions)

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, df, title in [
            ("Comparison Summary", summary_df, "StockPrediction — Multi-Stock Performance Summary"),
            ("Stock Comparison", aligned_df, "StockPrediction — Aligned Normalized & Daily Series"),
            ("Model Evaluation", eval_df, "StockPrediction — LSTM Model Evaluation"),
        ]:
            clean_df = _sanitize_dataframe(df)
            clean_df.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            _style_sheet(ws, title, subtitle, header_row=3)
            _apply_number_formats(ws, header_row=3)
    buffer.seek(0)
    return buffer.getvalue()
