"""Reports Hub and authenticated single-stock CSV / Excel XLSX / PDF exports."""

from __future__ import annotations

import io
import re

from flask import Blueprint, flash, redirect, render_template, request, send_file, url_for
from flask_login import current_user, login_required

from database.collections import PredictionRepository, UserActivityRepository
from services.analytics import compute_performance_analysis
from services.export_service import generate_stock_csv, generate_stock_xlsx
from services.report_service import generate_stock_analysis_pdf
from services.stock_data import PERIOD_OPTIONS, POPULAR_TICKERS, StockDataError, fetch_stock_history

reports_bp = Blueprint("reports", __name__)


def _safe_filename_part(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip().upper())[:24] or "STOCK"


def _load_stock_bundle(symbol: str, period: str, start_date: str | None, end_date: str | None):
    df, metadata = fetch_stock_history(
        symbol, period, start_date=start_date or None, end_date=end_date or None
    )
    analysis = compute_performance_analysis(df)
    preds_page = PredictionRepository.list_for_user(
        current_user.id, ticker=metadata["ticker_symbol"], page=1, per_page=10
    )
    exact_preds = [
        p for p in preds_page["items"] if p.get("ticker_symbol") == metadata["ticker_symbol"]
    ]
    return metadata, analysis, exact_preds


@reports_bp.route("/reports")
@login_required
def index():
    recent_predictions = PredictionRepository.list_for_user(current_user.id, page=1, per_page=8)["items"]
    return render_template(
        "reports.html",
        period_options=PERIOD_OPTIONS,
        popular_tickers=POPULAR_TICKERS,
        recent_predictions=recent_predictions,
    )


@reports_bp.route("/exports/stock/csv")
@login_required
def export_stock_csv():
    symbol = (request.args.get("symbol") or "AAPL").strip().upper()
    period = (request.args.get("period") or "1y").strip().lower()
    start_date = (request.args.get("start_date") or "").strip()
    end_date = (request.args.get("end_date") or "").strip()
    try:
        metadata, analysis, _ = _load_stock_bundle(symbol, period, start_date or None, end_date or None)
    except (StockDataError, ValueError) as exc:
        flash(str(exc), "danger")
        return redirect(url_for("reports.index"))

    data = generate_stock_csv(metadata, analysis)
    UserActivityRepository.log(
        current_user.id, "EXPORT_CSV", f"Exported {metadata['ticker_symbol']} CSV dataset."
    )
    fname = f"StockPrediction_{_safe_filename_part(metadata['ticker_symbol'])}_{period}.csv"
    return send_file(io.BytesIO(data), mimetype="text/csv", as_attachment=True, download_name=fname)


@reports_bp.route("/exports/stock/xlsx")
@login_required
def export_stock_xlsx():
    symbol = (request.args.get("symbol") or "AAPL").strip().upper()
    period = (request.args.get("period") or "1y").strip().lower()
    start_date = (request.args.get("start_date") or "").strip()
    end_date = (request.args.get("end_date") or "").strip()
    try:
        metadata, analysis, preds = _load_stock_bundle(symbol, period, start_date or None, end_date or None)
    except (StockDataError, ValueError) as exc:
        flash(str(exc), "danger")
        return redirect(url_for("reports.index"))

    data = generate_stock_xlsx(metadata, analysis, predictions=preds)
    UserActivityRepository.log(
        current_user.id, "EXPORT_XLSX", f"Exported {metadata['ticker_symbol']} 6-sheet Excel workbook."
    )
    fname = f"StockPrediction_{_safe_filename_part(metadata['ticker_symbol'])}_{period}.xlsx"
    return send_file(
        io.BytesIO(data),
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name=fname,
    )


@reports_bp.route("/exports/stock/pdf")
@login_required
def export_stock_pdf():
    symbol = (request.args.get("symbol") or "AAPL").strip().upper()
    period = (request.args.get("period") or "1y").strip().lower()
    start_date = (request.args.get("start_date") or "").strip()
    end_date = (request.args.get("end_date") or "").strip()
    try:
        metadata, analysis, preds = _load_stock_bundle(symbol, period, start_date or None, end_date or None)
    except (StockDataError, ValueError) as exc:
        flash(str(exc), "danger")
        return redirect(url_for("reports.index"))

    pdf_bytes = generate_stock_analysis_pdf(
        metadata, analysis, latest_prediction=(preds[0] if preds else None)
    )
    UserActivityRepository.log(
        current_user.id, "PDF_DOWNLOADED", f"Downloaded performance PDF for {metadata['ticker_symbol']}."
    )
    fname = f"StockPrediction_Analysis_{_safe_filename_part(metadata['ticker_symbol'])}_{period}.pdf"
    return send_file(io.BytesIO(pdf_bytes), mimetype="application/pdf", as_attachment=True, download_name=fname)
