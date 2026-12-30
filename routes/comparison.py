"""Multiple Stock Comparison (2 to 5 tickers) and aligned comparison exports."""

from __future__ import annotations

import io
import re

from flask import Blueprint, flash, redirect, render_template, request, send_file, url_for
from flask_login import current_user, login_required

from database.collections import PredictionRepository, UserActivityRepository
from services.analytics import compute_stock_comparison
from services.export_service import generate_comparison_csv, generate_comparison_xlsx
from services.report_service import generate_comparison_pdf
from services.stock_data import PERIOD_OPTIONS, POPULAR_TICKERS, StockDataError, fetch_stock_history

comparison_bp = Blueprint("comparison", __name__)

DEFAULT_COMPARE_SYMBOLS = ["RELIANCE.NS", "TCS.NS", "INFY.NS"]


def _parse_symbols(raw: str | None) -> list[str]:
    if not raw:
        return list(DEFAULT_COMPARE_SYMBOLS)
    tokens = [t.strip().upper() for t in re.split(r"[,;\s]+", raw) if t.strip()]
    deduped: list[str] = []
    for tok in tokens:
        if tok not in deduped:
            deduped.append(tok)
    return deduped


def _load_comparison(
    symbols: list[str],
    period: str,
    start_date: str | None,
    end_date: str | None,
) -> tuple[dict, list[str]]:
    if len(symbols) < 2:
        raise ValueError("Please enter at least 2 distinct stock ticker symbols to compare.")
    if len(symbols) > 5:
        raise ValueError("You can compare a maximum of 5 stocks at once.")

    datasets = {}
    errors: list[str] = []
    for sym in symbols:
        try:
            df, meta = fetch_stock_history(
                sym, period, start_date=start_date or None, end_date=end_date or None
            )
            datasets[meta["ticker_symbol"]] = (df, meta)
        except StockDataError as exc:
            errors.append(f"{sym}: {exc}")

    if len(datasets) < 2:
        msg = "Could not load at least 2 valid stocks for comparison."
        if errors:
            msg += " " + " | ".join(errors)
        raise ValueError(msg)

    comparison = compute_stock_comparison(datasets)
    return comparison, errors


def _user_predictions_for_symbols(user_id: str, symbols: list[str]) -> list[dict]:
    preds = []
    for sym in symbols:
        page = PredictionRepository.list_for_user(user_id, ticker=sym, page=1, per_page=5)
        for p in page["items"]:
            if p.get("ticker_symbol") == sym:
                preds.append(p)
    return preds


@comparison_bp.route("/comparison")
@login_required
def index():
    raw_symbols = request.args.get("symbols", "")
    period = (request.args.get("period") or "1y").strip().lower()
    start_date = (request.args.get("start_date") or "").strip()
    end_date = (request.args.get("end_date") or "").strip()

    symbols = _parse_symbols(raw_symbols)
    comparison = None
    warnings: list[str] = []
    error_message = None

    try:
        comparison, warnings = _load_comparison(symbols, period, start_date or None, end_date or None)
        UserActivityRepository.log(
            current_user.id,
            "STOCK_COMPARISON",
            f"Compared {', '.join(comparison['symbols'])} ({comparison['start_date']} to {comparison['end_date']}).",
        )
    except ValueError as exc:
        error_message = str(exc)

    return render_template(
        "stock_comparison.html",
        symbols_input=",".join(symbols),
        symbols=symbols,
        period=period,
        start_date=start_date,
        end_date=end_date,
        period_options=PERIOD_OPTIONS,
        popular_tickers=POPULAR_TICKERS,
        comparison=comparison,
        warnings=warnings,
        error_message=error_message,
    )


@comparison_bp.route("/exports/comparison/csv")
@login_required
def export_csv():
    symbols = _parse_symbols(request.args.get("symbols", ""))
    period = (request.args.get("period") or "1y").strip().lower()
    start_date = (request.args.get("start_date") or "").strip()
    end_date = (request.args.get("end_date") or "").strip()
    try:
        comparison, _ = _load_comparison(symbols, period, start_date or None, end_date or None)
    except ValueError as exc:
        flash(str(exc), "danger")
        return redirect(url_for("comparison.index"))

    data = generate_comparison_csv(comparison)
    UserActivityRepository.log(
        current_user.id, "EXPORT_CSV", f"Exported comparison CSV ({', '.join(comparison['symbols'])})."
    )
    fname = f"StockPrediction_Comparison_{len(comparison['symbols'])}stocks.csv"
    return send_file(io.BytesIO(data), mimetype="text/csv", as_attachment=True, download_name=fname)


@comparison_bp.route("/exports/comparison/xlsx")
@login_required
def export_xlsx():
    symbols = _parse_symbols(request.args.get("symbols", ""))
    period = (request.args.get("period") or "1y").strip().lower()
    start_date = (request.args.get("start_date") or "").strip()
    end_date = (request.args.get("end_date") or "").strip()
    try:
        comparison, _ = _load_comparison(symbols, period, start_date or None, end_date or None)
    except ValueError as exc:
        flash(str(exc), "danger")
        return redirect(url_for("comparison.index"))

    preds = _user_predictions_for_symbols(current_user.id, comparison["symbols"])
    data = generate_comparison_xlsx(comparison, predictions=preds)
    UserActivityRepository.log(
        current_user.id, "EXPORT_XLSX", f"Exported comparison XLSX ({', '.join(comparison['symbols'])})."
    )
    fname = f"StockPrediction_Comparison_{len(comparison['symbols'])}stocks.xlsx"
    return send_file(
        io.BytesIO(data),
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name=fname,
    )


@comparison_bp.route("/exports/comparison/pdf")
@login_required
def export_pdf():
    symbols = _parse_symbols(request.args.get("symbols", ""))
    period = (request.args.get("period") or "1y").strip().lower()
    start_date = (request.args.get("start_date") or "").strip()
    end_date = (request.args.get("end_date") or "").strip()
    try:
        comparison, _ = _load_comparison(symbols, period, start_date or None, end_date or None)
    except ValueError as exc:
        flash(str(exc), "danger")
        return redirect(url_for("comparison.index"))

    pdf_bytes = generate_comparison_pdf(comparison)
    UserActivityRepository.log(
        current_user.id, "PDF_DOWNLOADED", f"Downloaded comparison PDF ({', '.join(comparison['symbols'])})."
    )
    fname = f"StockPrediction_Comparison_{len(comparison['symbols'])}stocks.pdf"
    return send_file(io.BytesIO(pdf_bytes), mimetype="application/pdf", as_attachment=True, download_name=fname)
