"""Prediction history, detailed summary, side-by-side comparison, delete, and PDF export."""

from __future__ import annotations

import io
from datetime import datetime, time, timezone

from flask import Blueprint, abort, flash, redirect, render_template, request, send_file, url_for
from flask_login import current_user, login_required

from database.collections import (
    ModelTrainingRepository,
    PredictionHistoryRepository,
    PredictionRepository,
    UserActivityRepository,
)
from services.report_service import generate_prediction_pdf

history_bp = Blueprint("history", __name__)


def _parse_date(date_str: str | None, end_of_day: bool = False) -> datetime | None:
    if not date_str or not date_str.strip():
        return None
    try:
        dt = datetime.strptime(date_str.strip(), "%Y-%m-%d").date()
        t = time(23, 59, 59, 999999) if end_of_day else time(0, 0, 0)
        return datetime.combine(dt, t, tzinfo=timezone.utc)
    except ValueError:
        return None


@history_bp.route("/history")
@login_required
def list_history():
    ticker = request.args.get("ticker", "").strip()
    date_from_str = request.args.get("date_from", "").strip()
    date_to_str = request.args.get("date_to", "").strip()
    page = request.args.get("page", 1, type=int)

    date_from = _parse_date(date_from_str, end_of_day=False)
    date_to = _parse_date(date_to_str, end_of_day=True)

    pagination = PredictionRepository.list_for_user(
        current_user.id,
        ticker=ticker or None,
        date_from=date_from,
        date_to=date_to,
        page=page,
        per_page=10,
    )

    return render_template(
        "history.html",
        pagination=pagination,
        predictions=pagination["items"],
        filters={"ticker": ticker, "date_from": date_from_str, "date_to": date_to_str},
    )


@history_bp.route("/predictions/<prediction_id>/summary")
@login_required
def summary(prediction_id: str):
    prediction = PredictionRepository.find_user_prediction(current_user.id, prediction_id)
    if prediction is None:
        abort(404)

    history = PredictionHistoryRepository.find_by_prediction_id(current_user.id, prediction["_id"])
    training = ModelTrainingRepository.find_by_prediction_id(current_user.id, prediction["_id"])

    return render_template(
        "summary.html",
        prediction=prediction,
        history=history,
        training=training,
    )


@history_bp.route("/predictions/<prediction_id>/pdf")
@login_required
def download_pdf(prediction_id: str):
    prediction = PredictionRepository.find_user_prediction(current_user.id, prediction_id)
    if prediction is None:
        abort(404)

    history = PredictionHistoryRepository.find_by_prediction_id(current_user.id, prediction["_id"])
    training = ModelTrainingRepository.find_by_prediction_id(current_user.id, prediction["_id"])

    pdf_bytes = generate_prediction_pdf(prediction, history, training)
    UserActivityRepository.log(
        current_user.id,
        "PDF_DOWNLOADED",
        f"Downloaded PDF report for {prediction.get('ticker_symbol', 'STOCK')}.",
    )

    filename = f"StockPrediction_{prediction.get('ticker_symbol', 'report')}_{prediction_id[-6:]}.pdf"
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=filename,
    )


@history_bp.route("/predictions/<prediction_id>/delete", methods=["POST"])
@login_required
def delete(prediction_id: str):
    prediction = PredictionRepository.find_user_prediction(current_user.id, prediction_id)
    if prediction is None:
        flash("Prediction record not found or you do not have permission to delete it.", "danger")
        return redirect(url_for("history.list_history"))

    deleted = PredictionRepository.delete_user_prediction(current_user.id, prediction_id)
    if deleted:
        UserActivityRepository.log(
            current_user.id,
            "PREDICTION_DELETED",
            f"Deleted {prediction.get('ticker_symbol')} ({prediction.get('forecast_horizon')}D) prediction.",
        )
        flash("Prediction deleted successfully.", "success")
    else:
        flash("Could not delete prediction record.", "danger")
    return redirect(url_for("history.list_history"))


@history_bp.route("/history/compare")
@login_required
def compare():
    raw_ids = request.args.getlist("ids")
    if not raw_ids and request.args.get("ids"):
        raw_ids = [x.strip() for x in request.args.get("ids", "").split(",") if x.strip()]

    selected = []
    for pid in raw_ids[:4]:
        pred = PredictionRepository.find_user_prediction(current_user.id, pid)
        if pred:
            training = ModelTrainingRepository.find_by_prediction_id(current_user.id, pred["_id"])
            selected.append({"prediction": pred, "training": training})

    if len(selected) < 2:
        flash("Select at least two predictions from your history to compare.", "warning")
        return redirect(url_for("history.list_history"))

    return render_template("compare.html", items=selected)
