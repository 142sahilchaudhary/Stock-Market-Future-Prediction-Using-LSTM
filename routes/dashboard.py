"""Authenticated main dashboard powered strictly by live MongoDB user records."""

from __future__ import annotations

from flask import Blueprint, render_template
from flask_login import current_user, login_required

from database.collections import (
    ModelTrainingRepository,
    PredictionHistoryRepository,
    PredictionRepository,
    UserActivityRepository,
)
from services.stock_data import POPULAR_TICKERS

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/dashboard")
@login_required
def index():
    stats = PredictionRepository.get_user_dashboard_stats(current_user.id)
    recent_training = ModelTrainingRepository.list_recent_for_user(current_user.id, limit=5)
    activity_page = UserActivityRepository.list_for_user(current_user.id, page=1, per_page=6)

    recent_chart = None
    recent_pred = stats.get("recent_prediction")
    if recent_pred:
        hist_doc = PredictionHistoryRepository.find_by_prediction_id(
            current_user.id, recent_pred["_id"]
        )
        recent_chart = {
            "ticker": recent_pred.get("ticker_symbol"),
            "currency_symbol": recent_pred.get("currency_symbol", "$"),
            "historical_dates": ((hist_doc or {}).get("historical_data") or {}).get("dates", [])[-90:],
            "historical_close": ((hist_doc or {}).get("historical_data") or {}).get("close", [])[-90:],
            "forecast_dates": recent_pred.get("forecast_dates", []),
            "forecast_prices": recent_pred.get("predicted_prices", []),
            "test_dates": ((hist_doc or {}).get("predicted_data") or {}).get("test_dates", []),
            "test_predicted": ((hist_doc or {}).get("predicted_data") or {}).get("test_predicted", []),
        }

    return render_template(
        "dashboard.html",
        stats=stats,
        recent_training=recent_training,
        recent_activity=activity_page["items"],
        recent_chart=recent_chart,
        popular_tickers=POPULAR_TICKERS,
    )
