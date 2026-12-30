"""Stock search, market overview, and historical analysis routes."""

from __future__ import annotations

from flask import Blueprint, jsonify, render_template, request
from flask_login import current_user, login_required

from database.collections import PredictionRepository, StockRepository, UserActivityRepository
from services.analytics import compute_historical_stats, compute_performance_analysis
from services.stock_data import (
    PERIOD_OPTIONS,
    POPULAR_TICKERS,
    StockDataError,
    dataframe_to_chart_payload,
    fetch_stock_history,
    search_popular_tickers,
)

stocks_bp = Blueprint("stocks", __name__)


@stocks_bp.route("/stocks")
@login_required
def analysis():
    symbol = (request.args.get("symbol") or "AAPL").strip().upper()
    period = (request.args.get("period") or "1y").strip().lower()
    start_date = (request.args.get("start_date") or "").strip()
    end_date = (request.args.get("end_date") or "").strip()

    metadata = None
    hist_stats = None
    performance = None
    chart_payload = None
    latest_prediction = None
    error_message = None

    try:
        df, metadata = fetch_stock_history(
            symbol,
            period,
            start_date=start_date or None,
            end_date=end_date or None,
        )
        performance = compute_performance_analysis(df)
        hist_stats = performance["metrics"]
        chart_payload = dataframe_to_chart_payload(df)

        # Save deduplicated stock catalog entry in MongoDB
        StockRepository.upsert(
            ticker_symbol=metadata["ticker_symbol"],
            company_name=metadata["company_name"],
            exchange=metadata["exchange"],
            extra={
                "currency": metadata.get("currency"),
                "sector": metadata.get("sector"),
                "industry": metadata.get("industry"),
            },
        )
        UserActivityRepository.log(
            current_user.id,
            "STOCK_ANALYZED",
            f"Viewed {metadata['ticker_symbol']} ({metadata['period_label']}) analysis.",
        )

        # Fetch the user's most recent prediction for this symbol if any
        user_preds = PredictionRepository.list_for_user(
            current_user.id, ticker=metadata["ticker_symbol"], page=1, per_page=1
        )
        if user_preds["items"]:
            cand = user_preds["items"][0]
            if cand.get("ticker_symbol") == metadata["ticker_symbol"]:
                latest_prediction = cand

    except StockDataError as exc:
        error_message = str(exc)

    return render_template(
        "stock_analysis.html",
        symbol=symbol,
        period=period,
        start_date=start_date,
        end_date=end_date,
        period_options=PERIOD_OPTIONS,
        popular_tickers=POPULAR_TICKERS,
        metadata=metadata,
        hist_stats=hist_stats,
        performance=performance,
        chart_payload=chart_payload,
        latest_prediction=latest_prediction,
        error_message=error_message,
    )


@stocks_bp.route("/api/stocks/search")
@login_required
def api_search():
    query = request.args.get("q", "")
    results = search_popular_tickers(query)
    return jsonify({"results": results})


@stocks_bp.route("/api/stocks/history")
@login_required
def api_history():
    symbol = request.args.get("symbol", "").strip().upper()
    period = request.args.get("period", "1y").strip().lower()
    if not symbol:
        return jsonify({"error": "Ticker symbol is required."}), 400
    try:
        df, metadata = fetch_stock_history(symbol, period)
        stats = compute_historical_stats(df)
        chart = dataframe_to_chart_payload(df)
        return jsonify({"metadata": metadata, "stats": stats, "chart": chart})
    except StockDataError as exc:
        return jsonify({"error": str(exc)}), 400
