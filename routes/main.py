"""Public routes: landing page and MongoDB health check."""

from __future__ import annotations

from flask import Blueprint, jsonify, render_template

from database.mongodb import get_db
from services.stock_data import POPULAR_TICKERS

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def index():
    return render_template("index.html", popular_tickers=POPULAR_TICKERS[:8])


@main_bp.route("/health")
def health():
    try:
        db = get_db()
        db.command("ping")
        return jsonify({"status": "ok", "database": db.name, "engine": "mongodb"}), 200
    except Exception as exc:
        return jsonify({"status": "error", "detail": str(exc)}), 503
