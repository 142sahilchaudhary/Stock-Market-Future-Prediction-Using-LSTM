"""Flask application factory for StockPrediction."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from flask import Flask, jsonify, render_template, request
from flask_login import LoginManager
from flask_wtf import CSRFProtect
from flask_wtf.csrf import CSRFError

from auth.routes import auth_bp
from auth.services import load_user_by_id
from config import get_config
from database.mongodb import init_mongodb
from routes.comparison import comparison_bp
from routes.dashboard import dashboard_bp
from routes.history import history_bp
from routes.main import main_bp
from routes.predictions import predictions_bp
from routes.profile import profile_bp
from routes.reports import reports_bp
from routes.stocks import stocks_bp

csrf = CSRFProtect()
login_manager = LoginManager()


def _configure_logging(app: Flask) -> None:
    if not app.logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s in %(module)s: %(message)s")
        )
        app.logger.addHandler(handler)
    app.logger.setLevel(logging.INFO if not app.debug else logging.DEBUG)


def _register_template_filters(app: Flask) -> None:
    @app.template_filter("fmt_currency")
    def fmt_currency(value, symbol="$"):
        try:
            return f"{symbol}{float(value):,.2f}"
        except (TypeError, ValueError):
            return f"{symbol}0.00"

    @app.template_filter("fmt_pct")
    def fmt_pct(value):
        try:
            return f"{float(value):+.2f}%"
        except (TypeError, ValueError):
            return "0.00%"

    @app.template_filter("fmt_dt")
    def fmt_dt(value, fmt="%Y-%m-%d %H:%M UTC"):
        if isinstance(value, datetime):
            if value.tzinfo is None:
                value = value.replace(tzinfo=timezone.utc)
            return value.astimezone(timezone.utc).strftime(fmt)
        return str(value or "—")

    @app.template_filter("fmt_int")
    def fmt_int(value):
        try:
            return f"{int(value):,}"
        except (TypeError, ValueError):
            return "0"


def _register_security_headers(app: Flask) -> None:
    @app.after_request
    def add_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if not app.debug:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response


def _register_error_handlers(app: Flask) -> None:
    @app.errorhandler(CSRFError)
    def handle_csrf_error(exc):
        if request.path.startswith("/api/"):
            return jsonify({"error": f"CSRF validation failed: {exc.description}"}), 400
        return render_template("404.html", title="Security Token Expired", message=exc.description), 400

    @app.errorhandler(413)
    def request_too_large(exc):
        msg = "Uploaded file is too large. Please choose an image up to 2 MB."
        if request.path.startswith("/api/") or "application/json" in (request.headers.get("Accept") or ""):
            return jsonify({"error": msg}), 413
        from flask import flash, redirect, url_for
        flash(msg, "danger")
        return redirect(url_for("profile.index"))

    @app.errorhandler(404)
    def not_found(exc):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Requested resource not found."}), 404
        return render_template("404.html"), 404

    @app.errorhandler(500)
    def internal_error(exc):
        app.logger.error("Internal server error: %s", exc)
        if request.path.startswith("/api/"):
            return jsonify({"error": "An internal server error occurred."}), 500
        return render_template("500.html"), 500


def create_app(env_name: str | None = None, *, init_db: bool = True) -> Flask:
    """Create and configure the StockPrediction Flask application."""
    app = Flask(__name__, template_folder="templates", static_folder="static")
    cfg = get_config(env_name)
    app.config.from_object(cfg)

    # Ensure model storage directory exists
    app.config["MODELS_DIR"].mkdir(parents=True, exist_ok=True)

    _configure_logging(app)

    # Initialize extensions
    csrf.init_app(app)
    login_manager.init_app(app)
    login_manager.login_view = "auth.login"
    login_manager.login_message = f"Please sign in to access {app.config['APP_NAME']}."
    login_manager.login_message_category = "warning"
    login_manager.session_protection = "strong"
    login_manager.user_loader(load_user_by_id)

    # Initialize MongoDB (ONLY database)
    if init_db:
        init_mongodb(app, raise_on_error=True)

    # Register blueprints
    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(stocks_bp)
    app.register_blueprint(comparison_bp)
    app.register_blueprint(predictions_bp)
    app.register_blueprint(history_bp)
    app.register_blueprint(reports_bp)
    app.register_blueprint(profile_bp)

    _register_template_filters(app)
    _register_security_headers(app)
    _register_error_handlers(app)

    @app.context_processor
    def inject_globals():
        return {
            "app_name": app.config["APP_NAME"],
            "current_year": datetime.now(timezone.utc).year,
        }

    return app


# Gunicorn WSGI entry point: gunicorn "app:create_app()"
if __name__ == "__main__":
    application = create_app()
    application.run(debug=application.config.get("DEBUG", False))
