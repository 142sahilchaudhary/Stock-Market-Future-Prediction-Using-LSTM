"""Authentication routes: register, login, logout, forgot & reset password."""

from __future__ import annotations

from urllib.parse import urlparse

from flask import (
    Blueprint,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from flask_login import current_user, login_required, login_user, logout_user

from auth.forms import (
    ForgotPasswordForm,
    LoginForm,
    RegistrationForm,
    ResetPasswordForm,
)
from auth.services import (
    AuthError,
    authenticate_user,
    generate_password_reset_token,
    register_user,
    reset_user_password,
    verify_password_reset_token,
)
from database.collections import UserActivityRepository
from services.rate_limiter import clear_attempts, is_allowed, record_attempt

auth_bp = Blueprint("auth", __name__, url_prefix="/auth")


def _safe_next_url(target: str | None) -> str | None:
    """Allow only relative internal redirects to prevent open-redirect attacks."""
    if not target:
        return None
    parsed = urlparse(target)
    if parsed.scheme or parsed.netloc:
        return None
    if not target.startswith("/"):
        return None
    return target


def _client_rate_key(action: str, identifier: str = "") -> str:
    ip = request.headers.get("X-Forwarded-For", request.remote_addr or "unknown").split(",")[0].strip()
    ident = identifier.strip().lower()[:64]
    return f"{action}:{ip}:{ident}"


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.index"))

    form = RegistrationForm()
    if form.validate_on_submit():
        try:
            user = register_user(
                full_name=form.full_name.data,
                username=form.username.data,
                email=form.email.data,
                password=form.password.data,
            )
            login_user(user)
            session.permanent = True
            flash(f"Welcome to {current_app.config['APP_NAME']}! Your account has been created.", "success")
            return redirect(url_for("dashboard.index"))
        except AuthError as exc:
            flash(str(exc), "danger")

    return render_template("register.html", form=form)


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.index"))

    form = LoginForm()
    if form.validate_on_submit():
        identifier = form.identifier.data.strip().lower()
        max_attempts = int(current_app.config.get("LOGIN_RATE_LIMIT_MAX_ATTEMPTS", 5))
        window_seconds = int(current_app.config.get("LOGIN_RATE_LIMIT_WINDOW_SECONDS", 900))
        rate_key = _client_rate_key("login", identifier)

        allowed, retry_after = is_allowed(rate_key, max_attempts, window_seconds)
        if not allowed:
            mins = max(1, (retry_after + 59) // 60)
            flash(
                f"Too many failed login attempts. Please wait about {mins} minute(s) before trying again.",
                "danger",
            )
            return render_template("login.html", form=form), 429

        user = authenticate_user(identifier, form.password.data)
        if user is None:
            record_attempt(rate_key, window_seconds)
            flash("Invalid username/email or password.", "danger")
            return render_template("login.html", form=form), 401

        clear_attempts(rate_key)
        login_user(user, remember=bool(form.remember.data))
        session.permanent = True
        UserActivityRepository.log(user.id, "LOGIN", f"User signed in to {current_app.config['APP_NAME']}.")
        flash(f"Welcome back, {user.full_name}!", "success")

        next_url = _safe_next_url(request.args.get("next"))
        return redirect(next_url or url_for("dashboard.index"))

    return render_template("login.html", form=form)


@auth_bp.route("/logout", methods=["POST"])
@login_required
def logout():
    UserActivityRepository.log(current_user.id, "LOGOUT", "User signed out.")
    logout_user()
    session.clear()
    flash("You have been signed out securely.", "info")
    return redirect(url_for("main.index"))


@auth_bp.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.index"))

    form = ForgotPasswordForm()
    dev_reset_link = None
    if form.validate_on_submit():
        rate_key = _client_rate_key("forgot", form.email.data)
        allowed, retry_after = is_allowed(rate_key, 5, 600)
        if not allowed:
            flash(f"Too many reset requests. Retry in {max(1, (retry_after + 59)//60)} minute(s).", "danger")
            return render_template("forgot_password.html", form=form), 429

        record_attempt(rate_key, 600)
        token = generate_password_reset_token(form.email.data)
        if token and current_app.config.get("ALLOW_DEV_RESET_LINK", False):
            dev_reset_link = url_for("auth.reset_password", token=token, _external=True)
            flash(
                "Development mode: SMTP is not configured, so your secure one-time reset link is displayed below.",
                "info",
            )
        else:
            flash(
                "If an account matches that email address, password reset instructions have been prepared.",
                "info",
            )

    return render_template("forgot_password.html", form=form, dev_reset_link=dev_reset_link)


@auth_bp.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token: str):
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.index"))

    user = verify_password_reset_token(token)
    if user is None:
        flash("This password reset link is invalid or has expired. Please request a new one.", "danger")
        return redirect(url_for("auth.forgot_password"))

    form = ResetPasswordForm()
    if form.validate_on_submit():
        reset_user_password(user, form.password.data)
        flash("Your password has been updated. Please sign in with your new password.", "success")
        return redirect(url_for("auth.login"))

    return render_template("reset_password.html", form=form, token=token)
