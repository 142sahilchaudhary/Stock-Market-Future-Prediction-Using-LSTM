"""User profile, settings, password change, and activity audit log routes."""

from __future__ import annotations

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from auth.forms import ChangePasswordForm, UpdateProfileForm
from auth.services import AuthError, change_user_password, update_user_profile
from database.collections import PredictionRepository, UserActivityRepository

profile_bp = Blueprint("profile", __name__)


@profile_bp.route("/profile", methods=["GET"])
@login_required
def index():
    profile_form = UpdateProfileForm(
        full_name=current_user.full_name,
        username=current_user.username,
        email=current_user.email,
    )
    password_form = ChangePasswordForm()

    stats = PredictionRepository.get_user_dashboard_stats(current_user.id)
    page = request.args.get("page", 1, type=int)
    activity_page = UserActivityRepository.list_for_user(current_user.id, page=page, per_page=10)

    return render_template(
        "profile.html",
        profile_form=profile_form,
        password_form=password_form,
        stats=stats,
        activity_page=activity_page,
    )


@profile_bp.route("/profile/update", methods=["POST"])
@login_required
def update():
    profile_form = UpdateProfileForm()
    password_form = ChangePasswordForm()
    if profile_form.validate_on_submit():
        try:
            update_user_profile(
                current_user,
                full_name=profile_form.full_name.data,
                username=profile_form.username.data,
                email=profile_form.email.data,
            )
            flash("Profile details updated successfully.", "success")
            return redirect(url_for("profile.index"))
        except AuthError as exc:
            flash(str(exc), "danger")
    else:
        for errs in profile_form.errors.values():
            for err in errs:
                flash(err, "danger")

    stats = PredictionRepository.get_user_dashboard_stats(current_user.id)
    activity_page = UserActivityRepository.list_for_user(current_user.id, page=1, per_page=10)
    return render_template(
        "profile.html",
        profile_form=profile_form,
        password_form=password_form,
        stats=stats,
        activity_page=activity_page,
    ), 400


@profile_bp.route("/profile/change-password", methods=["POST"])
@login_required
def change_password():
    password_form = ChangePasswordForm()
    profile_form = UpdateProfileForm(
        full_name=current_user.full_name,
        username=current_user.username,
        email=current_user.email,
    )
    if password_form.validate_on_submit():
        try:
            change_user_password(
                current_user,
                current_password=password_form.current_password.data,
                new_password=password_form.new_password.data,
            )
            flash("Your password has been updated securely.", "success")
            return redirect(url_for("profile.index"))
        except AuthError as exc:
            flash(str(exc), "danger")
    else:
        for errs in password_form.errors.values():
            for err in errs:
                flash(err, "danger")

    stats = PredictionRepository.get_user_dashboard_stats(current_user.id)
    activity_page = UserActivityRepository.list_for_user(current_user.id, page=1, per_page=10)
    return render_template(
        "profile.html",
        profile_form=profile_form,
        password_form=password_form,
        stats=stats,
        activity_page=activity_page,
    ), 400
