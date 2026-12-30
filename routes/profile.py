"""User profile, settings, password change, and activity audit log routes."""

from __future__ import annotations

from flask import Blueprint, flash, jsonify, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from auth.forms import ChangePasswordForm, UpdateProfileForm
from auth.services import AuthError, change_user_password, update_user_profile
from database.collections import PredictionRepository, UserActivityRepository, UserRepository
from services.avatar_service import (
    AvatarError,
    delete_stored_avatar,
    is_cloudinary_configured,
    upload_avatar_bytes,
    validate_and_optimize_avatar,
)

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
        cloud_storage_ready=is_cloudinary_configured(),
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
        cloud_storage_ready=is_cloudinary_configured(),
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
        cloud_storage_ready=is_cloudinary_configured(),
    ), 400


def _wants_json() -> bool:
    return (
        request.headers.get("X-Requested-With") == "XMLHttpRequest"
        or "application/json" in (request.headers.get("Accept") or "")
    )


@profile_bp.route("/profile/avatar", methods=["POST"])
@login_required
def upload_avatar():
    """Validate, optimize, store, and save the authenticated user's profile photo."""
    file_obj = request.files.get("avatar")
    previous_public_id = current_user.avatar_public_id
    previous_storage = current_user.avatar_storage

    try:
        image_bytes, width, height = validate_and_optimize_avatar(file_obj)
        stored = upload_avatar_bytes(current_user.id, image_bytes)
    except AvatarError as exc:
        if _wants_json():
            return jsonify({"error": str(exc)}), 400
        flash(str(exc), "danger")
        return redirect(url_for("profile.index"))

    saved = UserRepository.update_avatar(
        current_user.id,
        avatar_url=stored["avatar_url"],
        avatar_public_id=stored["avatar_public_id"],
        avatar_storage=stored["avatar_storage"],
        avatar_size_bytes=stored.get("avatar_size_bytes"),
        avatar_width=width,
        avatar_height=height,
    )
    if not saved:
        # Roll back newly uploaded asset if DB update failed
        delete_stored_avatar(stored["avatar_public_id"], stored["avatar_storage"])
        msg = "Could not save profile photo metadata. Please try again."
        if _wants_json():
            return jsonify({"error": msg}), 500
        flash(msg, "danger")
        return redirect(url_for("profile.index"))

    # Clean up previous avatar AFTER the new URL is safely committed in MongoDB
    if previous_public_id and previous_public_id != stored["avatar_public_id"]:
        delete_stored_avatar(previous_public_id, previous_storage)

    action = "AVATAR_REPLACED" if previous_public_id else "AVATAR_UPLOADED"
    UserActivityRepository.log(
        current_user.id,
        action,
        f"Profile photo {'replaced' if previous_public_id else 'uploaded'} ({stored['avatar_storage']}).",
    )

    msg = "Profile photo updated successfully."
    if _wants_json():
        return jsonify({"message": msg, "avatar_url": stored["avatar_url"], "storage": stored["avatar_storage"]}), 200
    flash(msg, "success")
    return redirect(url_for("profile.index"))


@profile_bp.route("/profile/avatar/delete", methods=["POST"])
@login_required
def delete_avatar():
    """Remove the authenticated user's profile photo and clean up stored asset."""
    previous_public_id = current_user.avatar_public_id
    previous_storage = current_user.avatar_storage

    UserRepository.clear_avatar(current_user.id)
    if previous_public_id:
        delete_stored_avatar(previous_public_id, previous_storage)
        UserActivityRepository.log(
            current_user.id, "AVATAR_REMOVED", "Profile photo removed; reverted to default avatar."
        )

    default_url = url_for("static", filename="images/default-avatar.svg")
    msg = "Profile photo removed."
    if _wants_json():
        return jsonify({"message": msg, "avatar_url": default_url}), 200
    flash(msg, "info")
    return redirect(url_for("profile.index"))
