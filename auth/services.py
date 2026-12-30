"""Authentication business logic using Werkzeug hashing and MongoDB storage."""

from __future__ import annotations

import hashlib
from typing import Any

from flask import current_app
from flask_login import UserMixin
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from pymongo.errors import DuplicateKeyError
from werkzeug.security import check_password_hash, generate_password_hash

from database.collections import UserActivityRepository, UserRepository


class AuthError(ValueError):
    """Raised on authentication, registration, or password reset validation failures."""


class AuthUser(UserMixin):
    """Flask-Login user model backed by a MongoDB ``users`` document."""

    def __init__(self, doc: dict[str, Any]) -> None:
        self.id = str(doc["_id"])
        self.object_id = doc["_id"]
        self.full_name = doc.get("full_name", "")
        self.username = doc.get("username", "")
        self.email = doc.get("email", "")
        self.password_hash = doc.get("password_hash", "")
        self.created_at = doc.get("created_at")
        self.updated_at = doc.get("updated_at")
        self.avatar_url = doc.get("avatar_url") or None
        self.avatar_public_id = doc.get("avatar_public_id") or None
        self.avatar_storage = doc.get("avatar_storage") or None
        self.avatar_updated_at = doc.get("avatar_updated_at")
        self._is_active = bool(doc.get("is_active", True))

    @property
    def is_active(self) -> bool:
        return self._is_active

    def get_id(self) -> str:
        return self.id

    def check_password(self, raw_password: str) -> bool:
        return check_password_hash(self.password_hash, raw_password)


def hash_password(raw_password: str) -> str:
    """Hash a password using Werkzeug's PBKDF2/scrypt password hasher."""
    return generate_password_hash(raw_password)


def load_user_by_id(user_id: str) -> AuthUser | None:
    """Load an active user from MongoDB for Flask-Login's user_loader."""
    doc = UserRepository.find_by_id(user_id)
    if not doc or not doc.get("is_active", True):
        return None
    return AuthUser(doc)


def register_user(full_name: str, username: str, email: str, password: str) -> AuthUser:
    """Create a new user in MongoDB after enforcing unique username & email."""
    clean_username = username.strip().lower()
    clean_email = email.strip().lower()

    if UserRepository.find_by_username(clean_username):
        raise AuthError("That username is already registered. Please choose another.")
    if UserRepository.find_by_email(clean_email):
        raise AuthError("An account with that email address already exists.")

    pw_hash = hash_password(password)
    try:
        doc = UserRepository.create(
            full_name=full_name,
            username=clean_username,
            email=clean_email,
            password_hash=pw_hash,
        )
    except DuplicateKeyError as exc:
        raise AuthError("Username or email is already registered.") from exc

    UserActivityRepository.log(
        doc["_id"], "ACCOUNT_CREATED", f"Account registered for @{clean_username}."
    )
    return AuthUser(doc)


def authenticate_user(identifier: str, password: str) -> AuthUser | None:
    """Verify user credentials by username or email against Werkzeug password hash."""
    doc = UserRepository.find_by_identifier(identifier)
    if not doc or not doc.get("is_active", True):
        return None
    if not check_password_hash(doc.get("password_hash", ""), password):
        return None
    return AuthUser(doc)


def _serializer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(current_app.config["SECRET_KEY"], salt="stockvision-password-reset")


def _password_fingerprint(password_hash: str) -> str:
    return hashlib.sha256(password_hash.encode("utf-8")).hexdigest()[:16]


def generate_password_reset_token(email: str) -> str | None:
    """Generate a signed, single-use reset token bound to the current password hash."""
    doc = UserRepository.find_by_email(email)
    if not doc or not doc.get("is_active", True):
        return None
    payload = {
        "uid": str(doc["_id"]),
        "pwh": _password_fingerprint(doc.get("password_hash", "")),
    }
    return _serializer().dumps(payload)


def verify_password_reset_token(token: str) -> AuthUser | None:
    """Validate signature, expiry, and single-use password fingerprint of a reset token."""
    max_age = int(current_app.config.get("RESET_TOKEN_MAX_AGE", 1800))
    try:
        data = _serializer().loads(token, max_age=max_age)
    except (BadSignature, SignatureExpired):
        return None

    uid = data.get("uid")
    pwh = data.get("pwh")
    if not uid or not pwh:
        return None

    doc = UserRepository.find_by_id(uid)
    if not doc or not doc.get("is_active", True):
        return None
    if _password_fingerprint(doc.get("password_hash", "")) != pwh:
        return None
    return AuthUser(doc)


def reset_user_password(user: AuthUser, new_password: str) -> None:
    """Update a user's hashed password and record the activity."""
    UserRepository.update_password(user.id, hash_password(new_password))
    UserActivityRepository.log(user.id, "PASSWORD_RESET", "Password was reset successfully.")


def update_user_profile(user: AuthUser, full_name: str, username: str, email: str) -> None:
    """Update profile info while preventing collisions with other users."""
    clean_username = username.strip().lower()
    clean_email = email.strip().lower()

    existing_username = UserRepository.find_by_username(clean_username)
    if existing_username and str(existing_username["_id"]) != user.id:
        raise AuthError("That username is already taken by another account.")

    existing_email = UserRepository.find_by_email(clean_email)
    if existing_email and str(existing_email["_id"]) != user.id:
        raise AuthError("That email address is already registered to another account.")

    try:
        UserRepository.update_profile(
            user.id, full_name=full_name, username=clean_username, email=clean_email
        )
    except DuplicateKeyError as exc:
        raise AuthError("Username or email is already in use.") from exc

    UserActivityRepository.log(user.id, "PROFILE_UPDATED", "Profile details updated.")


def change_user_password(user: AuthUser, current_password: str, new_password: str) -> None:
    """Verify current password before updating to a new hashed password."""
    if not user.check_password(current_password):
        raise AuthError("Your current password is incorrect.")
    if current_password == new_password:
        raise AuthError("New password must be different from your current password.")
    UserRepository.update_password(user.id, hash_password(new_password))
    UserActivityRepository.log(user.id, "PASSWORD_CHANGED", "Account password changed.")
