"""Flask-WTF forms with strict input validation for authentication and profile management."""

from __future__ import annotations

import re

from flask_wtf import FlaskForm
from wtforms import BooleanField, PasswordField, StringField, SubmitField
from wtforms.validators import DataRequired, Email, EqualTo, Length, Regexp, ValidationError

USERNAME_REGEX = r"^[A-Za-z0-9_.-]+$"
PASSWORD_SPECIAL_RE = re.compile(r"[^A-Za-z0-9]")


def _validate_strong_password(form, field) -> None:
    pwd = field.data or ""
    if len(pwd) < 8:
        raise ValidationError("Password must be at least 8 characters long.")
    if not re.search(r"[A-Za-z]", pwd) or not re.search(r"\d", pwd):
        raise ValidationError("Password must contain at least one letter and one number.")


class RegistrationForm(FlaskForm):
    full_name = StringField(
        "Full Name",
        validators=[
            DataRequired(message="Full name is required."),
            Length(min=2, max=120, message="Full name must be between 2 and 120 characters."),
        ],
    )
    username = StringField(
        "Username",
        validators=[
            DataRequired(message="Username is required."),
            Length(min=3, max=32, message="Username must be between 3 and 32 characters."),
            Regexp(
                USERNAME_REGEX,
                message="Username may only contain letters, numbers, underscores, dots, or hyphens.",
            ),
        ],
    )
    email = StringField(
        "Email Address",
        validators=[
            DataRequired(message="Email address is required."),
            Email(message="Please enter a valid email address."),
            Length(max=180),
        ],
    )
    password = PasswordField(
        "Password",
        validators=[
            DataRequired(message="Password is required."),
            Length(min=8, max=128),
            _validate_strong_password,
        ],
    )
    confirm_password = PasswordField(
        "Confirm Password",
        validators=[
            DataRequired(message="Please confirm your password."),
            EqualTo("password", message="Passwords must match."),
        ],
    )
    submit = SubmitField("Create Account")


class LoginForm(FlaskForm):
    identifier = StringField(
        "Email or Username",
        validators=[
            DataRequired(message="Enter your email address or username."),
            Length(min=3, max=180),
        ],
    )
    password = PasswordField(
        "Password",
        validators=[DataRequired(message="Password is required."), Length(max=128)],
    )
    remember = BooleanField("Remember me")
    submit = SubmitField("Sign In")


class ForgotPasswordForm(FlaskForm):
    email = StringField(
        "Registered Email",
        validators=[
            DataRequired(message="Email address is required."),
            Email(message="Please enter a valid email address."),
            Length(max=180),
        ],
    )
    submit = SubmitField("Generate Reset Link")


class ResetPasswordForm(FlaskForm):
    password = PasswordField(
        "New Password",
        validators=[
            DataRequired(message="New password is required."),
            Length(min=8, max=128),
            _validate_strong_password,
        ],
    )
    confirm_password = PasswordField(
        "Confirm New Password",
        validators=[
            DataRequired(message="Please confirm your new password."),
            EqualTo("password", message="Passwords must match."),
        ],
    )
    submit = SubmitField("Reset Password")


class UpdateProfileForm(FlaskForm):
    full_name = StringField(
        "Full Name",
        validators=[
            DataRequired(message="Full name is required."),
            Length(min=2, max=120),
        ],
    )
    username = StringField(
        "Username",
        validators=[
            DataRequired(message="Username is required."),
            Length(min=3, max=32),
            Regexp(
                USERNAME_REGEX,
                message="Username may only contain letters, numbers, underscores, dots, or hyphens.",
            ),
        ],
    )
    email = StringField(
        "Email Address",
        validators=[
            DataRequired(message="Email address is required."),
            Email(message="Please enter a valid email address."),
            Length(max=180),
        ],
    )
    submit = SubmitField("Save Profile")


class ChangePasswordForm(FlaskForm):
    current_password = PasswordField(
        "Current Password",
        validators=[DataRequired(message="Enter your current password.")],
    )
    new_password = PasswordField(
        "New Password",
        validators=[
            DataRequired(message="Enter a new password."),
            Length(min=8, max=128),
            _validate_strong_password,
        ],
    )
    confirm_password = PasswordField(
        "Confirm New Password",
        validators=[
            DataRequired(message="Please confirm your new password."),
            EqualTo("new_password", message="New passwords must match."),
        ],
    )
    submit = SubmitField("Update Password")
