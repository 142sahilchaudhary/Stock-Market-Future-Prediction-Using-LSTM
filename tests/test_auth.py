"""Tests for registration, password hashing, login, rate limiting, logout, reset, and route guards."""

from __future__ import annotations

from werkzeug.security import check_password_hash

from auth.services import generate_password_reset_token
from database.collections import UserRepository
from tests.conftest import register_and_login


def test_landing_page_renders(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Predict the Future of Stock Markets with" in resp.data
    assert b"StockPrediction" in resp.data
    assert b"StockVision AI" not in resp.data
    assert b"StockPrediction AI" not in resp.data


def test_protected_routes_redirect_when_anonymous(client):
    for path in ("/dashboard", "/stocks", "/predict", "/history", "/profile"):
        resp = client.get(path, follow_redirects=False)
        assert resp.status_code == 302
        assert "/auth/login" in resp.headers["Location"]


def test_registration_and_password_hashing(client):
    register_and_login(client, username="newdev", email="newdev@example.com", password="Password123")
    doc = UserRepository.find_by_username("newdev")
    assert doc is not None
    assert doc["password_hash"] != "Password123"
    assert check_password_hash(doc["password_hash"], "Password123") is True


def test_duplicate_registration_prevented(client):
    register_and_login(client, username="dupuser", email="dup@example.com", password="Password123")
    client.post("/auth/logout")
    resp = client.post(
        "/auth/register",
        data={
            "full_name": "Another",
            "username": "dupuser",
            "email": "dup2@example.com",
            "password": "Password123",
            "confirm_password": "Password123",
        },
        follow_redirects=True,
    )
    assert b"already registered" in resp.data


def test_login_with_email_and_username_and_invalid_login(client):
    register_and_login(client, username="loginuser", email="login@example.com", password="Password123")
    client.post("/auth/logout")

    # Wrong password returns 401
    bad = client.post(
        "/auth/login",
        data={"identifier": "loginuser", "password": "WrongPassword9"},
    )
    assert bad.status_code == 401

    # Login by email succeeds
    ok = client.post(
        "/auth/login",
        data={"identifier": "login@example.com", "password": "Password123"},
        follow_redirects=True,
    )
    assert ok.status_code == 200
    assert b"Analytics Dashboard" in ok.data


def test_login_rate_limiting(client):
    register_and_login(client, username="ratelimit", email="rl@example.com", password="Password123")
    client.post("/auth/logout")

    for _ in range(5):
        r = client.post("/auth/login", data={"identifier": "ratelimit", "password": "BadPassword1"})
        assert r.status_code == 401

    blocked = client.post("/auth/login", data={"identifier": "ratelimit", "password": "Password123"})
    assert blocked.status_code == 429
    assert b"Too many failed login attempts" in blocked.data


def test_password_reset_token_single_use(client, app):
    register_and_login(client, username="resetme", email="resetme@example.com", password="Password123")
    client.post("/auth/logout")

    with app.app_context():
        token = generate_password_reset_token("resetme@example.com")
    assert token is not None

    resp = client.post(
        f"/auth/reset-password/{token}",
        data={"password": "NewPassword456", "confirm_password": "NewPassword456"},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"password has been updated" in resp.data

    # Old password fails, new works
    assert client.post("/auth/login", data={"identifier": "resetme", "password": "Password123"}).status_code == 401
    assert (
        client.post("/auth/login", data={"identifier": "resetme", "password": "NewPassword456"}).status_code
        == 302
    )

    # Reusing the same reset token fails
    client.post("/auth/logout")
    reuse = client.get(f"/auth/reset-password/{token}", follow_redirects=True)
    assert b"invalid or has expired" in reuse.data
