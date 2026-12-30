"""Shared pytest fixtures using an isolated MongoDB test database."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app import create_app
from database.mongodb import close_db, get_client, get_db


@pytest.fixture(scope="session")
def app():
    application = create_app("testing", init_db=True)
    yield application
    # Drop ONLY the isolated test database after the session
    client = get_client(application.config["MONGODB_URI"])
    client.drop_database(application.config["MONGODB_DB_NAME"])
    close_db()


@pytest.fixture(autouse=True)
def clean_collections(app):
    """Ensure every test starts with clean collections in stockvision_ai_test."""
    db = get_db()
    for name in (
        "users",
        "stocks",
        "predictions",
        "prediction_history",
        "model_training_history",
        "user_activity",
        "rate_limits",
    ):
        db[name].delete_many({})
    yield


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def sample_ohlcv_df():
    """Deterministic synthetic OHLCV DataFrame strictly for unit tests (never used in app runtime)."""
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2025-01-02", periods=160)
    steps = rng.normal(loc=0.15, scale=1.4, size=len(dates))
    close = np.maximum(20.0, 150.0 + np.cumsum(steps))
    open_ = close + rng.normal(0.0, 0.5, size=len(dates))
    high = np.maximum(open_, close) + np.abs(rng.normal(0.5, 0.4, size=len(dates)))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.5, 0.4, size=len(dates)))
    volume = rng.integers(1_000_000, 10_000_000, size=len(dates))
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


def register_and_login(client, username="alice", email="alice@example.com", password="Password123"):
    resp = client.post(
        "/auth/register",
        data={
            "full_name": f"Test {username.title()}",
            "username": username,
            "email": email,
            "password": password,
            "confirm_password": password,
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200
    return resp
