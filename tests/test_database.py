"""Tests for MongoDB connectivity, unique indexes, pagination, and user isolation."""

from __future__ import annotations

import pytest
from pymongo.errors import DuplicateKeyError
from werkzeug.security import generate_password_hash

from database.collections import (
    PredictionRepository,
    StockRepository,
    UserRepository,
)
from database.mongodb import get_db


def test_mongodb_ping_and_health_endpoint(client):
    db = get_db()
    assert db.name == "stockvision_ai_test"
    assert db.command("ping")["ok"] == 1

    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["engine"] == "mongodb"
    assert data["status"] == "ok"


def test_required_indexes_exist():
    db = get_db()
    user_indexes = db.users.index_information()
    assert user_indexes["uq_users_username"]["unique"] is True
    assert user_indexes["uq_users_email"]["unique"] is True

    stock_indexes = db.stocks.index_information()
    assert stock_indexes["uq_stocks_ticker"]["unique"] is True

    rl_indexes = db.rate_limits.index_information()
    assert rl_indexes["ttl_rate_limits_expiry"]["expireAfterSeconds"] == 0


def test_unique_username_and_email_enforced():
    pw = generate_password_hash("StrongPass9")
    UserRepository.create("User One", "uniqueuser", "one@example.com", pw)

    with pytest.raises(DuplicateKeyError):
        UserRepository.create("User Two", "uniqueuser", "two@example.com", pw)

    with pytest.raises(DuplicateKeyError):
        UserRepository.create("User Three", "otheruser", "one@example.com", pw)


def test_stock_upsert_avoids_duplicates():
    s1 = StockRepository.upsert("AAPL", "Apple Inc.", "NMS")
    s2 = StockRepository.upsert("aapl", "Apple Incorporated", "NASDAQ")
    assert s1["_id"] == s2["_id"]
    assert get_db().stocks.count_documents({"ticker_symbol": "AAPL"}) == 1


def test_prediction_user_isolation_and_pagination():
    pw = generate_password_hash("StrongPass9")
    u1 = UserRepository.create("Alice", "alice_db", "alice_db@example.com", pw)
    u2 = UserRepository.create("Bob", "bob_db", "bob_db@example.com", pw)

    created_ids = []
    for i in range(12):
        doc = PredictionRepository.create(
            {
                "user_id": u1["_id"],
                "ticker_symbol": "AAPL",
                "current_price": 180.0 + i,
                "predicted_prices": [182.0 + i],
                "predicted_change_percent": 1.1,
                "forecast_horizon": 1,
                "model_name": "LSTM-2L-64U",
            }
        )
        created_ids.append(doc["_id"])

    # Pagination works for owner
    p1 = PredictionRepository.list_for_user(u1["_id"], page=1, per_page=5)
    assert p1["total"] == 12
    assert len(p1["items"]) == 5
    assert p1["pages"] == 3
    assert p1["has_next"] is True

    # Cross-user access strictly blocked
    assert PredictionRepository.find_user_prediction(u2["_id"], created_ids[0]) is None
    assert PredictionRepository.delete_user_prediction(u2["_id"], created_ids[0]) is False
    assert PredictionRepository.list_for_user(u2["_id"])["total"] == 0
