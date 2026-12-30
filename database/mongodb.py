"""Reusable MongoDB connection management using PyMongo.

StockPrediction uses MongoDB exclusively (Community Server or Atlas).
"""

from __future__ import annotations

import logging
from urllib.parse import urlparse

from flask import Flask
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import (
    CollectionInvalid,
    ConfigurationError,
    ConnectionFailure,
    OperationFailure,
    ServerSelectionTimeoutError,
)

logger = logging.getLogger(__name__)

_client: MongoClient | None = None
_db: Database | None = None
_current_uri: str | None = None
_current_db_name: str | None = None


class MongoDBConnectionError(RuntimeError):
    """Raised when StockPrediction cannot connect to MongoDB."""


def _resolve_db_name(uri: str, explicit_name: str | None = None) -> str:
    """Resolve the database name from explicit config or the connection URI."""
    if explicit_name and explicit_name.strip():
        return explicit_name.strip()
    parsed = urlparse(uri)
    path_name = (parsed.path or "").lstrip("/").split("?")[0]
    return path_name or "stockvision_ai"


def get_client(uri: str | None = None, server_selection_timeout_ms: int = 5000) -> MongoClient:
    """Return a singleton MongoClient for the configured URI."""
    global _client, _current_uri
    target_uri = uri or _current_uri or "mongodb://localhost:27017/stockvision_ai"
    if _client is not None and _current_uri == target_uri:
        return _client

    if _client is not None:
        close_db()

    try:
        _client = MongoClient(
            target_uri,
            serverSelectionTimeoutMS=server_selection_timeout_ms,
            connectTimeoutMS=server_selection_timeout_ms,
            tz_aware=True,
        )
        _current_uri = target_uri
        return _client
    except (ConfigurationError, ValueError) as exc:
        raise MongoDBConnectionError(f"Invalid MongoDB URI configuration: {exc}") from exc


def get_db() -> Database:
    """Return the active PyMongo Database instance."""
    if _db is None:
        raise MongoDBConnectionError(
            "MongoDB has not been initialized. Call init_mongodb(app) or verify_connection() first."
        )
    return _db


def verify_connection(uri: str, db_name: str | None = None, timeout_ms: int = 5000) -> Database:
    """Connect to MongoDB, verify with a ping command, and cache the database handle."""
    global _db, _current_db_name
    client = get_client(uri, server_selection_timeout_ms=timeout_ms)
    resolved_name = _resolve_db_name(uri, db_name)
    try:
        client.admin.command("ping")
    except (ServerSelectionTimeoutError, ConnectionFailure, OperationFailure) as exc:
        raise MongoDBConnectionError(
            f"Could not connect to MongoDB ({resolved_name}). "
            "Ensure MongoDB is running and MONGODB_URI is correct."
        ) from exc

    _db = client[resolved_name]
    _current_db_name = resolved_name
    return _db


COLLECTION_VALIDATORS: dict[str, dict] = {
    "users": {
        "$jsonSchema": {
            "bsonType": "object",
            "required": ["full_name", "username", "email", "password_hash", "created_at", "is_active"],
            "properties": {
                "full_name": {"bsonType": "string", "minLength": 2, "maxLength": 120},
                "username": {"bsonType": "string", "minLength": 3, "maxLength": 40},
                "email": {"bsonType": "string", "minLength": 5, "maxLength": 180},
                "password_hash": {"bsonType": "string", "minLength": 20},
                "is_active": {"bsonType": "bool"},
            },
        }
    },
    "stocks": {
        "$jsonSchema": {
            "bsonType": "object",
            "required": ["ticker_symbol", "company_name", "created_at"],
            "properties": {
                "ticker_symbol": {"bsonType": "string", "minLength": 1, "maxLength": 20},
                "company_name": {"bsonType": "string", "minLength": 1, "maxLength": 200},
                "exchange": {"bsonType": ["string", "null"]},
            },
        }
    },
    "predictions": {
        "$jsonSchema": {
            "bsonType": "object",
            "required": [
                "user_id",
                "ticker_symbol",
                "current_price",
                "predicted_prices",
                "forecast_horizon",
                "model_name",
                "created_at",
            ],
            "properties": {
                "user_id": {"bsonType": "objectId"},
                "ticker_symbol": {"bsonType": "string"},
                "current_price": {"bsonType": ["double", "int", "long"]},
                "predicted_prices": {"bsonType": "array"},
                "forecast_horizon": {"bsonType": "int", "minimum": 1, "maximum": 90},
                "model_name": {"bsonType": "string"},
            },
        }
    },
    "prediction_history": {
        "$jsonSchema": {
            "bsonType": "object",
            "required": ["user_id", "ticker_symbol", "created_at"],
            "properties": {
                "user_id": {"bsonType": "objectId"},
                "ticker_symbol": {"bsonType": "string"},
            },
        }
    },
    "model_training_history": {
        "$jsonSchema": {
            "bsonType": "object",
            "required": ["user_id", "ticker_symbol", "model_name", "epochs", "created_at"],
            "properties": {
                "user_id": {"bsonType": "objectId"},
                "ticker_symbol": {"bsonType": "string"},
                "model_name": {"bsonType": "string"},
                "epochs": {"bsonType": "int", "minimum": 1},
            },
        }
    },
    "user_activity": {
        "$jsonSchema": {
            "bsonType": "object",
            "required": ["user_id", "activity_type", "description", "timestamp"],
            "properties": {
                "user_id": {"bsonType": "objectId"},
                "activity_type": {"bsonType": "string"},
                "description": {"bsonType": "string"},
            },
        }
    },
}


def ensure_validators(db: Database) -> None:
    """Create collections with JSON Schema validators if missing, or update validators."""
    existing = set(db.list_collection_names())
    for name, validator in COLLECTION_VALIDATORS.items():
        if name not in existing:
            try:
                db.create_collection(name, validator=validator, validationLevel="moderate")
            except CollectionInvalid:
                pass
            except OperationFailure as exc:
                logger.warning("Could not apply schema validator to %s: %s", name, exc)
        else:
            try:
                db.command("collMod", name, validator=validator, validationLevel="moderate")
            except OperationFailure as exc:
                logger.debug("Skipping collMod for %s: %s", name, exc)


def ensure_indexes(db: Database) -> None:
    """Create required unique, query, and TTL indexes across all collections."""
    # users: unique username & email
    db.users.create_index([("username", ASCENDING)], unique=True, name="uq_users_username")
    db.users.create_index([("email", ASCENDING)], unique=True, name="uq_users_email")

    # stocks: unique ticker_symbol
    db.stocks.create_index([("ticker_symbol", ASCENDING)], unique=True, name="uq_stocks_ticker")

    # predictions
    db.predictions.create_index(
        [("user_id", ASCENDING), ("created_at", DESCENDING)], name="idx_predictions_user_created"
    )
    db.predictions.create_index([("ticker_symbol", ASCENDING)], name="idx_predictions_ticker")
    db.predictions.create_index(
        [("user_id", ASCENDING), ("ticker_symbol", ASCENDING), ("created_at", DESCENDING)],
        name="idx_predictions_user_ticker_date",
    )

    # prediction_history
    db.prediction_history.create_index(
        [("user_id", ASCENDING), ("created_at", DESCENDING)], name="idx_pred_history_user_created"
    )
    db.prediction_history.create_index(
        [("user_id", ASCENDING), ("prediction_id", ASCENDING)], name="idx_pred_history_user_pred"
    )
    db.prediction_history.create_index(
        [("ticker_symbol", ASCENDING)], name="idx_pred_history_ticker"
    )

    # model_training_history
    db.model_training_history.create_index(
        [("user_id", ASCENDING), ("created_at", DESCENDING)], name="idx_training_user_created"
    )
    db.model_training_history.create_index(
        [("ticker_symbol", ASCENDING)], name="idx_training_ticker"
    )

    # user_activity
    db.user_activity.create_index(
        [("user_id", ASCENDING), ("timestamp", DESCENDING)], name="idx_activity_user_time"
    )

    # rate_limits (TTL expiration)
    db.rate_limits.create_index([("key", ASCENDING)], unique=True, name="uq_rate_limits_key")
    db.rate_limits.create_index(
        [("expires_at", ASCENDING)], expireAfterSeconds=0, name="ttl_rate_limits_expiry"
    )


def init_mongodb(app: Flask, raise_on_error: bool = True) -> Database | None:
    """Initialize MongoDB connection, validators, and indexes for a Flask app."""
    uri = app.config["MONGODB_URI"]
    db_name = app.config.get("MONGODB_DB_NAME")
    try:
        db = verify_connection(uri, db_name=db_name)
        ensure_validators(db)
        ensure_indexes(db)
        app.extensions["mongodb"] = db
        logger.info("Connected to MongoDB database '%s'", db.name)
        return db
    except MongoDBConnectionError as exc:
        logger.error("MongoDB initialization failed: %s", exc)
        if raise_on_error:
            raise
        return None


def close_db() -> None:
    """Close the active MongoDB client cleanly."""
    global _client, _db, _current_uri, _current_db_name
    if _client is not None:
        _client.close()
    _client = None
    _db = None
    _current_uri = None
    _current_db_name = None
