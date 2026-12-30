"""MongoDB collection repositories and safe helper utilities.

All user-owned queries strictly enforce user_id filtering to prevent cross-user access.
"""

from __future__ import annotations

from datetime import datetime, timezone
from math import ceil
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from pymongo import DESCENDING
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from database.mongodb import get_db

# Collection name constants
USERS_COLLECTION = "users"
STOCKS_COLLECTION = "stocks"
PREDICTIONS_COLLECTION = "predictions"
PREDICTION_HISTORY_COLLECTION = "prediction_history"
MODEL_TRAINING_HISTORY_COLLECTION = "model_training_history"
USER_ACTIVITY_COLLECTION = "user_activity"
RATE_LIMITS_COLLECTION = "rate_limits"


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def to_object_id(value: str | ObjectId | None) -> ObjectId | None:
    """Safely convert a hex string or ObjectId into an ObjectId, or None if invalid."""
    if value is None:
        return None
    if isinstance(value, ObjectId):
        return value
    try:
        return ObjectId(str(value).strip())
    except (InvalidId, TypeError, ValueError):
        return None


def paginate_query(
    collection: Collection,
    query: dict[str, Any],
    *,
    page: int = 1,
    per_page: int = 10,
    sort: list[tuple[str, int]] | None = None,
    projection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a paginated MongoDB query and return items + metadata."""
    page = max(1, int(page))
    per_page = max(1, min(50, int(per_page)))
    sort_spec = sort or [("created_at", DESCENDING)]

    total = collection.count_documents(query)
    pages = max(1, ceil(total / per_page)) if total else 1
    if page > pages:
        page = pages

    skip = (page - 1) * per_page
    cursor = collection.find(query, projection).sort(sort_spec).skip(skip).limit(per_page)
    items = list(cursor)

    return {
        "items": items,
        "page": page,
        "per_page": per_page,
        "total": total,
        "pages": pages,
        "has_prev": page > 1,
        "has_next": page < pages,
    }


def _db(db: Database | None = None) -> Database:
    return db if db is not None else get_db()


# ---------------------------------------------------------------------------
# Users Repository
# ---------------------------------------------------------------------------
class UserRepository:
    @staticmethod
    def find_by_id(user_id: str | ObjectId, db: Database | None = None) -> dict[str, Any] | None:
        oid = to_object_id(user_id)
        if oid is None:
            return None
        return _db(db).users.find_one({"_id": oid})

    @staticmethod
    def find_by_email(email: str, db: Database | None = None) -> dict[str, Any] | None:
        return _db(db).users.find_one({"email": email.strip().lower()})

    @staticmethod
    def find_by_username(username: str, db: Database | None = None) -> dict[str, Any] | None:
        return _db(db).users.find_one({"username": username.strip().lower()})

    @staticmethod
    def find_by_identifier(identifier: str, db: Database | None = None) -> dict[str, Any] | None:
        cleaned = identifier.strip().lower()
        return _db(db).users.find_one({"$or": [{"email": cleaned}, {"username": cleaned}]})

    @staticmethod
    def create(
        full_name: str,
        username: str,
        email: str,
        password_hash: str,
        db: Database | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        doc = {
            "full_name": full_name.strip(),
            "username": username.strip().lower(),
            "email": email.strip().lower(),
            "password_hash": password_hash,
            "created_at": now,
            "updated_at": now,
            "is_active": True,
        }
        try:
            result = _db(db).users.insert_one(doc)
        except DuplicateKeyError as exc:
            raise exc
        doc["_id"] = result.inserted_id
        return doc

    @staticmethod
    def update_profile(
        user_id: str | ObjectId,
        *,
        full_name: str,
        username: str,
        email: str,
        db: Database | None = None,
    ) -> bool:
        oid = to_object_id(user_id)
        if oid is None:
            return False
        result = _db(db).users.update_one(
            {"_id": oid},
            {
                "$set": {
                    "full_name": full_name.strip(),
                    "username": username.strip().lower(),
                    "email": email.strip().lower(),
                    "updated_at": utc_now(),
                }
            },
        )
        return result.matched_count == 1

    @staticmethod
    def update_password(
        user_id: str | ObjectId, password_hash: str, db: Database | None = None
    ) -> bool:
        oid = to_object_id(user_id)
        if oid is None:
            return False
        result = _db(db).users.update_one(
            {"_id": oid},
            {"$set": {"password_hash": password_hash, "updated_at": utc_now()}},
        )
        return result.matched_count == 1

    @staticmethod
    def update_avatar(
        user_id: str | ObjectId,
        *,
        avatar_url: str,
        avatar_public_id: str,
        avatar_storage: str,
        avatar_size_bytes: int | None = None,
        avatar_width: int | None = None,
        avatar_height: int | None = None,
        db: Database | None = None,
    ) -> bool:
        oid = to_object_id(user_id)
        if oid is None:
            return False
        now = utc_now()
        result = _db(db).users.update_one(
            {"_id": oid},
            {
                "$set": {
                    "avatar_url": avatar_url,
                    "avatar_public_id": avatar_public_id,
                    "avatar_storage": avatar_storage,
                    "avatar_size_bytes": avatar_size_bytes,
                    "avatar_width": avatar_width,
                    "avatar_height": avatar_height,
                    "avatar_updated_at": now,
                    "updated_at": now,
                }
            },
        )
        return result.matched_count == 1

    @staticmethod
    def clear_avatar(user_id: str | ObjectId, db: Database | None = None) -> bool:
        oid = to_object_id(user_id)
        if oid is None:
            return False
        result = _db(db).users.update_one(
            {"_id": oid},
            {
                "$unset": {
                    "avatar_url": "",
                    "avatar_public_id": "",
                    "avatar_storage": "",
                    "avatar_size_bytes": "",
                    "avatar_width": "",
                    "avatar_height": "",
                    "avatar_updated_at": "",
                },
                "$set": {"updated_at": utc_now()},
            },
        )
        return result.matched_count == 1


# ---------------------------------------------------------------------------
# Stocks Repository (deduplicated catalog)
# ---------------------------------------------------------------------------
class StockRepository:
    @staticmethod
    def upsert(
        ticker_symbol: str,
        company_name: str,
        exchange: str | None = None,
        extra: dict[str, Any] | None = None,
        db: Database | None = None,
    ) -> dict[str, Any]:
        symbol = ticker_symbol.strip().upper()
        now = utc_now()
        set_fields: dict[str, Any] = {
            "company_name": (company_name or symbol).strip(),
            "exchange": (exchange or "N/A").strip() if exchange else "N/A",
            "updated_at": now,
        }
        if extra:
            for key in ("currency", "sector", "industry"):
                if extra.get(key):
                    set_fields[key] = str(extra[key])

        return _db(db).stocks.find_one_and_update(
            {"ticker_symbol": symbol},
            {
                "$set": set_fields,
                "$setOnInsert": {"ticker_symbol": symbol, "created_at": now},
            },
            upsert=True,
            return_document=True,
        )

    @staticmethod
    def find_by_ticker(ticker_symbol: str, db: Database | None = None) -> dict[str, Any] | None:
        return _db(db).stocks.find_one({"ticker_symbol": ticker_symbol.strip().upper()})


# ---------------------------------------------------------------------------
# Predictions Repository (strictly scoped to user_id)
# ---------------------------------------------------------------------------
class PredictionRepository:
    @staticmethod
    def create(payload: dict[str, Any], db: Database | None = None) -> dict[str, Any]:
        now = utc_now()
        doc = {
            **payload,
            "user_id": to_object_id(payload["user_id"]),
            "stock_id": to_object_id(payload.get("stock_id")),
            "ticker_symbol": str(payload["ticker_symbol"]).strip().upper(),
            "created_at": now,
        }
        result = _db(db).predictions.insert_one(doc)
        doc["_id"] = result.inserted_id
        return doc

    @staticmethod
    def find_user_prediction(
        user_id: str | ObjectId, prediction_id: str | ObjectId, db: Database | None = None
    ) -> dict[str, Any] | None:
        uid = to_object_id(user_id)
        pid = to_object_id(prediction_id)
        if uid is None or pid is None:
            return None
        return _db(db).predictions.find_one({"_id": pid, "user_id": uid})

    @staticmethod
    def list_for_user(
        user_id: str | ObjectId,
        *,
        ticker: str | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        page: int = 1,
        per_page: int = 10,
        db: Database | None = None,
    ) -> dict[str, Any]:
        uid = to_object_id(user_id)
        if uid is None:
            return {"items": [], "page": 1, "per_page": per_page, "total": 0, "pages": 1, "has_prev": False, "has_next": False}

        query: dict[str, Any] = {"user_id": uid}
        if ticker and ticker.strip():
            # Escape regex special characters for safe MongoDB query
            import re

            safe_ticker = re.escape(ticker.strip().upper())
            query["ticker_symbol"] = {"$regex": safe_ticker, "$options": "i"}
        if date_from or date_to:
            date_filter: dict[str, Any] = {}
            if date_from:
                date_filter["$gte"] = date_from
            if date_to:
                date_filter["$lte"] = date_to
            query["created_at"] = date_filter

        return paginate_query(
            _db(db).predictions,
            query,
            page=page,
            per_page=per_page,
            sort=[("created_at", DESCENDING)],
        )

    @staticmethod
    def delete_user_prediction(
        user_id: str | ObjectId, prediction_id: str | ObjectId, db: Database | None = None
    ) -> bool:
        uid = to_object_id(user_id)
        pid = to_object_id(prediction_id)
        if uid is None or pid is None:
            return False
        database = _db(db)
        res = database.predictions.delete_one({"_id": pid, "user_id": uid})
        if res.deleted_count == 1:
            database.prediction_history.delete_many({"prediction_id": pid, "user_id": uid})
            return True
        return False

    @staticmethod
    def get_user_dashboard_stats(user_id: str | ObjectId, db: Database | None = None) -> dict[str, Any]:
        uid = to_object_id(user_id)
        if uid is None:
            return {
                "total_predictions": 0,
                "total_stocks_analyzed": 0,
                "avg_mae": None,
                "recent_prediction": None,
                "recent_predictions": [],
            }
        database = _db(db)
        total_predictions = database.predictions.count_documents({"user_id": uid})
        distinct_stocks = database.predictions.distinct("ticker_symbol", {"user_id": uid})
        recent_list = list(
            database.predictions.find({"user_id": uid}).sort("created_at", DESCENDING).limit(6)
        )

        # Aggregate average MAE from model_training_history for this user
        mae_pipeline = [
            {"$match": {"user_id": uid, "mae": {"$type": "number"}}},
            {"$group": {"_id": None, "avg_mae": {"$avg": "$mae"}}},
        ]
        mae_res = list(database.model_training_history.aggregate(mae_pipeline))
        avg_mae = round(float(mae_res[0]["avg_mae"]), 4) if mae_res else None

        return {
            "total_predictions": total_predictions,
            "total_stocks_analyzed": len(distinct_stocks),
            "avg_mae": avg_mae,
            "recent_prediction": recent_list[0] if recent_list else None,
            "recent_predictions": recent_list,
        }


# ---------------------------------------------------------------------------
# Prediction History Repository (stores compact series linked to prediction)
# ---------------------------------------------------------------------------
class PredictionHistoryRepository:
    @staticmethod
    def create(payload: dict[str, Any], db: Database | None = None) -> dict[str, Any]:
        doc = {
            **payload,
            "user_id": to_object_id(payload["user_id"]),
            "prediction_id": to_object_id(payload.get("prediction_id")),
            "ticker_symbol": str(payload["ticker_symbol"]).strip().upper(),
            "created_at": utc_now(),
        }
        result = _db(db).prediction_history.insert_one(doc)
        doc["_id"] = result.inserted_id
        return doc

    @staticmethod
    def find_by_prediction_id(
        user_id: str | ObjectId, prediction_id: str | ObjectId, db: Database | None = None
    ) -> dict[str, Any] | None:
        uid = to_object_id(user_id)
        pid = to_object_id(prediction_id)
        if uid is None or pid is None:
            return None
        return _db(db).prediction_history.find_one({"user_id": uid, "prediction_id": pid})


# ---------------------------------------------------------------------------
# Model Training History Repository
# ---------------------------------------------------------------------------
class ModelTrainingRepository:
    @staticmethod
    def create(payload: dict[str, Any], db: Database | None = None) -> dict[str, Any]:
        doc = {
            **payload,
            "user_id": to_object_id(payload["user_id"]),
            "prediction_id": to_object_id(payload.get("prediction_id")),
            "ticker_symbol": str(payload["ticker_symbol"]).strip().upper(),
            "created_at": utc_now(),
        }
        result = _db(db).model_training_history.insert_one(doc)
        doc["_id"] = result.inserted_id
        return doc

    @staticmethod
    def list_recent_for_user(
        user_id: str | ObjectId, limit: int = 8, db: Database | None = None
    ) -> list[dict[str, Any]]:
        uid = to_object_id(user_id)
        if uid is None:
            return []
        return list(
            _db(db)
            .model_training_history.find({"user_id": uid})
            .sort("created_at", DESCENDING)
            .limit(limit)
        )

    @staticmethod
    def find_by_prediction_id(
        user_id: str | ObjectId, prediction_id: str | ObjectId, db: Database | None = None
    ) -> dict[str, Any] | None:
        uid = to_object_id(user_id)
        pid = to_object_id(prediction_id)
        if uid is None or pid is None:
            return None
        return _db(db).model_training_history.find_one({"user_id": uid, "prediction_id": pid})


# ---------------------------------------------------------------------------
# User Activity Repository
# ---------------------------------------------------------------------------
class UserActivityRepository:
    @staticmethod
    def log(
        user_id: str | ObjectId,
        activity_type: str,
        description: str,
        db: Database | None = None,
    ) -> dict[str, Any] | None:
        uid = to_object_id(user_id)
        if uid is None:
            return None
        doc = {
            "user_id": uid,
            "activity_type": str(activity_type).strip()[:64],
            "description": str(description).strip()[:300],
            "timestamp": utc_now(),
        }
        result = _db(db).user_activity.insert_one(doc)
        doc["_id"] = result.inserted_id
        return doc

    @staticmethod
    def list_for_user(
        user_id: str | ObjectId, page: int = 1, per_page: int = 10, db: Database | None = None
    ) -> dict[str, Any]:
        uid = to_object_id(user_id)
        if uid is None:
            return {"items": [], "page": 1, "per_page": per_page, "total": 0, "pages": 1, "has_prev": False, "has_next": False}
        return paginate_query(
            _db(db).user_activity,
            {"user_id": uid},
            page=page,
            per_page=per_page,
            sort=[("timestamp", DESCENDING)],
        )
