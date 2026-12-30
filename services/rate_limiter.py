"""MongoDB-backed sliding-window rate limiter with in-memory fallback."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone

from pymongo.errors import PyMongoError

from database.mongodb import get_db

logger = logging.getLogger(__name__)

_mem_lock = threading.Lock()
_mem_buckets: dict[str, list[float]] = {}


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _fallback_check(key: str, max_attempts: int, window_seconds: int) -> tuple[bool, int]:
    now = time.time()
    cutoff = now - window_seconds
    with _mem_lock:
        timestamps = [ts for ts in _mem_buckets.get(key, []) if ts > cutoff]
        _mem_buckets[key] = timestamps
        if len(timestamps) >= max_attempts:
            retry_after = max(1, int(window_seconds - (now - timestamps[0])))
            return False, retry_after
        return True, 0


def _fallback_record(key: str, window_seconds: int) -> None:
    now = time.time()
    cutoff = now - window_seconds
    with _mem_lock:
        timestamps = [ts for ts in _mem_buckets.get(key, []) if ts > cutoff]
        timestamps.append(now)
        _mem_buckets[key] = timestamps


def _fallback_clear(key: str) -> None:
    with _mem_lock:
        _mem_buckets.pop(key, None)


def is_allowed(key: str, max_attempts: int, window_seconds: int) -> tuple[bool, int]:
    """Check whether an action identified by ``key`` is allowed.

    Returns ``(allowed, retry_after_seconds)``.
    """
    try:
        db = get_db()
        doc = db.rate_limits.find_one({"key": key})
        if not doc:
            return True, 0
        now = _now_utc()
        cutoff = now - timedelta(seconds=window_seconds)
        attempts = [
            ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
            for ts in doc.get("attempts", [])
            if (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)) > cutoff
        ]
        if len(attempts) >= max_attempts:
            oldest = min(attempts)
            retry_after = max(1, int(window_seconds - (now - oldest).total_seconds()))
            return False, retry_after
        return True, 0
    except (PyMongoError, RuntimeError) as exc:
        logger.debug("Rate limiter falling back to memory on check: %s", exc)
        return _fallback_check(key, max_attempts, window_seconds)


def record_attempt(key: str, window_seconds: int) -> None:
    """Record a failed attempt for ``key`` inside the sliding window."""
    try:
        db = get_db()
        now = _now_utc()
        cutoff = now - timedelta(seconds=window_seconds)
        expires_at = now + timedelta(seconds=window_seconds)
        doc = db.rate_limits.find_one({"key": key})
        attempts = []
        if doc:
            attempts = [
                ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
                for ts in doc.get("attempts", [])
                if (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)) > cutoff
            ]
        attempts.append(now)
        db.rate_limits.update_one(
            {"key": key},
            {"$set": {"attempts": attempts, "expires_at": expires_at, "updated_at": now}},
            upsert=True,
        )
    except (PyMongoError, RuntimeError) as exc:
        logger.debug("Rate limiter falling back to memory on record: %s", exc)
        _fallback_record(key, window_seconds)


def clear_attempts(key: str) -> None:
    """Reset the rate limit bucket after a successful authentication."""
    try:
        db = get_db()
        db.rate_limits.delete_one({"key": key})
    except (PyMongoError, RuntimeError) as exc:
        logger.debug("Rate limiter falling back to memory on clear: %s", exc)
        _fallback_clear(key)
