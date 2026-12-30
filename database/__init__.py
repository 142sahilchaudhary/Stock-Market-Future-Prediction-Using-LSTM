"""MongoDB database package for StockPrediction."""

from database.mongodb import (
    MongoDBConnectionError,
    close_db,
    ensure_indexes,
    get_client,
    get_db,
    init_mongodb,
    verify_connection,
)

__all__ = [
    "MongoDBConnectionError",
    "close_db",
    "ensure_indexes",
    "get_client",
    "get_db",
    "init_mongodb",
    "verify_connection",
]
