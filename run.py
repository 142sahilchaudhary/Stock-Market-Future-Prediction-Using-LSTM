"""Server runner that verifies MongoDB connectivity before launching StockPrediction."""

from __future__ import annotations

import os
import sys

from app import create_app
from database.mongodb import MongoDBConnectionError


def main() -> None:
    env_name = os.getenv("FLASK_ENV", "development")
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))

    try:
        app = create_app(env_name, init_db=True)
    except MongoDBConnectionError as exc:
        print(f"\n[ERROR] MongoDB verification failed: {exc}", file=sys.stderr)
        print("Start MongoDB and check MONGODB_URI in your .env file.\n", file=sys.stderr)
        sys.exit(1)

    print(f"\n{app.config['APP_NAME']} starting on http://{host}:{port} (env={env_name}, db={app.config['MONGODB_DB_NAME']})\n")
    app.run(host=host, port=port, debug=app.config.get("DEBUG", False))


if __name__ == "__main__":
    main()
