"""Configuration classes for StockPrediction."""

import os
from datetime import timedelta
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Config:
    """Base configuration shared across environments."""

    APP_NAME = "StockPrediction"
    SECRET_KEY = os.getenv("SECRET_KEY") or "dev-unsafe-change-me-in-env"
    MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/stockvision_ai")
    MONGODB_DB_NAME = os.getenv("MONGODB_DB_NAME", "stockvision_ai")

    # Session & cookie security
    SESSION_COOKIE_HTTPONLY = _parse_bool(os.getenv("SESSION_COOKIE_HTTPONLY"), True)
    SESSION_COOKIE_SAMESITE = os.getenv("SESSION_COOKIE_SAMESITE", "Lax")
    SESSION_COOKIE_SECURE = _parse_bool(os.getenv("SESSION_COOKIE_SECURE"), False)
    REMEMBER_COOKIE_HTTPONLY = True
    REMEMBER_COOKIE_SAMESITE = "Lax"
    REMEMBER_COOKIE_SECURE = _parse_bool(os.getenv("SESSION_COOKIE_SECURE"), False)
    REMEMBER_COOKIE_DURATION = timedelta(
        days=int(os.getenv("REMEMBER_COOKIE_DURATION_DAYS", "14"))
    )
    PERMANENT_SESSION_LIFETIME = timedelta(hours=12)

    # CSRF protection (Flask-WTF)
    WTF_CSRF_ENABLED = True
    WTF_CSRF_TIME_LIMIT = 3600

    # Rate limiting
    LOGIN_RATE_LIMIT_MAX_ATTEMPTS = int(os.getenv("LOGIN_RATE_LIMIT_MAX_ATTEMPTS", "5"))
    LOGIN_RATE_LIMIT_WINDOW_SECONDS = int(
        os.getenv("LOGIN_RATE_LIMIT_WINDOW_SECONDS", "900")
    )

    # Password reset
    RESET_TOKEN_MAX_AGE = int(os.getenv("RESET_TOKEN_MAX_AGE", "1800"))
    ALLOW_DEV_RESET_LINK = _parse_bool(os.getenv("ALLOW_DEV_RESET_LINK"), False)

    # Saved Models Directory
    MODELS_DIR = Path(os.getenv("MODELS_DIR", str(BASE_DIR / "saved_models")))
    if not MODELS_DIR.is_absolute():
        MODELS_DIR = BASE_DIR / MODELS_DIR

    # Profile Photo / Avatar Storage (Cloudinary for Vercel production, local dir for dev)
    CLOUDINARY_CLOUD_NAME = os.getenv("CLOUDINARY_CLOUD_NAME", "").strip()
    CLOUDINARY_API_KEY = os.getenv("CLOUDINARY_API_KEY", "").strip()
    CLOUDINARY_API_SECRET = os.getenv("CLOUDINARY_API_SECRET", "").strip()
    AVATAR_UPLOAD_DIR = BASE_DIR / "static" / "uploads" / "avatars"
    MAX_CONTENT_LENGTH = 5 * 1024 * 1024  # 5 MB hard request limit (avatar validator enforces 2 MB)

    # Pagination defaults
    DEFAULT_PAGE_SIZE = 10
    MAX_PAGE_SIZE = 50


class DevelopmentConfig(Config):
    """Local development configuration."""

    DEBUG = True
    ALLOW_DEV_RESET_LINK = _parse_bool(os.getenv("ALLOW_DEV_RESET_LINK"), True)


class TestingConfig(Config):
    """Isolated testing configuration using a separate MongoDB database."""

    TESTING = True
    DEBUG = False
    WTF_CSRF_ENABLED = False
    MONGODB_DB_NAME = os.getenv("TEST_MONGODB_DB_NAME", "stockvision_ai_test")
    ALLOW_DEV_RESET_LINK = True
    LOGIN_RATE_LIMIT_MAX_ATTEMPTS = 5
    LOGIN_RATE_LIMIT_WINDOW_SECONDS = 60


class ProductionConfig(Config):
    """Hardened production configuration."""

    DEBUG = False
    SESSION_COOKIE_SECURE = _parse_bool(os.getenv("SESSION_COOKIE_SECURE"), True)
    REMEMBER_COOKIE_SECURE = _parse_bool(os.getenv("SESSION_COOKIE_SECURE"), True)
    ALLOW_DEV_RESET_LINK = False


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


def get_config(env_name: str | None = None):
    """Return the appropriate configuration class."""
    key = (env_name or os.getenv("FLASK_ENV", "development")).strip().lower()
    return CONFIG_MAP.get(key, DevelopmentConfig)
