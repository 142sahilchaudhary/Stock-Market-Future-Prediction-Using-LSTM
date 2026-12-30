"""Secure profile photo validation, resizing, and cloud/local storage service.

Production (Vercel): Uses Cloudinary when CLOUDINARY_CLOUD_NAME,
CLOUDINARY_API_KEY, and CLOUDINARY_API_SECRET are configured.
Local Development: Falls back safely to local ``static/uploads/avatars/`` when
Cloudinary is not configured and environment is not production.
"""

from __future__ import annotations

import io
import logging
import os
import uuid
from pathlib import Path
from typing import Any

from flask import current_app, url_for
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_AVATAR_BYTES = 2 * 1024 * 1024  # 2 MB
TARGET_SIZE = (400, 400)
# Guard against decompression bombs
Image.MAX_IMAGE_PIXELS = 25_000_000


class AvatarError(ValueError):
    """Raised when an uploaded profile photo fails validation or storage."""


def is_cloudinary_configured(config: dict[str, Any] | None = None) -> bool:
    """Return True when all three Cloudinary credentials are present."""
    cfg = config if config is not None else current_app.config
    return bool(
        (cfg.get("CLOUDINARY_CLOUD_NAME") or "").strip()
        and (cfg.get("CLOUDINARY_API_KEY") or "").strip()
        and (cfg.get("CLOUDINARY_API_SECRET") or "").strip()
    )


def _get_extension(filename: str | None) -> str:
    if not filename or "." not in filename:
        return ""
    # Strip any directory traversal segments before extracting extension
    base = os.path.basename(filename)
    return base.rsplit(".", 1)[-1].strip().lower()


def validate_and_optimize_avatar(file_storage) -> tuple[bytes, int, int]:
    """Validate file extension, size (<=2MB), actual image contents, and return optimized WEBP bytes."""
    if file_storage is None or not getattr(file_storage, "filename", ""):
        raise AvatarError("Please select an image file to upload.")

    ext = _get_extension(file_storage.filename)
    if ext not in ALLOWED_EXTENSIONS:
        raise AvatarError("Unsupported file type. Allowed formats: JPG, JPEG, PNG, and WEBP.")

    # Read up to MAX + 1 bytes to prevent unbounded memory consumption
    stream = file_storage.stream
    stream.seek(0)
    raw_bytes = stream.read(MAX_AVATAR_BYTES + 1)
    if not raw_bytes:
        raise AvatarError("The uploaded file is empty.")
    if len(raw_bytes) > MAX_AVATAR_BYTES:
        raise AvatarError("Image file is too large. Maximum allowed size is 2 MB.")

    # Validate actual image bytes (not just file extension or Content-Type header)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            fmt = (probe.format or "").upper()
            if fmt not in ALLOWED_PIL_FORMATS:
                raise AvatarError(
                    "Invalid image content. Only genuine JPG, JPEG, PNG, or WEBP images are accepted."
                )
            probe.verify()
    except AvatarError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise AvatarError(
            "Uploaded file could not be verified as a valid image."
        ) from exc

    # Re-open after verify(), normalize orientation, center-crop square, resize & encode WEBP
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA", "P"):
                background = Image.new("RGB", img.size, (15, 27, 51))
                converted = img.convert("RGBA")
                background.paste(converted, mask=converted.split()[-1])
                img = background
            elif img.mode != "RGB":
                img = img.convert("RGB")

            optimized = ImageOps.fit(img, TARGET_SIZE, method=Image.Resampling.LANCZOS)
            out_buf = io.BytesIO()
            # Re-encoding strips arbitrary metadata / embedded payloads
            optimized.save(out_buf, format="WEBP", quality=85, method=4)
            out_bytes = out_buf.getvalue()
            return out_bytes, TARGET_SIZE[0], TARGET_SIZE[1]
    except Exception as exc:
        logger.warning("Avatar optimization failed: %s", exc)
        raise AvatarError("Could not process the uploaded image. Please try another photo.") from exc


def _configure_cloudinary() -> Any:
    import cloudinary
    import cloudinary.uploader

    cloudinary.config(
        cloud_name=current_app.config["CLOUDINARY_CLOUD_NAME"],
        api_key=current_app.config["CLOUDINARY_API_KEY"],
        api_secret=current_app.config["CLOUDINARY_API_SECRET"],
        secure=True,
    )
    return cloudinary.uploader


def _local_upload_dir() -> Path:
    upload_dir = Path(current_app.config["AVATAR_UPLOAD_DIR"])
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


def upload_avatar_bytes(user_id: str, image_bytes: bytes) -> dict[str, Any]:
    """Upload optimized WEBP bytes to Cloudinary (prod) or safe local dir (dev)."""
    unique_token = uuid.uuid4().hex[:16]
    safe_uid = "".join(ch for ch in str(user_id) if ch.isalnum())[:24] or "user"

    if is_cloudinary_configured():
        try:
            uploader = _configure_cloudinary()
            public_id = f"stockprediction/avatars/{safe_uid}_{unique_token}"
            result = uploader.upload(
                io.BytesIO(image_bytes),
                public_id=public_id,
                resource_type="image",
                format="webp",
                overwrite=True,
                transformation=[{"width": 400, "height": 400, "crop": "fill", "gravity": "face"}],
            )
            secure_url = result.get("secure_url")
            returned_id = result.get("public_id")
            if not secure_url or not returned_id:
                raise AvatarError("Cloud storage did not return a valid image URL.")
            return {
                "avatar_url": str(secure_url),
                "avatar_public_id": str(returned_id),
                "avatar_storage": "cloudinary",
                "avatar_size_bytes": len(image_bytes),
                "avatar_width": TARGET_SIZE[0],
                "avatar_height": TARGET_SIZE[1],
            }
        except AvatarError:
            raise
        except Exception as exc:
            logger.error("Cloudinary upload failed: %s", exc)
            raise AvatarError("Cloud image upload failed. Please try again later.") from exc

    # Local storage fallback only for non-production environments (Vercel disk is ephemeral)
    if not current_app.debug and not current_app.testing:
        raise AvatarError(
            "Cloud image storage is not configured. Set CLOUDINARY_CLOUD_NAME, "
            "CLOUDINARY_API_KEY, and CLOUDINARY_API_SECRET."
        )

    filename = f"{safe_uid}_{unique_token}.webp"
    dest = (_local_upload_dir() / filename).resolve()
    base = _local_upload_dir().resolve()
    if not dest.is_relative_to(base):
        raise AvatarError("Invalid upload path.")

    dest.write_bytes(image_bytes)
    avatar_url = url_for("static", filename=f"uploads/avatars/{filename}")
    return {
        "avatar_url": avatar_url,
        "avatar_public_id": filename,
        "avatar_storage": "local",
        "avatar_size_bytes": len(image_bytes),
        "avatar_width": TARGET_SIZE[0],
        "avatar_height": TARGET_SIZE[1],
    }


def delete_stored_avatar(public_id: str | None, storage: str | None) -> bool:
    """Safely delete a previous profile photo from Cloudinary or local dev storage."""
    if not public_id or not storage:
        return False

    if storage == "cloudinary":
        if not is_cloudinary_configured():
            logger.warning("Skipping Cloudinary cleanup for %s: credentials not configured.", public_id)
            return False
        try:
            uploader = _configure_cloudinary()
            res = uploader.destroy(public_id, resource_type="image", invalidate=True)
            return res.get("result") in {"ok", "not found"}
        except Exception as exc:
            logger.warning("Cloudinary cleanup failed for %s: %s", public_id, exc)
            return False

    if storage == "local":
        # Strictly prevent path traversal outside AVATAR_UPLOAD_DIR
        clean_name = os.path.basename(str(public_id))
        if not clean_name or clean_name != str(public_id):
            logger.warning("Refusing suspicious local avatar cleanup path: %s", public_id)
            return False
        base = _local_upload_dir().resolve()
        target = (base / clean_name).resolve()
        if not target.is_relative_to(base):
            logger.warning("Refusing local avatar path outside upload root: %s", target)
            return False
        try:
            if target.exists() and target.is_file():
                target.unlink()
                return True
        except OSError as exc:
            logger.warning("Local avatar cleanup failed for %s: %s", target, exc)
        return False

    return False
