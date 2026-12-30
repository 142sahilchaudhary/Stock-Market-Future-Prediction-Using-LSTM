"""Tests for secure profile photo upload, optimization, Cloudinary/local storage, deletion, and isolation."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from database.collections import UserRepository
from services.avatar_service import AvatarError, delete_stored_avatar
from tests.conftest import register_and_login


def _make_image_bytes(fmt: str = "PNG", size=(800, 600), color=(34, 211, 238)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format=fmt)
    buf.seek(0)
    return buf.getvalue()


def test_avatar_routes_require_authentication(client):
    assert client.post("/profile/avatar").status_code == 302
    assert client.post("/profile/avatar/delete").status_code == 302


def test_default_avatar_displayed_without_upload(client):
    register_and_login(client, username="noavatar", email="noav@example.com", password="Password123")
    prof = client.get("/profile")
    dash = client.get("/dashboard")
    assert prof.status_code == 200
    assert dash.status_code == 200
    assert b"default-avatar.svg" in prof.data
    assert b"default-avatar.svg" in dash.data


def test_upload_replace_and_delete_local_avatar(client, app, tmp_path):
    app.config["AVATAR_UPLOAD_DIR"] = tmp_path
    register_and_login(client, username="avuser", email="av@example.com", password="Password123")

    # 1. Valid PNG upload (auto-resized to 400x400 WEBP)
    png_bytes = _make_image_bytes("PNG", size=(900, 500))
    resp = client.post(
        "/profile/avatar",
        data={"avatar": (io.BytesIO(png_bytes), "../../evil_name.png")},
        content_type="multipart/form-data",
        headers={"Accept": "application/json"},
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["storage"] == "local"
    assert data["avatar_url"].endswith(".webp")

    user = UserRepository.find_by_username("avuser")
    first_file = tmp_path / user["avatar_public_id"]
    assert first_file.exists()
    assert "evil_name" not in user["avatar_public_id"]  # Filename sanitized with UUID
    with Image.open(first_file) as saved_img:
        assert saved_img.size == (400, 400)
        assert saved_img.format == "WEBP"

    # Avatar renders on Profile, Dashboard, and public navbar
    assert user["avatar_url"].encode() in client.get("/profile").data
    assert user["avatar_url"].encode() in client.get("/dashboard").data
    assert user["avatar_url"].encode() in client.get("/").data

    # 2. Replace with JPG -> old file cleaned up!
    jpg_bytes = _make_image_bytes("JPEG", size=(600, 600), color=(16, 185, 129))
    resp2 = client.post(
        "/profile/avatar",
        data={"avatar": (io.BytesIO(jpg_bytes), "portrait.jpg")},
        content_type="multipart/form-data",
        headers={"Accept": "application/json"},
    )
    assert resp2.status_code == 200
    user2 = UserRepository.find_by_username("avuser")
    second_file = tmp_path / user2["avatar_public_id"]
    assert second_file.exists()
    assert not first_file.exists()

    # 3. Delete avatar -> DB cleared, file deleted, default avatar restored
    del_resp = client.post("/profile/avatar/delete", headers={"Accept": "application/json"})
    assert del_resp.status_code == 200
    assert not second_file.exists()
    user_after = UserRepository.find_by_username("avuser")
    assert user_after.get("avatar_url") is None
    assert b"default-avatar.svg" in client.get("/profile").data


def test_reject_invalid_extension_fake_image_and_oversized(client, app, tmp_path):
    app.config["AVATAR_UPLOAD_DIR"] = tmp_path
    register_and_login(client, username="badav", email="badav@example.com", password="Password123")

    # Bad extension
    r1 = client.post(
        "/profile/avatar",
        data={"avatar": (io.BytesIO(b"hello"), "script.svg")},
        content_type="multipart/form-data",
        headers={"Accept": "application/json"},
    )
    assert r1.status_code == 400
    assert b"Unsupported file type" in r1.data

    # Fake image bytes disguised as .png
    r2 = client.post(
        "/profile/avatar",
        data={"avatar": (io.BytesIO(b"<script>alert(1)</script>"), "fake.png")},
        content_type="multipart/form-data",
        headers={"Accept": "application/json"},
    )
    assert r2.status_code == 400
    assert b"verified as a valid image" in r2.data

    # Oversized (> 2 MB) valid payload
    big_bytes = b"\x89PNG\r\n\x1a\n" + (b"0" * (2 * 1024 * 1024 + 100))
    r3 = client.post(
        "/profile/avatar",
        data={"avatar": (io.BytesIO(big_bytes), "huge.png")},
        content_type="multipart/form-data",
        headers={"Accept": "application/json"},
    )
    assert r3.status_code == 400
    assert b"Maximum allowed size is 2 MB" in r3.data


def test_cloudinary_upload_and_cleanup_mocked(client, app):
    app.config["CLOUDINARY_CLOUD_NAME"] = "demo_cloud"
    app.config["CLOUDINARY_API_KEY"] = "demo_key"
    app.config["CLOUDINARY_API_SECRET"] = "demo_secret"
    try:
        register_and_login(client, username="clouduser", email="cloud@example.com", password="Password123")

        mock_uploader = MagicMock()
        mock_uploader.upload.side_effect = [
            {"secure_url": "https://res.cloudinary.com/demo_cloud/image/upload/v1/u1.webp", "public_id": "stockprediction/avatars/u1"},
            {"secure_url": "https://res.cloudinary.com/demo_cloud/image/upload/v2/u2.webp", "public_id": "stockprediction/avatars/u2"},
        ]
        mock_uploader.destroy.return_value = {"result": "ok"}

        with patch("services.avatar_service._configure_cloudinary", return_value=mock_uploader):
            r1 = client.post(
                "/profile/avatar",
                data={"avatar": (io.BytesIO(_make_image_bytes("WEBP")), "me.webp")},
                content_type="multipart/form-data",
                headers={"Accept": "application/json"},
            )
            assert r1.status_code == 200
            assert r1.get_json()["storage"] == "cloudinary"
            assert r1.get_json()["avatar_url"].startswith("https://res.cloudinary.com/")

            # Replace triggers destroy on old public_id
            r2 = client.post(
                "/profile/avatar",
                data={"avatar": (io.BytesIO(_make_image_bytes("PNG")), "me2.png")},
                content_type="multipart/form-data",
                headers={"Accept": "application/json"},
            )
            assert r2.status_code == 200
            mock_uploader.destroy.assert_called_with(
                "stockprediction/avatars/u1", resource_type="image", invalidate=True
            )

            # Delete removes u2
            r3 = client.post("/profile/avatar/delete", headers={"Accept": "application/json"})
            assert r3.status_code == 200
            mock_uploader.destroy.assert_called_with(
                "stockprediction/avatars/u2", resource_type="image", invalidate=True
            )
    finally:
        app.config["CLOUDINARY_CLOUD_NAME"] = ""
        app.config["CLOUDINARY_API_KEY"] = ""
        app.config["CLOUDINARY_API_SECRET"] = ""


def test_avatar_path_traversal_cleanup_blocked(app, tmp_path):
    app.config["AVATAR_UPLOAD_DIR"] = tmp_path
    with app.app_context():
        assert delete_stored_avatar("../config.py", "local") is False


def test_avatar_user_isolation_and_existing_profile_update(client, app, tmp_path):
    app.config["AVATAR_UPLOAD_DIR"] = tmp_path
    register_and_login(client, username="iso1", email="iso1@example.com", password="Password123")
    client.post(
        "/profile/avatar",
        data={"avatar": (io.BytesIO(_make_image_bytes("PNG")), "one.png")},
        content_type="multipart/form-data",
    )
    u1_before = UserRepository.find_by_username("iso1")
    assert u1_before["avatar_url"] is not None

    # Existing profile update still works and preserves avatar
    upd = client.post(
        "/profile/update",
        data={"full_name": "Updated Iso One", "username": "iso1", "email": "iso1@example.com"},
        follow_redirects=True,
    )
    assert upd.status_code == 200
    assert UserRepository.find_by_username("iso1")["avatar_url"] == u1_before["avatar_url"]

    # Switch to User 2: deleting avatar MUST NOT affect User 1
    client.post("/auth/logout")
    register_and_login(client, username="iso2", email="iso2@example.com", password="Password123")
    client.post("/profile/avatar/delete")
    u1_after = UserRepository.find_by_username("iso1")
    assert u1_after["avatar_url"] == u1_before["avatar_url"]
    assert (tmp_path / u1_after["avatar_public_id"]).exists()


def test_lightbox_rendered_only_when_avatar_exists(client, app, tmp_path):
    app.config["AVATAR_UPLOAD_DIR"] = tmp_path
    register_and_login(client, username="lbuser", email="lb@example.com", password="Password123")

    # Without photo: default avatar shown, lightbox NOT rendered, not clickable
    no_photo_html = client.get("/profile").get_data(as_text=True)
    assert 'data-has-avatar="false"' in no_photo_html
    assert 'id="avatarLightbox"' not in no_photo_html
    assert "sv-avatar-clickable" not in no_photo_html

    # With uploaded photo: clickable avatar + accessible lightbox reusing existing URL
    r = client.post(
        "/profile/avatar",
        data={"avatar": (io.BytesIO(_make_image_bytes("PNG")), "me.png")},
        content_type="multipart/form-data",
        headers={"Accept": "application/json"},
    )
    assert r.status_code == 200
    avatar_url = r.get_json()["avatar_url"]

    with_photo_html = client.get("/profile").get_data(as_text=True)
    assert 'data-has-avatar="true"' in with_photo_html
    assert 'id="avatarLightbox"' in with_photo_html
    assert 'role="dialog"' in with_photo_html
    assert 'aria-modal="true"' in with_photo_html
    assert "sv-avatar-clickable" in with_photo_html
    assert avatar_url in with_photo_html
    assert 'aria-label="Close profile photo viewer"' in with_photo_html
