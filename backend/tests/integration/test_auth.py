"""Authentication, session, refresh rotation and reuse-detection tests."""
from __future__ import annotations

import uuid

from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import PASSWORD, register_user


def _new_client() -> TestClient:
    return TestClient(app)


def test_register_rejects_weak_password_and_duplicate_email():
    c = _new_client()
    try:
        email = f"weak-{uuid.uuid4().hex[:8]}@example.com"
        r = c.post("/api/v1/auth/register", json={"name": "Weak", "email": email, "password": "short"})
        assert r.status_code == 422
        assert r.json()["error"]["code"] == "VALIDATION_ERROR"
        r2 = c.post("/api/v1/auth/register", json={"name": "OK", "email": email, "password": PASSWORD})
        assert r2.status_code == 201
        r3 = c.post("/api/v1/auth/register", json={"name": "Dup", "email": email, "password": PASSWORD})
        assert r3.status_code == 409
        assert r3.json()["error"]["code"] == "CONFLICT"
        r4 = c.post("/api/v1/auth/register", json={"name": "NoTerms", "email": f"nt-{uuid.uuid4().hex[:8]}@example.com", "password": PASSWORD, "accept_terms": False})
        assert r4.status_code == 422
    finally:
        c.close()


def test_login_session_refresh_rotation_and_reuse_detection():
    c = _new_client()
    try:
        user = register_user(c)
        # Wrong password
        bad = c.post("/api/v1/auth/login", json={"email": user.email, "password": "Wrong-Passphrase-123"})
        assert bad.status_code == 401
        assert bad.json()["error"]["code"] == "UNAUTHENTICATED"
        # Access token works
        me = c.get("/api/v1/users/me", headers=user.headers)
        assert me.status_code == 200
        assert me.json()["user"]["email"] == user.email
        # Refresh without CSRF header fails
        r_no_csrf = c.post("/api/v1/auth/refresh")
        assert r_no_csrf.status_code == 403
        # Capture the refresh token cookie (set at login)
        old_cookie = c.cookies.get("refresh_token")
        assert old_cookie
        r = c.post("/api/v1/auth/refresh", headers={"X-Requested-With": "PredictIQ"})
        assert r.status_code == 200, r.text
        new_access = r.json()["access_token"]
        new_cookie = c.cookies.get("refresh_token")
        assert new_cookie and new_cookie != old_cookie
        # New access token works
        assert c.get("/api/v1/users/me", headers={"Authorization": f"Bearer {new_access}"}).status_code == 200
        # Replay the old (rotated) refresh token from a fresh client → reuse detected, family revoked
        replay = _new_client()
        try:
            replay.cookies.set("refresh_token", old_cookie, path="/api/v1/auth")
            rr = replay.post("/api/v1/auth/refresh", headers={"X-Requested-With": "PredictIQ"})
            assert rr.status_code == 401
            assert "reuse" in rr.json()["error"]["message"].lower()
        finally:
            replay.close()
        # The rotated token's session family is now revoked → refresh fails and access token is rejected
        r_after = c.post("/api/v1/auth/refresh", headers={"X-Requested-With": "PredictIQ"})
        assert r_after.status_code == 401
        assert c.get("/api/v1/users/me", headers={"Authorization": f"Bearer {new_access}"}).status_code == 401
    finally:
        c.close()


def test_logout_logout_all_and_change_password():
    c = _new_client()
    try:
        user = register_user(c)
        r = c.post("/api/v1/auth/logout", headers={"X-Requested-With": "PredictIQ", **user.headers})
        assert r.status_code == 200
        assert c.get("/api/v1/users/me", headers=user.headers).status_code == 401

        # Login creates a new session
        rl = c.post("/api/v1/auth/login", json={"email": user.email, "password": user.password})
        token1 = rl.json()["access_token"]
        # Change password from a second session
        c2 = _new_client()
        try:
            rl2 = c2.post("/api/v1/auth/login", json={"email": user.email, "password": user.password})
            token2 = rl2.json()["access_token"]
            h2 = {"Authorization": f"Bearer {token2}"}
            wrong = c2.post("/api/v1/auth/change-password", json={"current_password": "not-the-password-1", "new_password": "Another-Strong-Pass-2026!"}, headers=h2)
            assert wrong.status_code == 401
            changed = c2.post("/api/v1/auth/change-password", json={"current_password": user.password, "new_password": "Another-Strong-Pass-2026!"}, headers=h2)
            assert changed.status_code == 200
            # Session 1 revoked; session 2 (current) still valid
            assert c.get("/api/v1/users/me", headers={"Authorization": f"Bearer {token1}"}).status_code == 401
            assert c2.get("/api/v1/users/me", headers=h2).status_code == 200
            # Logout-all revokes everything
            out = c2.post("/api/v1/auth/logout-all", headers={"X-Requested-With": "PredictIQ", **h2})
            assert out.status_code == 200
            assert c2.get("/api/v1/users/me", headers=h2).status_code == 401
        finally:
            c2.close()
    finally:
        c.close()


def test_forgot_and_reset_password_generic_response():
    c = _new_client()
    try:
        user = register_user(c)
        unknown = c.post("/api/v1/auth/forgot-password", json={"email": f"nobody-{uuid.uuid4().hex[:6]}@example.com"})
        assert unknown.status_code == 200
        assert unknown.json()["dev_reset_token"] is None
        known = c.post("/api/v1/auth/forgot-password", json={"email": user.email})
        assert known.status_code == 200
        token = known.json()["dev_reset_token"]
        assert token
        reset = c.post("/api/v1/auth/reset-password", json={"token": token, "new_password": "Reset-Strong-Pass-2026!"})
        assert reset.status_code == 200, reset.text
        # Old access token revoked
        assert c.get("/api/v1/users/me", headers=user.headers).status_code == 401
        # Old password fails, new works
        assert c.post("/api/v1/auth/login", json={"email": user.email, "password": user.password}).status_code == 401
        assert c.post("/api/v1/auth/login", json={"email": user.email, "password": "Reset-Strong-Pass-2026!"}).status_code == 200
        # Token cannot be reused
        again = c.post("/api/v1/auth/reset-password", json={"token": token, "new_password": "Reset-Strong-Pass-2026!"})
        assert again.status_code == 400
    finally:
        c.close()


def test_tampered_and_alg_none_tokens_rejected():
    c = _new_client()
    try:
        user = register_user(c)
        tampered = user.token[:-3] + ("abc" if not user.token.endswith("abc") else "xyz")
        r = c.get("/api/v1/users/me", headers={"Authorization": f"Bearer {tampered}"})
        assert r.status_code == 401
        import base64
        import json

        header = base64.urlsafe_b64encode(json.dumps({"alg": "none", "typ": "JWT"}).encode()).rstrip(b"=").decode()
        payload = base64.urlsafe_b64encode(json.dumps({"sub": user.user["id"], "role": "admin", "type": "access", "exp": 9999999999, "iat": 1, "sid": "x"}).encode()).rstrip(b"=").decode()
        none_token = f"{header}.{payload}."
        r2 = c.get("/api/v1/users/me", headers={"Authorization": f"Bearer {none_token}"})
        assert r2.status_code == 401
        assert c.get("/api/v1/users/me").status_code == 401
    finally:
        c.close()


def test_users_me_update_settings_and_export():
    c = _new_client()
    try:
        user = register_user(c)
        r = c.patch("/api/v1/users/me", json={"name": "Renamed", "settings": {"theme": "dark", "ood_policy": "block", "llm_assisted": False}}, headers=user.headers)
        assert r.status_code == 200
        assert r.json()["user"]["name"] == "Renamed"
        assert r.json()["user"]["settings"]["theme"] == "dark"
        bad = c.patch("/api/v1/users/me", json={"settings": {"theme": "neon"}}, headers=user.headers)
        assert bad.status_code == 422
        unknown = c.patch("/api/v1/users/me", json={"settings": {"hack": True}}, headers=user.headers)
        assert unknown.status_code == 422
        export = c.get("/api/v1/users/me/export", headers=user.headers)
        assert export.status_code == 200
        data = export.json()
        assert data["account"]["email"] == user.email
        assert "datasets" in data and "models" in data
    finally:
        c.close()
