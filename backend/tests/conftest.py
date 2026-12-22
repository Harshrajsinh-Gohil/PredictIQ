"""Shared pytest fixtures. Environment variables are set before the app imports."""
from __future__ import annotations

import os
import tempfile
import time
import uuid
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="predictiq_test_"))
os.environ["PREDICTIQ_ENV"] = "test"
os.environ["PREDICTIQ_DATABASE_URL"] = f"sqlite:///{(_TMP / 'test.db').as_posix()}"
os.environ["PREDICTIQ_STORAGE_DIR"] = str(_TMP / "storage")
os.environ["PREDICTIQ_SECRET_KEY"] = "unit-test-secret-key-not-for-production"
os.environ["PREDICTIQ_JWT_SECRET"] = "unit-test-jwt-secret"
os.environ["PREDICTIQ_ARTIFACT_HMAC_KEY"] = "unit-test-artifact-key"
os.environ["PREDICTIQ_IP_HASH_KEY"] = "unit-test-ip-key"
os.environ["PREDICTIQ_RATE_LIMIT_PER_MINUTE"] = "100000"
os.environ["PREDICTIQ_LOGIN_ATTEMPTS"] = "1000"
os.environ["PREDICTIQ_UPLOADS_PER_HOUR"] = "10000"
os.environ["PREDICTIQ_LLM_API_KEY"] = ""
os.environ["PREDICTIQ_HIBP_CHECK"] = "false"
os.environ["PREDICTIQ_BOOTSTRAP_ADMIN_EMAIL"] = ""
os.environ["PREDICTIQ_BOOTSTRAP_ADMIN_PASSWORD"] = ""

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.config import get_settings  # noqa: E402

get_settings.cache_clear()

from app.core.rate_limit import limiter  # noqa: E402
from app.main import app  # noqa: E402
from app.workers.runner import wait_for_jobs  # noqa: E402

PASSWORD = "Strong-Passphrase-2026!"


class ApiUser:
    def __init__(self, client: TestClient, email: str, password: str, token: str, user: dict):
        self.client = client
        self.email = email
        self.password = password
        self.token = token
        self.user = user

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"}


def register_user(client: TestClient, name: str = "Test User", password: str = PASSWORD, verify: bool = True) -> ApiUser:
    email = f"u{uuid.uuid4().hex[:12]}@example.com"
    r = client.post("/api/v1/auth/register", json={"name": name, "email": email, "password": password})
    assert r.status_code == 201, r.text
    dev_token = r.json().get("dev_verification_token")
    if verify and dev_token:
        rv = client.post("/api/v1/auth/verify-email", json={"token": dev_token})
        assert rv.status_code == 200, rv.text
    rl = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert rl.status_code == 200, rl.text
    return ApiUser(client, email, password, rl.json()["access_token"], rl.json()["user"])


def upload_csv(user: ApiUser, csv_text: str, filename: str = "data.csv", **form):
    return user.client.post(
        "/api/v1/datasets/upload",
        files={"file": (filename, csv_text.encode("utf-8"), "text/csv")},
        data=form or None,
        headers=user.headers,
    )


def wait_for_job(user: ApiUser, job_id: str, timeout: float = 240.0) -> dict:
    start = time.time()
    last = None
    while time.time() - start < timeout:
        r = user.client.get(f"/api/v1/training/jobs/{job_id}", headers=user.headers)
        assert r.status_code == 200, r.text
        last = r.json()["job"]
        if last["status"] in ("succeeded", "failed", "cancelled"):
            return last
        time.sleep(0.25)
    raise AssertionError(f"Training job did not finish in {timeout}s. Last state: {last and last.get('status')}")


@pytest.fixture(scope="session", autouse=True)
def _database_ready():
    from app.database import init_db

    init_db()
    yield


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def make_user():
    created: list[TestClient] = []

    def _make(client: TestClient | None = None, *, verify: bool = True) -> ApiUser:
        c = client or TestClient(app)
        if client is None:
            created.append(c)
        return register_user(c, verify=verify)

    yield _make
    for c in created:
        try:
            c.close()
        except Exception:
            pass


@pytest.fixture(autouse=True)
def _reset_limiter():
    limiter.reset()
    yield
    wait_for_jobs()
