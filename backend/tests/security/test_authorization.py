"""Security tests: object-level authorization (404 for other users' resources),
role checks, artifact integrity, upload hardening, quotas and admin actions."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from app.core.security import create_download_token
from app.database import SessionLocal
from app.models.orm import TrainedModel, User
from app.services.storage import get_storage
from tests.conftest import ApiUser, register_user, upload_csv, wait_for_job


def toy_csv(n: int = 140, seed: int = 5) -> str:
    rng = np.random.default_rng(seed)
    x_a = rng.normal(size=n)
    x_b = rng.uniform(0, 10, n)
    segment = rng.choice(["basic", "plus", "pro", "max"], n)
    bonus = np.where(segment == "max", 2.0, 0.0)
    score = 1.4 * x_a + 0.45 * x_b + bonus + rng.normal(0, 0.5, n)
    label = (score > np.median(score)).astype(int)
    df = pd.DataFrame({"x_a": x_a.round(6), "x_b": x_b.round(6), "segment": segment, "label": label})
    return df.to_csv(index=False)


def train_toy(user: ApiUser, filename: str = "toy.csv") -> dict:
    csv_text = toy_csv()
    up = upload_csv(user, csv_text, filename)
    assert up.status_code == 201, up.text
    dataset_id = up.json()["dataset"]["id"]
    r = user.client.post(
        "/api/v1/training/jobs",
        json={"dataset_id": dataset_id, "task_type": "classification", "target_column": "label", "preset": "quick", "seed": 42},
        headers=user.headers,
    )
    assert r.status_code == 202, r.text
    job = wait_for_job(user, r.json()["id"])
    assert job["status"] == "succeeded" and job["outcome"] == "model_created", job.get("result") or job
    model_id = job["result"]["model_id"]
    schema = user.client.get(f"/api/v1/models/{model_id}/schema", headers=user.headers).json()["input_schema"]
    payload = {}
    for f in schema["features"]:
        if f["input_type"] in ("number", "integer"):
            payload[f["name"]] = round((f["min"] + f["max"]) / 2, 4)
        else:
            payload[f["name"]] = f["categories"][0]
    pred = user.client.post("/api/v1/predictions/single", json={"model_id": model_id, "input": payload}, headers=user.headers)
    assert pred.status_code == 201, pred.text
    source = pd.read_csv(pd.io.common.StringIO(csv_text))
    batch_resp = user.client.post(
        "/api/v1/predictions/batch",
        data={"model_id": model_id},
        files={"file": ("batch.csv", source.head(6).to_csv(index=False).encode("utf-8"), "text/csv")},
        headers=user.headers,
    )
    assert batch_resp.status_code == 201, batch_resp.text
    batch = batch_resp.json()["batch"]
    rep = user.client.post("/api/v1/reports", json={"model_id": model_id, "format": "pdf"}, headers=user.headers)
    assert rep.status_code == 202, rep.text
    report_id = rep.json()["report"]["id"]
    deadline = time.time() + 120
    meta = None
    while time.time() < deadline:
        meta = user.client.get(f"/api/v1/reports/{report_id}", headers=user.headers).json()["report"]
        if meta["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.25)
    assert meta and meta["status"] == "succeeded", meta
    return {
        "user": user,
        "dataset_id": dataset_id,
        "job_id": job["id"],
        "model_id": model_id,
        "input": payload,
        "prediction_id": pred.json()["prediction_id"],
        "batch_id": batch["id"],
        "report_id": report_id,
    }


@pytest.fixture(scope="module")
def owner(client):
    user = register_user(client, name="Owner User")
    return train_toy(user)


def _assert_hidden(resp, label: str):
    assert resp.status_code in (403, 404), f"{label}: expected 404, got {resp.status_code} {resp.text[:200]}"
    if resp.status_code == 404:
        # Responses for other users' objects must not reveal that the object exists.
        body = resp.json()
        assert body["error"]["code"] == "NOT_FOUND"


def test_other_user_cannot_touch_datasets(client, owner, make_user):
    o: ApiUser = owner["user"]
    ds = owner["dataset_id"]
    b = make_user(client)
    h = b.headers
    for method, url in [
        ("GET", f"/api/v1/datasets/{ds}"),
        ("GET", f"/api/v1/datasets/{ds}/analysis"),
        ("GET", f"/api/v1/datasets/{ds}/preview"),
        ("GET", f"/api/v1/datasets/{ds}/versions"),
        ("GET", f"/api/v1/datasets/{ds}/task-suggestions"),
        ("GET", f"/api/v1/datasets/{ds}/leakage-check?target=label&task_type=classification"),
        ("DELETE", f"/api/v1/datasets/{ds}"),
    ]:
        _assert_hidden(b.client.request(method, url, headers=h), url)
    assert b.client.patch(f"/api/v1/datasets/{ds}", json={"name": "stolen"}, headers=h).status_code == 404
    tr = b.client.post(f"/api/v1/datasets/{ds}/transform", json={"actions": [{"action": "trim_whitespace"}]}, headers=h)
    assert tr.status_code == 404
    listing = b.client.get("/api/v1/datasets", headers=h).json()
    assert all(item["id"] != ds for item in listing["items"])
    # Owner still sees the dataset unchanged.
    still = o.client.get(f"/api/v1/datasets/{ds}", headers=o.headers)
    assert still.status_code == 200 and still.json()["dataset"]["name"] != "stolen"


def test_other_user_cannot_touch_training_models_predictions_reports(client, owner, make_user):
    o: ApiUser = owner["user"]
    b = make_user(client)
    h = b.headers
    job_id, model_id, pred_id, batch_id, report_id = (
        owner["job_id"],
        owner["model_id"],
        owner["prediction_id"],
        owner["batch_id"],
        owner["report_id"],
    )
    requests_ = [
        ("GET", f"/api/v1/training/jobs/{job_id}", None),
        ("POST", f"/api/v1/training/jobs/{job_id}/cancel", None),
        ("POST", f"/api/v1/training/jobs/{job_id}/retry", None),
        ("DELETE", f"/api/v1/training/jobs/{job_id}", None),
        ("GET", f"/api/v1/models/{model_id}", None),
        ("PATCH", f"/api/v1/models/{model_id}", {"name": "stolen"}),
        ("DELETE", f"/api/v1/models/{model_id}", None),
        ("GET", f"/api/v1/models/{model_id}/schema", None),
        ("GET", f"/api/v1/models/{model_id}/evaluation", None),
        ("GET", f"/api/v1/models/{model_id}/explain", None),
        ("POST", f"/api/v1/models/{model_id}/explain/local", {"input": owner["input"]}),
        ("GET", f"/api/v1/analytics/{model_id}", None),
        ("POST", "/api/v1/predictions/single", {"model_id": model_id, "input": owner["input"]}),
        ("GET", f"/api/v1/predictions/{pred_id}", None),
        ("DELETE", f"/api/v1/predictions/{pred_id}", None),
        ("GET", f"/api/v1/predictions/batch/{batch_id}", None),
        ("GET", f"/api/v1/predictions/batch/{batch_id}/download", None),
        ("DELETE", f"/api/v1/predictions/{batch_id}", None),
        ("GET", f"/api/v1/reports/{report_id}", None),
        ("GET", f"/api/v1/reports/{report_id}/download-link", None),
        ("GET", f"/api/v1/reports/{report_id}/download", None),
        ("POST", "/api/v1/reports", {"model_id": model_id, "format": "csv"}),
        ("POST", "/api/v1/assistant/chat", {"message": "Summarize my model", "model_id": model_id}),
        ("POST", "/api/v1/assistant/chat", {"message": "Describe this dataset", "dataset_id": owner["dataset_id"]}),
    ]
    for method, url, body in requests_:
        kwargs = {"headers": h}
        if body is not None:
            kwargs["json"] = body
        resp = b.client.request(method, url, **kwargs)
        _assert_hidden(resp, f"{method} {url}")

    # Uploading a batch against another user's model is hidden too.
    up = b.client.post(
        "/api/v1/predictions/batch",
        data={"model_id": model_id},
        files={"file": ("batch.csv", b"x_a,x_b,segment\n0.1,1.0,basic\n", "text/csv")},
        headers=h,
    )
    assert up.status_code == 404

    # A forged-but-validly-signed download token for user B cannot read user A's report.
    forged = create_download_token(b.user["id"], report_id)
    assert b.client.get(f"/api/v1/reports/{report_id}/download?token={forged}").status_code == 404
    # A token for a non-existent report or tampered token fails.
    assert b.client.get(f"/api/v1/reports/{report_id}/download?token=not-a-token").status_code == 401

    # Lists and history are scoped to the caller.
    assert b.client.get("/api/v1/training/jobs", headers=h).json()["items"] == []
    assert b.client.get("/api/v1/models", headers=h).json()["items"] == []
    assert b.client.get("/api/v1/predictions/history", headers=h).json()["items"] == []
    assert b.client.get("/api/v1/reports", headers=h).json()["items"] == []

    # Owner's resources are intact.
    assert o.client.get(f"/api/v1/models/{model_id}", headers=o.headers).status_code == 200
    assert o.client.get(f"/api/v1/predictions/{pred_id}", headers=o.headers).status_code == 200
    assert o.client.get(f"/api/v1/training/jobs/{job_id}", headers=o.headers).status_code == 200


def test_refresh_token_cannot_be_used_as_access_token(client, make_user):
    u = make_user(client)
    r = client.post("/api/v1/auth/login", json={"email": u.email, "password": u.password})
    refresh = r.cookies.get("refresh_token")
    assert refresh  # refresh token is delivered only as an httpOnly cookie
    assert "refresh_token" not in r.json() and "refresh_token" not in r.text
    me = client.get("/api/v1/users/me", headers={"Authorization": f"Bearer {refresh}"})
    assert me.status_code == 401


def test_normal_user_gets_403_on_all_admin_routes(client, owner, make_user):
    b = make_user(client)
    h = b.headers
    for method, url, body in [
        ("GET", "/api/v1/admin/users", None),
        ("PATCH", f"/api/v1/admin/users/{owner['user'].user['id']}/quota", {"quota_override": {"max_datasets": 1}}),
        ("PATCH", f"/api/v1/admin/users/{owner['user'].user['id']}/status", {"status": "disabled", "reason": "x"}),
        ("GET", "/api/v1/admin/audit-logs", None),
        ("GET", "/api/v1/admin/metrics", None),
        ("GET", "/api/v1/admin/feature-flags", None),
        ("PATCH", "/api/v1/admin/feature-flags/what_if_analysis", {"enabled": True}),
    ]:
        kwargs = {"headers": h}
        if body is not None:
            kwargs["json"] = body
        r = b.client.request(method, url, **kwargs)
        assert r.status_code == 403, f"{method} {url}: {r.status_code} {r.text[:200]}"
        assert r.json()["error"]["code"] == "FORBIDDEN"


def _make_admin(client, user: ApiUser) -> ApiUser:
    db = SessionLocal()
    try:
        row = db.get(User, user.user["id"])
        row.role = "admin"
        db.commit()
    finally:
        db.close()
    return user


def test_admin_quota_status_audit_and_feature_flags(client, make_user):
    admin = _make_admin(client, make_user(client))
    ah = admin.headers
    target = make_user(client)

    users = client.get(f"/api/v1/admin/users?q={target.email}", headers=ah)
    assert users.status_code == 200, users.text
    found = [u for u in users.json()["items"] if u["email"] == target.email]
    assert found and found[0]["role"] == "user"
    target_id = target.user["id"]

    # Quota override: dataset cap of 1.
    q = client.patch(f"/api/v1/admin/users/{target_id}/quota", json={"quota_override": {"max_datasets": 1}}, headers=ah)
    assert q.status_code == 200 and q.json()["user"]["quota_override"] == {"max_datasets": 1}
    assert upload_csv(target, toy_csv(), "one.csv").status_code == 201
    second = upload_csv(target, toy_csv(seed=9), "two.csv")
    assert second.status_code == 409
    assert second.json()["error"]["code"] == "QUOTA_EXCEEDED"
    assert second.json()["error"]["details"]["quota"] == "max_datasets"
    # The quota is enforced server-side and an admin reset restores the default.
    assert client.patch(f"/api/v1/admin/users/{target_id}/quota", json={"quota_override": {}}, headers=ah).status_code == 200
    assert upload_csv(target, toy_csv(seed=9), "two.csv").status_code == 201

    # Metrics and audit log.
    metrics = client.get("/api/v1/admin/metrics", headers=ah)
    assert metrics.status_code == 200
    md = metrics.json()
    assert {"users", "datasets", "training_jobs", "models", "predictions", "reports", "audit_logs"}.issubset(md.keys())
    assert md["users"]["admins"] >= 1 and md["users"]["total"] >= 2
    logs = client.get(f"/api/v1/admin/audit-logs?action=admin.quota_updated&actor_user_id={admin.user['id']}", headers=ah)
    assert logs.status_code == 200 and logs.json()["items"]
    assert all(i["action"] == "admin.quota_updated" for i in logs.json()["items"])
    assert any(i["resource_id"] == target_id for i in logs.json()["items"])
    login_logs = client.get("/api/v1/admin/audit-logs?action=admin.users_viewed", headers=ah)
    assert login_logs.json()["items"]

    # Feature flags: v1.1 feature can be toggled; v2 domain engines cannot be enabled.
    flags = client.get("/api/v1/admin/feature-flags", headers=ah)
    assert flags.status_code == 200
    keys = {f["key"]: f for f in flags.json()["flags"]}
    assert keys["what_if_analysis"]["enabled"] is False and keys["domain_business"]["enabled"] is False
    on = client.patch("/api/v1/admin/feature-flags/what_if_analysis", json={"enabled": True}, headers=ah)
    assert on.status_code == 200
    assert {f["key"]: f for f in on.json()["flags"]}["what_if_analysis"]["enabled"] is True
    assert client.patch("/api/v1/admin/feature-flags/what_if_analysis", json={"enabled": False}, headers=ah).status_code == 200
    blocked = client.patch("/api/v1/admin/feature-flags/domain_business", json={"enabled": True}, headers=ah)
    assert blocked.status_code == 409 and blocked.json()["error"]["code"] == "CONFLICT"
    assert client.patch("/api/v1/admin/feature-flags/made_up_key", json={"enabled": True}, headers=ah).status_code == 404

    # Disabling a user revokes their sessions immediately.
    st = client.patch(f"/api/v1/admin/users/{target_id}/status", json={"status": "disabled", "reason": "security test"}, headers=ah)
    assert st.status_code == 200 and st.json()["sessions_revoked"] >= 1
    denied = target.client.get("/api/v1/users/me", headers=target.headers)
    assert denied.status_code in (401, 403)
    relog = client.post("/api/v1/auth/login", json={"email": target.email, "password": target.password})
    assert relog.status_code in (401, 403)
    # Admin cannot disable themselves.
    self_disable = client.patch(f"/api/v1/admin/users/{admin.user['id']}/status", json={"status": "disabled", "reason": "x"}, headers=ah)
    assert self_disable.status_code == 422
    # Re-enable restores access after a fresh login.
    assert client.patch(f"/api/v1/admin/users/{target_id}/status", json={"status": "active", "reason": "restored"}, headers=ah).status_code == 200
    relog2 = client.post("/api/v1/auth/login", json={"email": target.email, "password": target.password})
    assert relog2.status_code == 200


def test_tampered_artifact_is_blocked(client, make_user):
    user = make_user(client)
    ctx = train_toy(user, "tamper.csv")
    model_id = ctx["model_id"]
    storage = get_storage()
    db = SessionLocal()
    try:
        row = db.get(TrainedModel, model_id)
        key, original = row.artifact_storage_key, None
        original = storage.read_bytes(key)
    finally:
        db.close()
    try:
        storage.save_bytes(key, original + b"tampered")
        r = client.post("/api/v1/predictions/single", json={"model_id": model_id, "input": ctx["input"]}, headers=user.headers)
        assert r.status_code == 409
        assert r.json()["error"]["code"] == "MODEL_INCOMPATIBLE"
        # Report download for a tampered model artifact is fine (uses stored data), but loading the model is not.
        explain = client.post(f"/api/v1/models/{model_id}/explain/local", json={"input": ctx["input"]}, headers=user.headers)
        assert explain.status_code == 409 and explain.json()["error"]["code"] == "MODEL_INCOMPATIBLE"
    finally:
        storage.save_bytes(key, original)
    ok = client.post("/api/v1/predictions/single", json={"model_id": model_id, "input": ctx["input"]}, headers=user.headers)
    assert ok.status_code == 201, ok.text

    # A hash/signature mismatch must be caught even if the stored hash is replaced.
    db = SessionLocal()
    try:
        row = db.get(TrainedModel, model_id)
        original_sha, original_sig = row.artifact_sha256, row.signature
        row.artifact_sha256 = "0" * 64
        row.signature = "0" * 64
        db.commit()
    finally:
        db.close()
    try:
        r2 = client.post("/api/v1/predictions/single", json={"model_id": model_id, "input": ctx["input"]}, headers=user.headers)
        assert r2.status_code == 409 and r2.json()["error"]["code"] == "MODEL_INCOMPATIBLE"
    finally:
        db = SessionLocal()
        try:
            row = db.get(TrainedModel, model_id)
            row.artifact_sha256, row.signature = original_sha, original_sig
            db.commit()
        finally:
            db.close()


def test_upload_hardening_and_formula_scan(client, make_user):
    user = make_user(client)
    h = user.headers

    def post(content: bytes, filename: str, mime: str = "application/octet-stream"):
        return client.post("/api/v1/datasets/upload", files={"file": (filename, content, mime)}, headers=h)

    exe = post(b"MZ\x90\x00\x03\x00\x00\x00This program cannot be run", "payload.exe")
    assert exe.status_code == 415 and exe.json()["error"]["code"] == "UNSUPPORTED_FILE"
    text_nul = post(b"a,b\n1,2\x00\n", "data.csv", "text/csv")
    assert text_nul.status_code in (400, 415) and text_nul.json()["error"]["code"] in ("UNSUPPORTED_FILE", "PARSE_FAILED")
    corrupt_xlsx = post(b"PK\x03\x04this is not a real workbook", "book.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    assert corrupt_xlsx.status_code == 400 and corrupt_xlsx.json()["error"]["code"] == "PARSE_FAILED"
    empty = post(b"", "empty.csv", "text/csv")
    assert empty.status_code == 400 and empty.json()["error"]["code"] == "PARSE_FAILED"
    header_only = post(b"a,b,c\n", "header.csv", "text/csv")
    assert header_only.status_code == 400 and header_only.json()["error"]["code"] == "PARSE_FAILED"
    wrong_ext = post(b"a,b\n1,2\n", "data.pdf", "application/pdf")
    assert wrong_ext.status_code == 415

    # Formula injection payloads: flagged in the profile, never executed or trusted.
    rows = ["name,amount,label"] + [f"user{i},=1+1,{i % 2}" for i in range(60)]
    up = post(("\n".join(rows) + "\n").encode(), "formulas.csv", "text/csv")
    assert up.status_code == 201, up.text
    quality = up.json()["analysis"]["quality"]
    profile = up.json()["analysis"]["profile"]
    assert profile["overview"]["formula_cells"] >= 60
    assert "amount" in profile["overview"]["formula_columns"]
    assert quality["score"] <= 100

    # Huge column count is rejected at parse time.
    wide_header = ",".join(f"c{i}" for i in range(600))
    wide_row = ",".join("1" for _ in range(600))
    wide = post((wide_header + "\n" + wide_row + "\n").encode(), "wide.csv", "text/csv")
    assert wide.status_code in (400, 422)
    assert wide.json()["error"]["code"] in ("VALIDATION_ERROR", "PARSE_FAILED")
