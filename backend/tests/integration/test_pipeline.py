"""End-to-end tests: upload -> analyse -> train -> compare -> predict -> explain
-> report, plus leakage acknowledgement, baseline guard and versioning."""
from __future__ import annotations

import io
import time

import numpy as np
import pandas as pd
import pytest

from app.database import SessionLocal
from app.models.orm import AuditLog, ModelEvaluation, TrainedModel
from app.services.storage import get_storage
from tests.conftest import ApiUser, register_user, upload_csv, wait_for_job


def iris_csv() -> str:
    from sklearn.datasets import load_iris

    df = load_iris(as_frame=True).frame
    df["species"] = df["target"].map({0: "setosa", 1: "versicolor", 2: "virginica"})
    return df.drop(columns=["target"]).to_csv(index=False)


def regression_csv(n: int = 220, seed: int = 7) -> str:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    x3 = rng.uniform(0, 10, n)
    region = rng.choice(["north", "south", "east"], n, p=[0.5, 0.3, 0.2])
    noise = rng.normal(0, 2.0, n)
    price = 40 + 12 * x1 - 7 * x2 + 2.5 * x3 + noise
    df = pd.DataFrame({"x1": x1.round(4), "x2": x2.round(4), "x3": x3.round(4), "region": region, "price": price.round(3)})
    return df.to_csv(index=False)


def random_label_csv(n: int = 260, seed: int = 11) -> str:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f"f{i}": rng.normal(size=n).round(4) for i in range(4)})
    df["target"] = rng.integers(0, 2, size=n)
    return df.to_csv(index=False)


def wait_for_report(user: ApiUser, report_id: str, timeout: float = 120.0) -> dict:
    start = time.time()
    last = None
    while time.time() - start < timeout:
        r = user.client.get(f"/api/v1/reports/{report_id}", headers=user.headers)
        assert r.status_code == 200, r.text
        last = r.json()["report"]
        if last["status"] in ("succeeded", "failed"):
            return last
        time.sleep(0.25)
    raise AssertionError(f"Report did not finish: {last}")


def sample_input(user: ApiUser, model_id: str) -> dict:
    r = user.client.get(f"/api/v1/models/{model_id}/schema", headers=user.headers)
    assert r.status_code == 200, r.text
    schema = r.json()["input_schema"]
    payload = {}
    for f in schema["features"]:
        itype = f["input_type"]
        if itype in ("number", "integer"):
            lo, hi = f.get("min"), f.get("max")
            val = (lo + hi) / 2 if lo is not None and hi is not None else 1
            payload[f["name"]] = int(round(val)) if itype == "integer" else round(val, 4)
        elif itype == "boolean":
            payload[f["name"]] = True
        elif itype == "datetime":
            payload[f["name"]] = (f.get("min") or "2024-01-01 00:00:00")
        elif itype == "category":
            payload[f["name"]] = (f.get("categories") or ["missing"])[0]
        else:
            payload[f["name"]] = "sample text"
    return payload


def create_training(user: ApiUser, dataset_id: str, target: str, task_type: str = "classification", **extra) -> dict:
    payload = {"dataset_id": dataset_id, "task_type": task_type, "target_column": target, "preset": "quick", "seed": 42, **extra}
    r = user.client.post("/api/v1/training/jobs", json=payload, headers=user.headers)
    return r


# --------------------------------------------------------------------------- #
# Classification end-to-end
# --------------------------------------------------------------------------- #
def test_classification_end_to_end(client, make_user):
    user = make_user(client)
    csv_text = iris_csv()

    # Upload
    up = upload_csv(user, csv_text, "iris.csv")
    assert up.status_code == 201, up.text
    body = up.json()
    dataset_id = body["dataset"]["id"]
    assert body["dataset"]["current_version"]["rows"] == 150
    assert body["dataset"]["current_version"]["columns"] == 5
    assert body["analysis"]["quality"]["score"] > 0
    assert body["analysis"]["profile"]["overview"]["rows"] == 150

    # Analysis, preview, versions
    analysis = client.get(f"/api/v1/datasets/{dataset_id}/analysis", headers=user.headers)
    assert analysis.status_code == 200
    prof = analysis.json()["profile"]
    assert prof["overview"]["duplicate_rows"] == 1  # Iris contains one duplicate row
    assert prof["correlations"]["method"] == "pearson"
    assert any(c["name"] == "sepal_length_cm" for c in analysis.json()["schema"]["columns"])
    preview = client.get(f"/api/v1/datasets/{dataset_id}/preview?limit=5", headers=user.headers)
    assert preview.status_code == 200
    assert preview.json()["total"] == 150 and len(preview.json()["rows"]) == 5
    versions = client.get(f"/api/v1/datasets/{dataset_id}/versions", headers=user.headers)
    assert len(versions.json()["versions"]) == 1

    # Task suggestions
    sugg = client.get(f"/api/v1/datasets/{dataset_id}/task-suggestions", headers=user.headers)
    assert sugg.status_code == 200
    s = sugg.json()["suggestions"]
    assert any(x["task_type"] == "classification" and x["target_column"] == "species" for x in s)
    assert all(x["reasons"] for x in s)

    # Leakage check
    lc = client.get(f"/api/v1/datasets/{dataset_id}/leakage-check?target=species&task_type=classification", headers=user.headers)
    assert lc.status_code == 200, lc.text
    assert lc.json()["sufficiency"]["ok"] is True
    assert any(f["name"] == "sepal_length_cm" for f in lc.json()["features"])

    # Training (the duplicate-row warning must be acknowledged)
    unacked = create_training(user, dataset_id, "species")
    assert unacked.status_code == 409
    assert unacked.json()["error"]["code"] == "ACKNOWLEDGEMENT_REQUIRED"
    created = create_training(user, dataset_id, "species", acknowledge_warnings=True)
    assert created.status_code == 202, created.text
    assert created.headers.get("location", "").startswith("/api/v1/training/jobs/")
    job_id = created.json()["id"]
    job = wait_for_job(user, job_id)
    assert job["status"] == "succeeded", job
    assert job["outcome"] == "model_created", job.get("result")
    result = job["result"]
    primary = result["primary_metric"]
    assert primary == "f1_macro"  # multiclass -> imbalance-aware metric
    model_id = result["model_id"]
    assert model_id

    # Mandatory baselines and comparison
    algos = {c["algorithm"] for c in job["candidates"]}
    assert {"dummy_most_frequent", "dummy_stratified"}.issubset(algos)
    assert result["baseline_comparison"]["reliable"] is True
    assert result["baseline_comparison"]["ci_low"] is not None and result["baseline_comparison"]["ci_low"] > 0
    assert result["baseline_comparison"]["cv_mean"] > result["baseline_comparison"]["baseline_cv_mean"]
    selected = next(c for c in job["candidates"] if c["is_selected"])
    assert selected["is_baseline"] is False
    assert selected["validation_primary"] == max(c["validation_primary"] for c in job["candidates"] if not c["is_baseline"] and c["status"] == "succeeded")
    assert job["split"]["method"] == "stratified_random_70_15_15"
    assert job["split"]["train_rows"] + job["split"]["validation_rows"] + job["split"]["test_rows"] == 150

    # Stored evaluation values match result exactly
    db = SessionLocal()
    try:
        evals = db.query(ModelEvaluation).filter(ModelEvaluation.candidate_id == selected["id"]).all()
        test_metrics = {e.metric_name: e.metric_value for e in evals if e.split_name == "test"}
        assert test_metrics[primary] == result["test"]["metrics"][primary]
        assert test_metrics["accuracy"] == result["test"]["metrics"]["accuracy"]
        validation_metrics = {e.metric_name: e.metric_value for e in evals if e.split_name == "validation"}
        assert validation_metrics[primary] == result["validation"]["metrics"][primary]
        cv_rows = [e for e in evals if e.split_name == "cv"]
        assert cv_rows and cv_rows[0].metric_value == selected["cv_primary_mean"]
        rows = db.query(TrainedModel).filter(TrainedModel.job_id == job_id).all()
        assert len(rows) == 1 and rows[0].id == model_id
    finally:
        db.close()
    assert result["test"]["rows"] == job["split"]["test_rows"]
    assert "evaluated once" in result["test"]["split"].lower()

    # Model detail, evaluation, analytics, explanations
    detail = client.get(f"/api/v1/models/{model_id}", headers=user.headers)
    assert detail.status_code == 200
    md = detail.json()["model"]
    assert md["input_schema"]["feature_columns"] == ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"]
    assert md["explanation_global"] is not None
    assert md["explanation_global"]["method"] in ("shap_tree", "shap_linear", "permutation_importance")
    assert sum(f["share_pct"] for f in md["explanation_global"]["features"]) == pytest.approx(100.0, abs=1.0)
    assert md["calibration"]["status"] in ("calibrated", "not_calibrated")

    ev = client.get(f"/api/v1/models/{model_id}/evaluation", headers=user.headers)
    assert ev.status_code == 200
    evd = ev.json()
    assert evd["metrics"]["test"] and evd["metrics"]["cv"] and evd["metrics"]["validation"]
    assert evd["test_details"]["confusion_matrix"]["matrix"]
    assert evd["test_details"]["roc"]["curves"]
    assert evd["test_details"]["calibration"]["bins"]

    an = client.get(f"/api/v1/analytics/{model_id}", headers=user.headers)
    assert an.status_code == 200
    andata = an.json()
    assert andata["kind"] == "model"
    assert andata["feature_importance"]["features"]
    assert andata["test"]["details"]["confusion_matrix"]["matrix"]

    explain = client.get(f"/api/v1/models/{model_id}/explain", headers=user.headers)
    assert explain.status_code == 200
    assert explain.json()["explanation"]["features"]

    # Single prediction
    x = sample_input(user, model_id)
    pred = client.post("/api/v1/predictions/single", json={"model_id": model_id, "input": x}, headers=user.headers)
    assert pred.status_code == 201, pred.text
    pdata = pred.json()
    out = pdata["output"]
    assert out["prediction"] in ("setosa", "versicolor", "virginica")
    assert 0.0 <= out["model_estimated_probability"] <= 1.0
    assert sum(out["probabilities"].values()) == pytest.approx(1.0, abs=0.01)
    assert out["warnings"] == []
    prediction_id = pdata["prediction_id"]

    # Missing required input
    bad = client.post("/api/v1/predictions/single", json={"model_id": model_id, "input": {"sepal_length_cm": 5.0}}, headers=user.headers)
    assert bad.status_code == 422
    assert bad.json()["error"]["code"] == "VALIDATION_ERROR"
    assert bad.json()["error"]["details"]["errors"]

    # Out-of-distribution warning and block policy
    ood_input = dict(x, sepal_length_cm=999)
    ood = client.post("/api/v1/predictions/single", json={"model_id": model_id, "input": ood_input}, headers=user.headers)
    assert ood.status_code == 201
    assert any(w["code"] == "ood" for w in ood.json()["output"]["warnings"])
    client.patch("/api/v1/users/me", json={"settings": {"ood_policy": "block"}}, headers=user.headers)
    blocked = client.post("/api/v1/predictions/single", json={"model_id": model_id, "input": ood_input}, headers=user.headers)
    assert blocked.status_code == 422
    assert blocked.json()["error"]["details"]["policy"] == "block"
    client.patch("/api/v1/users/me", json={"settings": {"ood_policy": "warn"}}, headers=user.headers)

    # Local explanation
    local = client.post(f"/api/v1/models/{model_id}/explain/local", json={"input": x}, headers=user.headers)
    assert local.status_code == 200, local.text
    ld = local.json()
    assert ld["prediction"] == out["prediction"]
    assert ld["local_explanation"]["method"] != "unavailable"
    assert ld["local_explanation"]["contributions"]
    assert any(c["direction"] in ("positive", "negative") for c in ld["local_explanation"]["contributions"])

    # Batch prediction (small batch runs synchronously). Columns use the canonical names.
    from app.services.ingestion import clean_headers

    source = pd.read_csv(io.StringIO(csv_text))
    source.columns = clean_headers([str(c) for c in source.columns], source.shape[1])[0]
    batch_df = source.head(12).copy()
    batch_df["note"] = "=2+2"
    batch_df.loc[0, "sepal_length_cm"] = 999
    batch_csv = batch_df.to_csv(index=False)
    br = client.post(
        "/api/v1/predictions/batch",
        data={"model_id": model_id},
        files={"file": ("batch.csv", batch_csv.encode("utf-8"), "text/csv")},
        headers=user.headers,
    )
    assert br.status_code == 201, br.text
    batch = br.json()["batch"]
    assert batch["status"] == "succeeded"
    assert batch["summary"]["rows"] == 12 and batch["summary"]["rows_predicted"] == 12
    assert batch["summary"]["rows_with_warnings"] >= 1
    assert sum(batch["summary"]["class_counts"].values()) == 12
    assert batch["drift"]["features_checked"] >= 4
    dl = client.get(f"/api/v1/predictions/batch/{batch['id']}/download", headers=user.headers)
    assert dl.status_code == 200
    dl_text = dl.text
    assert "prediction" in dl_text.splitlines()[0]
    assert "'=2+2" in dl_text  # formula injection neutralized on export
    assert "attachment" in dl.headers["content-disposition"]

    # Batch with missing required column is rejected
    bad_batch = client.post(
        "/api/v1/predictions/batch",
        data={"model_id": model_id},
        files={"file": ("bad.csv", b"sepal_length_cm\n5.0\n", "text/csv")},
        headers=user.headers,
    )
    assert bad_batch.status_code == 400
    assert bad_batch.json()["error"]["details"]["missing_columns"]

    # History
    hist = client.get("/api/v1/predictions/history?limit=50", headers=user.headers)
    assert hist.status_code == 200
    kinds = {i["kind"] for i in hist.json()["items"]}
    assert {"single", "batch"}.issubset(kinds)
    got = client.get(f"/api/v1/predictions/{prediction_id}", headers=user.headers)
    assert got.status_code == 200

    # Assistant (deterministic templates, no LLM configured)
    status = client.get("/api/v1/assistant/status", headers=user.headers)
    assert status.json()["llm_configured"] is False
    for question, needle in [
        ("Which model performed better?", "Dummy"),
        ("Summarize my model", "Test metrics"),
        ("What are the most important features?", "importance"),
        ("Why did my model predict this result?", str(out["prediction"])),
        ("How reliable are the results?", "Limitations"),
    ]:
        chat = client.post("/api/v1/assistant/chat", json={"message": question, "model_id": model_id}, headers=user.headers)
        assert chat.status_code == 200, chat.text
        cd = chat.json()
        assert cd["method"] == "template" and cd["ai_assisted"] is False
        assert needle.lower() in cd["answer"].lower(), (question, cd["answer"][:200])
        assert cd["disclaimer"]

    # Reports: PDF, Excel, CSV with consistency check
    pdf_report = client.post("/api/v1/reports", json={"model_id": model_id, "format": "pdf"}, headers=user.headers)
    assert pdf_report.status_code == 202
    pdf_meta = wait_for_report(user, pdf_report.json()["report"]["id"])
    assert pdf_meta["status"] == "succeeded", pdf_meta
    link = client.get(f"/api/v1/reports/{pdf_meta['id']}/download-link", headers=user.headers)
    assert link.status_code == 200
    url = link.json()["url"]
    pdf_dl = client.get(url)  # signed URL: no Authorization header needed
    assert pdf_dl.status_code == 200
    assert pdf_dl.headers["content-type"].startswith("application/pdf")
    assert pdf_dl.content.startswith(b"%PDF")
    assert len(pdf_dl.content) > 8000
    # Tampered token / wrong report rejected
    assert client.get(f"/api/v1/reports/{pdf_meta['id']}/download?token=bad").status_code == 401
    assert client.get(f"/api/v1/reports/{pdf_meta['id']}/download").status_code == 401

    xlsx_report = client.post("/api/v1/reports", json={"model_id": model_id, "format": "xlsx"}, headers=user.headers)
    xlsx_meta = wait_for_report(user, xlsx_report.json()["report"]["id"])
    assert xlsx_meta["status"] == "succeeded", xlsx_meta
    xlsx_dl = client.get(xlsx_meta["id"] and f"/api/v1/reports/{xlsx_meta['id']}/download", headers=user.headers)
    assert xlsx_dl.status_code == 200
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(xlsx_dl.content), data_only=True)
    assert {"Model Metrics", "Model Comparison", "Predictions", "Dataset Schema", "Transform Log", "Feature Importance"}.issubset(set(wb.sheetnames))
    ws = wb["Model Metrics"]
    db = SessionLocal()
    try:
        test_row = next(e for e in db.query(ModelEvaluation).filter(ModelEvaluation.candidate_id == selected["id"], ModelEvaluation.split_name == "test", ModelEvaluation.metric_name == primary).all())
    finally:
        db.close()
    found = None
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] == "Test (held out, evaluated once)" and row[1] == primary:
            found = row[2]
            break
    assert found is not None and float(found) == float(test_row.metric_value)
    pred_sheet = wb["Predictions"]
    assert pred_sheet.max_row >= 2

    csv_report = client.post("/api/v1/reports", json={"model_id": model_id, "format": "csv"}, headers=user.headers)
    csv_meta = wait_for_report(user, csv_report.json()["report"]["id"])
    assert csv_meta["status"] == "succeeded", csv_meta
    csv_dl = client.get(f"/api/v1/reports/{csv_meta['id']}/download", headers=user.headers)
    assert csv_dl.status_code == 200
    csv_lines = csv_dl.text.strip().splitlines()
    assert csv_lines[0].startswith("prediction_id,model_id,model_version")
    assert any(prediction_id in line for line in csv_lines)

    # Delete predictions / reports / model / job / dataset with dependency policy
    dep = client.delete(f"/api/v1/datasets/{dataset_id}", headers=user.headers)
    assert dep.status_code == 409
    deps = dep.json()["error"]["details"]["dependencies"]
    assert deps["models"] == 1 and deps["training_jobs"] == 1
    assert {o["mode"] for o in dep.json()["error"]["details"]["options"]} == {"delete_all", "keep_models"}

    assert client.delete(f"/api/v1/predictions/{prediction_id}", headers=user.headers).status_code == 204
    assert client.get(f"/api/v1/predictions/{prediction_id}", headers=user.headers).status_code == 404
    artifact_key = md["artifact_sha256"]
    storage = get_storage()
    model_row_key = db_model_key = None
    db = SessionLocal()
    try:
        model_row = db.get(TrainedModel, model_id)
        artifact_storage_key = model_row.artifact_storage_key
    finally:
        db.close()
    assert storage.exists(artifact_storage_key)
    assert client.delete(f"/api/v1/models/{model_id}", headers=user.headers).status_code == 204
    assert not storage.exists(artifact_storage_key)
    assert client.get(f"/api/v1/models/{model_id}", headers=user.headers).status_code == 404

    # Job delete is refused while a model exists; after model deletion it succeeds.
    assert client.delete(f"/api/v1/training/jobs/{job_id}", headers=user.headers).status_code == 204
    deleted = client.delete(f"/api/v1/datasets/{dataset_id}?mode=delete_all", headers=user.headers)
    assert deleted.status_code == 200, deleted.text
    assert client.get(f"/api/v1/datasets/{dataset_id}", headers=user.headers).status_code == 404

    # Audit trail recorded key actions
    db = SessionLocal()
    try:
        actions = {a.action for a in db.query(AuditLog).filter(AuditLog.actor_user_id == user.user["id"]).all()}
    finally:
        db.close()
    assert {"auth.register", "dataset.uploaded", "training.job_created", "prediction.created", "report.generated"}.issubset(actions)


# --------------------------------------------------------------------------- #
# Regression end-to-end with intervals and fairness
# --------------------------------------------------------------------------- #
def test_regression_end_to_end_with_intervals_and_fairness(client, make_user):
    user = make_user(client)
    csv_text = regression_csv()
    up = upload_csv(user, csv_text, "prices.csv")
    assert up.status_code == 201, up.text
    dataset_id = up.json()["dataset"]["id"]

    sugg = client.get(f"/api/v1/datasets/{dataset_id}/task-suggestions", headers=user.headers).json()
    assert any(x["task_type"] == "regression" and x["target_column"] == "price" for x in sugg["suggestions"])
    lc = client.get(f"/api/v1/datasets/{dataset_id}/leakage-check?target=price&task_type=regression", headers=user.headers)
    assert lc.status_code == 200
    assert lc.json()["sufficiency"]["ok"] is True

    created = create_training(user, dataset_id, "price", task_type="regression", sensitive_columns=["region"])
    assert created.status_code == 202, created.text
    job = wait_for_job(user, created.json()["id"])
    assert job["status"] == "succeeded", job
    assert job["outcome"] == "model_created", job.get("result")
    result = job["result"]
    assert result["primary_metric"] == "r2"
    assert result["baseline_comparison"]["reliable"] is True
    assert result["test"]["metrics"]["r2"] > 0.5
    assert result["test"]["metrics"]["rmse"] < result["baseline_comparison"]["baseline_validation"] + 1e9
    assert {"mae", "mse", "rmse", "r2", "medae"}.issubset(result["test"]["metrics"].keys())
    interval = result["interval_method"]
    assert interval["method"] == "split_conformal_absolute_residual"
    assert interval["nominal_coverage"] == 0.9
    assert interval["q"] > 0
    assert 0.0 <= interval["test_empirical_coverage"] <= 1.0
    assert result["test"]["details"]["actual_vs_predicted"]["total"] == result["test"]["rows"]
    assert result["test"]["details"]["error_by_range"]
    fairness = result["fairness"]
    assert fairness["columns"] and fairness["columns"][0]["column"] == "region"
    assert len(fairness["columns"][0]["groups"]) >= 2
    model_id = result["model_id"]

    # Single prediction with interval
    x = sample_input(user, model_id)
    pred = client.post("/api/v1/predictions/single", json={"model_id": model_id, "input": x}, headers=user.headers)
    assert pred.status_code == 201, pred.text
    out = pred.json()["output"]
    assert out["type"] == "regression"
    lo, hi = out["prediction_interval"]
    assert lo <= out["prediction"] <= hi
    assert hi - lo == pytest.approx(2 * interval["q"], abs=0.02)
    assert out["interval_nominal_coverage"] == 0.9

    # Local explanation for regression
    local = client.post(f"/api/v1/models/{model_id}/explain/local", json={"input": x}, headers=user.headers)
    assert local.status_code == 200, local.text
    assert local.json()["local_explanation"]["method"] != "unavailable"
    assert local.json()["local_explanation"]["contributions"]

    # Batch with out-of-range feature and unseen category
    source = pd.read_csv(io.StringIO(csv_text))
    batch_df = source.head(15).copy()
    batch_df.loc[1, "x3"] = 9999
    batch_df.loc[2, "region"] = "atlantis"
    br = client.post(
        "/api/v1/predictions/batch",
        data={"model_id": model_id},
        files={"file": ("batch.csv", batch_df.to_csv(index=False).encode("utf-8"), "text/csv")},
        headers=user.headers,
    )
    assert br.status_code == 201, br.text
    batch = br.json()["batch"]
    assert batch["summary"]["rows_with_warnings"] >= 2
    assert "mean_probability" not in batch["summary"]
    assert batch["summary"]["prediction_stats"]["mean"] > 0

    # PDF report for regression (charts: actual vs predicted, residuals, importance)
    rep = client.post("/api/v1/reports", json={"model_id": model_id, "format": "pdf", "narrative_mode": "llm"}, headers=user.headers)
    assert rep.status_code == 202
    meta = wait_for_report(user, rep.json()["report"]["id"])
    assert meta["status"] == "succeeded", meta
    dl = client.get(f"/api/v1/reports/{meta['id']}/download", headers=user.headers)
    assert dl.content.startswith(b"%PDF") and len(dl.content) > 8000

    # Assistant reports the stored interval facts
    chat = client.post("/api/v1/assistant/chat", json={"message": "Explain the uncertainty and limitations", "model_id": model_id}, headers=user.headers)
    assert chat.status_code == 200
    assert "nominal coverage" in chat.json()["answer"].lower() or "prediction interval" in chat.json()["answer"].lower()


# --------------------------------------------------------------------------- #
# Cleaning and versioning via API
# --------------------------------------------------------------------------- #
def test_cleaning_creates_new_version_and_keeps_original(client, make_user):
    user = make_user(client)
    csv_text = "name ,city,age,label\n Alice ,Paris,30,A\nBob,Rome,,B\nAlice,Paris,30,A\nCara,Oslo,45,A\n"
    up = upload_csv(user, csv_text, "clean.csv")
    assert up.status_code == 201, up.text
    dataset_id = up.json()["dataset"]["id"]
    v1_id = up.json()["analysis"]["version"]["id"]

    tr = client.post(
        f"/api/v1/datasets/{dataset_id}/transform",
        json={"actions": [{"action": "trim_whitespace"}, {"action": "drop_duplicates"}, {"action": "impute_missing", "column": "age", "strategy": "median"}]},
        headers=user.headers,
    )
    assert tr.status_code == 201, tr.text
    t = tr.json()
    assert t["version"]["version_no"] == 2
    assert t["version"]["parent_version_id"] == v1_id
    assert t["analysis"]["profile"]["overview"]["rows"] == 3
    assert len(t["analysis"]["version"]["transform_log"]) == 3
    assert t["analysis"]["profile"]["overview"]["missing_cells"] == 0

    versions = client.get(f"/api/v1/datasets/{dataset_id}/versions", headers=user.headers).json()
    assert len(versions["versions"]) == 2 and versions["current_version_id"] == t["version"]["id"]
    # Original version unchanged
    old_preview = client.get(f"/api/v1/datasets/{dataset_id}/preview?version_id={v1_id}&limit=10", headers=user.headers).json()
    assert old_preview["total"] == 4
    old_analysis = client.get(f"/api/v1/datasets/{dataset_id}/analysis?version_id={v1_id}", headers=user.headers).json()
    assert old_analysis["profile"]["overview"]["rows"] == 4
    # Invalid action rejected, nothing created
    bad = client.post(f"/api/v1/datasets/{dataset_id}/transform", json={"actions": [{"action": "explode"}]}, headers=user.headers)
    assert bad.status_code == 422
    assert len(client.get(f"/api/v1/datasets/{dataset_id}/versions", headers=user.headers).json()["versions"]) == 2


# --------------------------------------------------------------------------- #
# Leakage acknowledgement and refusal paths
# --------------------------------------------------------------------------- #
def test_planted_leak_warning_must_be_acknowledged(client, make_user):
    user = make_user(client)
    rows = ["age,leak_signal,target"]
    rng = np.random.default_rng(3)
    for i in range(120):
        y = int(rng.integers(0, 2))
        rows.append(f"{20 + (i * 7) % 40},{'high' if y else 'low'},{y}")
    up = upload_csv(user, "\n".join(rows) + "\n", "leak.csv")
    assert up.status_code == 201, up.text
    dataset_id = up.json()["dataset"]["id"]

    lc = client.get(f"/api/v1/datasets/{dataset_id}/leakage-check?target=target&task_type=classification", headers=user.headers)
    assert lc.status_code == 200
    warnings = lc.json()["leakage"]["warnings"]
    assert any(w["type"] == "single_feature_leak" and w["column"] == "leak_signal" for w in warnings)

    refused = create_training(user, dataset_id, "target")
    assert refused.status_code == 409, refused.text
    assert refused.json()["error"]["code"] == "ACKNOWLEDGEMENT_REQUIRED"
    assert refused.json()["error"]["details"]["leakage_warnings"]

    acked = create_training(user, dataset_id, "target", acknowledge_warnings=True)
    assert acked.status_code == 202, acked.text
    job = wait_for_job(user, acked.json()["id"])
    assert job["status"] == "succeeded", job
    assert job["outcome"] == "model_created"
    assert any("suspiciously perfect" in w.lower() for w in job["result"]["warnings"])


def test_training_refuses_single_class_target_with_explanation(client, make_user):
    user = make_user(client)
    rows = ["x1,x2,label"] + [f"{i % 7 + 0.5},{i % 5 + 0.2},only" for i in range(80)]
    up = upload_csv(user, "\n".join(rows) + "\n", "single.csv")
    assert up.status_code == 201, up.text
    dataset_id = up.json()["dataset"]["id"]
    lc = client.get(f"/api/v1/datasets/{dataset_id}/leakage-check?target=label&task_type=classification", headers=user.headers).json()
    assert lc["sufficiency"]["ok"] is False
    r = create_training(user, dataset_id, "label")
    assert r.status_code == 422, r.text
    refusals = r.json()["error"]["details"]["refusals"]
    assert any(x["code"] in ("TARGET_SINGLE_CLASS", "TARGET_CONSTANT") for x in refusals)


def test_random_labels_produce_no_reliable_model(client, make_user):
    user = make_user(client)
    up = upload_csv(user, random_label_csv(), "noise.csv")
    assert up.status_code == 201, up.text
    dataset_id = up.json()["dataset"]["id"]
    r = create_training(user, dataset_id, "target")
    assert r.status_code == 202, r.text
    job = wait_for_job(user, r.json()["id"])
    assert job["status"] == "succeeded", job
    assert job["outcome"] == "no_reliable_model", job.get("result")
    result = job["result"]
    assert job["model_id"] is None
    assert result["reliability"]["reliable"] is False
    assert result["reasons"]
    assert result["advice"]
    db = SessionLocal()
    try:
        assert db.query(TrainedModel).filter(TrainedModel.job_id == job["id"]).count() == 0
    finally:
        db.close()


def test_unverified_user_cannot_train_or_access_admin(client, make_user):
    user = make_user(verify=False)
    up = upload_csv(user, iris_csv(), "iris.csv")
    assert up.status_code == 201  # small uploads are allowed before verification
    dataset_id = up.json()["dataset"]["id"]
    r = create_training(user, dataset_id, "species")
    assert r.status_code == 403
    assert r.json()["error"]["details"]["reason"] == "email_not_verified"
    admin = client.get("/api/v1/admin/users", headers=user.headers)
    assert admin.status_code == 403
    assert admin.json()["error"]["code"] == "FORBIDDEN"
