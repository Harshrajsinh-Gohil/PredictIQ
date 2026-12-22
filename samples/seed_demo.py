"""Seed a demo account with real results through the public API.

Uploads the two synthetic sample datasets, trains a quick model for each, then
creates predictions, explanations, reports and assistant answers whatever the
training outcome is (a "no_reliable_model" outcome is also a valid result).

Usage:
    python samples/seed_demo.py --email you@example.com --password 'Your-Passphrase-2026!'
    python samples/seed_demo.py --base-url http://127.0.0.1:8000 --email ... --password ...
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent


def wait_job(client: httpx.Client, headers: dict, job_id: str, timeout: float = 420.0) -> dict:
    start = time.time()
    last: dict = {}
    while time.time() - start < timeout:
        r = client.get(f"/api/v1/training/jobs/{job_id}", headers=headers)
        r.raise_for_status()
        last = r.json()["job"]
        if last["status"] in ("succeeded", "failed", "cancelled"):
            return last
        time.sleep(1.5)
    raise TimeoutError(f"Training job {job_id} did not finish in {timeout}s. Last status: {last.get('status')}")


def wait_report(client: httpx.Client, headers: dict, report_id: str, timeout: float = 180.0) -> dict:
    start = time.time()
    last: dict = {}
    while time.time() - start < timeout:
        r = client.get(f"/api/v1/reports/{report_id}", headers=headers)
        r.raise_for_status()
        last = r.json()["report"]
        if last["status"] in ("succeeded", "failed"):
            return last
        time.sleep(1.0)
    raise TimeoutError(f"Report {report_id} did not finish in {timeout}s.")


def upload(client: httpx.Client, headers: dict, csv_path: Path, name: str, note: str) -> str:
    with csv_path.open("rb") as fh:
        r = client.post(
            "/api/v1/datasets/upload",
            files={"file": (csv_path.name, fh, "text/csv")},
            data={"name": name, "license_note": note},
            headers=headers,
        )
    if r.status_code >= 400:
        raise RuntimeError(f"Upload failed ({r.status_code}): {r.text[:400]}")
    body = r.json()
    ds = body["dataset"]
    print(f"  uploaded {csv_path.name}: dataset {ds['id']} — {ds['current_version']['rows']} rows x {ds['current_version']['columns']} cols, quality {body['analysis']['quality']['score']} ({body['analysis']['quality']['grade']})")
    return ds["id"]


def train(client: httpx.Client, headers: dict, dataset_id: str, target: str, task: str, sensitive: list[str], extra: dict | None = None) -> dict:
    payload = {
        "dataset_id": dataset_id,
        "task_type": task,
        "target_column": target,
        "preset": "quick",
        "seed": 42,
        "acknowledge_warnings": True,
        "acknowledge_imbalance": True,
        "sensitive_columns": sensitive,
    }
    if extra:
        payload.update(extra)
    r = client.post("/api/v1/training/jobs", json=payload, headers=headers)
    if r.status_code >= 400:
        raise RuntimeError(f"Training request failed ({r.status_code}): {r.text[:500]}")
    job_id = r.json()["id"]
    print(f"  training job {job_id} queued (target {target}, {task})…")
    job = wait_job(client, headers, job_id)
    print(f"  job {job['status']} outcome={job.get('outcome')}")
    res = job.get("result") or {}
    if job.get("outcome") == "model_created":
        print(f"    selected {res.get('selected_display_name')} ({res.get('selected_algorithm')}); validation delta {res.get('baseline_comparison', {}).get('delta')}; test {res.get('primary_metric')} = {res.get('test', {}).get('primary_value')}")
    else:
        print(f"    reasons: {res.get('reasons')}")
    return job


def demo_model(client: httpx.Client, headers: dict, model_id: str, batch_rows: list[dict], question: str) -> None:
    schema = client.get(f"/api/v1/models/{model_id}/schema", headers=headers).json()["input_schema"]
    payload = {}
    for f in schema["features"]:
        if f["input_type"] in ("number", "integer"):
            v = f.get("mean") or ((f.get("min", 0) + f.get("max", 1)) / 2)
            payload[f["name"]] = round(v, 4) if f["input_type"] == "number" else int(round(v))
        elif f["input_type"] == "boolean":
            payload[f["name"]] = True
        elif f["input_type"] == "category":
            payload[f["name"]] = (f.get("categories") or ["missing"])[0]
        elif f["input_type"] == "datetime":
            payload[f["name"]] = f.get("min") or "2024-01-01"
        else:
            payload[f["name"]] = "sample"
    pred = client.post("/api/v1/predictions/single", json={"model_id": model_id, "input": payload}, headers=headers)
    pred.raise_for_status()
    out = pred.json()["output"]
    print(f"    single prediction: {out.get('prediction')}" + (f" (model-estimated probability {out.get('model_estimated_probability')})" if out.get("type") == "classification" else f" (interval {out.get('prediction_interval')})"))
    loc = client.post(f"/api/v1/models/{model_id}/explain/local", json={"input": payload}, headers=headers)
    loc.raise_for_status()
    print(f"    local explanation method: {loc.json()['local_explanation'].get('method')}")

    # Batch file using canonical feature names, with one out-of-range row.
    feature_names = [f["name"] for f in schema["features"]]
    lines = [",".join(feature_names)]
    for i, row in enumerate(batch_rows[:8]):
        values = []
        for name in feature_names:
            f = next(x for x in schema["features"] if x["name"] == name)
            if i == 0 and f["input_type"] in ("number", "integer"):
                values.append(str((f.get("max") or 10) * 100))  # deliberately out of range
            elif f["input_type"] in ("number", "integer"):
                values.append(str(row[name]))
            else:
                values.append(str(row[name]))
        lines.append(",".join(values))
    csv_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    br = client.post(
        "/api/v1/predictions/batch",
        data={"model_id": model_id},
        files={"file": ("demo_batch.csv", csv_bytes, "text/csv")},
        headers=headers,
    )
    br.raise_for_status()
    batch = br.json()["batch"]
    bid = batch["id"]
    deadline = time.time() + 120
    while batch["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(1.0)
        batch = client.get(f"/api/v1/predictions/batch/{bid}", headers=headers).json()["batch"]
    print(f"    batch {bid}: {batch['status']}, rows={batch.get('summary', {}).get('rows')}, warnings={batch.get('summary', {}).get('rows_with_warnings')}, drift flag={batch.get('drift', {}).get('overall_flag')}")

    for fmt in ("pdf", "xlsx", "csv"):
        rep = client.post("/api/v1/reports", json={"model_id": model_id, "format": fmt, "narrative_mode": "template", "include_predictions": True}, headers=headers)
        rep.raise_for_status()
        meta = wait_report(client, headers, rep.json()["report"]["id"])
        print(f"    report {fmt}: {meta['status']} ({meta.get('size_bytes')} bytes)")

    chat = client.post("/api/v1/assistant/chat", json={"message": question, "model_id": model_id}, headers=headers)
    chat.raise_for_status()
    ans = chat.json()
    print(f"    assistant ({ans.get('method')}): {ans.get('answer', '')[:140].replace(chr(10), ' ')}…")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--email", required=True)
    parser.add_argument("--password", required=True)
    parser.add_argument("--skip-prices", action="store_true")
    args = parser.parse_args()

    client = httpx.Client(base_url=args.base_url.rstrip("/"), timeout=120.0)
    login = client.post("/api/v1/auth/login", json={"email": args.email, "password": args.password})
    if login.status_code != 200:
        print(f"Login failed ({login.status_code}): {login.text[:300]}")
        return 1
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    print(f"Signed in as {login.json()['user']['email']}")

    # 1. Classification: customer churn
    print("Churn dataset (classification)")
    churn_path = HERE / "customer_churn_synthetic.csv"
    ds1 = upload(client, headers, churn_path, "Customer churn (synthetic)", "Synthetic data generated by samples/generate_samples.py, CC0-1.0")
    job1 = train(client, headers, ds1, "churned", "classification", [])
    if job1.get("outcome") == "model_created" and job1.get("model_id"):
        import csv

        rows = list(csv.DictReader(io.StringIO(churn_path.read_text(encoding="utf-8"))))
        demo_model(client, headers, job1["model_id"], rows, "Summarize my model for a non-technical manager")
        print(f"  model page: /models/{job1['model_id']}  · comparison: /training/{job1['id']}/compare")

    # 2. Regression: house prices
    if not args.skip_prices:
        print("House prices dataset (regression)")
        prices_path = HERE / "house_prices_synthetic.csv"
        ds2 = upload(client, headers, prices_path, "House prices (synthetic)", "Synthetic data generated by samples/generate_samples.py, CC0-1.0")
        job2 = train(client, headers, ds2, "price_thousand", "regression", ["city"])
        if job2.get("outcome") == "model_created" and job2.get("model_id"):
            import csv

            rows = list(csv.DictReader(io.StringIO(prices_path.read_text(encoding="utf-8"))))
            demo_model(client, headers, job2["model_id"], rows, "Explain the prediction interval and uncertainty")
            print(f"  model page: /models/{job2['model_id']} · comparison: /training/{job2['id']}/compare")
    print(json.dumps({"ok": True}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
