"""Prediction engine: single and batch prediction with input validation,
out-of-distribution warnings, prediction intervals, drift summaries and
history persistence (blueprint sections 6.8, 11.5, 11.7, 11.8).
"""
from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from ..core.errors import AppError
from ..database import SessionLocal, utcnow
from ..models.orm import Prediction, PredictionBatch, TrainedModel, User, new_id
from .audit import audit
from .drift import compute_drift
from .ingestion import escape_spreadsheet_cell, parse_upload
from .quota import check_batch_rows
from .registry import load_model_bundle
from .storage import LocalStorage, get_storage

logger = logging.getLogger("predictiq.prediction")

BOOL_TOKENS = {"true": True, "yes": True, "1": True, "1.0": True, "false": False, "no": False, "0": False, "0.0": False}


def sanitize_filename(name: str | None, default: str) -> str:
    base = (name or "").replace("\\", "/").split("/")[-1].strip()
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)[:80]
    return base or default


def _value_to_str(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if f.is_integer():
            return str(int(f))
        return repr(f)
    return str(value)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        f = float(value)
        return None if (np.isnan(f) or np.isinf(f)) else f
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat(sep=" ")
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)


def _coerce_rows(rows: list[dict[str, Any]], input_schema: dict[str, Any]) -> tuple[pd.DataFrame, list[list[dict[str, Any]]], list[list[str]]]:
    """Validate and coerce input rows against the saved input schema.

    Returns a typed DataFrame, per-row warning lists and per-row error lists.
    """
    features: list[dict[str, Any]] = input_schema.get("features", [])
    columns: dict[str, list[Any]] = {f["name"]: [] for f in features}
    row_warnings: list[list[dict[str, Any]]] = []
    row_errors: list[list[str]] = []
    for row_idx, row in enumerate(rows):
        warnings: list[dict[str, Any]] = []
        errors: list[str] = []
        for f in features:
            name = f["name"]
            display = f.get("display_name", name)
            raw = row.get(name)
            if _is_missing(raw):
                if f.get("required"):
                    errors.append(f"Missing required value for '{display}'.")
                    columns[name].append(np.nan)
                else:
                    warnings.append(
                        {
                            "code": "imputed_missing",
                            "severity": "info",
                            "feature": name,
                            "message": f"Missing value for optional feature '{display}' was imputed by the fitted pipeline.",
                        }
                    )
                    columns[name].append(np.nan)
                continue
            itype = f.get("input_type", "category")
            if itype in ("integer", "number"):
                if isinstance(raw, bool):
                    errors.append(f"'{display}' must be a number.")
                    columns[name].append(np.nan)
                    continue
                try:
                    num = float(raw)
                except (TypeError, ValueError):
                    errors.append(f"'{display}' must be a number (got '{str(raw)[:40]}').")
                    columns[name].append(np.nan)
                    continue
                if not np.isfinite(num):
                    errors.append(f"'{display}' must be a finite number.")
                    columns[name].append(np.nan)
                    continue
                if itype == "integer" and not float(num).is_integer():
                    errors.append(f"'{display}' must be a whole number (got {num}).")
                    columns[name].append(np.nan)
                    continue
                columns[name].append(int(num) if itype == "integer" else num)
                lo, hi = f.get("min"), f.get("max")
                if lo is not None and hi is not None and (num < lo or num > hi):
                    warnings.append(
                        {
                            "code": "ood",
                            "severity": "ood",
                            "feature": name,
                            "message": f"'{display}' value {num:.6g} is outside the training range [{lo:.6g}, {hi:.6g}]. This prediction is an extrapolation.",
                        }
                    )
            elif itype == "boolean":
                token = _value_to_str(raw).strip().lower()
                if token not in BOOL_TOKENS:
                    errors.append(f"'{display}' must be true or false (got '{str(raw)[:40]}').")
                    columns[name].append(np.nan)
                    continue
                columns[name].append(BOOL_TOKENS[token])
                allowed = {str(c).lower() for c in (f.get("categories") or ["true", "false"])}
                if token not in allowed:
                    warnings.append(
                        {
                            "code": "unseen_category",
                            "severity": "ood",
                            "feature": name,
                            "message": f"'{display}' value '{token}' was not seen for this feature during training.",
                        }
                    )
            elif itype == "datetime":
                try:
                    ts = pd.to_datetime(raw, errors="coerce")
                except Exception:
                    ts = pd.NaT
                if pd.isna(ts):
                    errors.append(f"'{display}' must be a valid date/time (got '{str(raw)[:40]}').")
                    columns[name].append(np.nan)
                    continue
                columns[name].append(ts)
                lo, hi = f.get("min"), f.get("max")
                try:
                    if lo and hi and (ts < pd.Timestamp(lo) or ts > pd.Timestamp(hi)):
                        warnings.append(
                            {
                                "code": "ood",
                                "severity": "ood",
                                "feature": name,
                                "message": f"'{display}' value {ts.isoformat(sep=' ')} is outside the training range [{lo}, {hi}].",
                            }
                        )
                except Exception:
                    pass
            elif itype == "text":
                columns[name].append(str(raw))
            else:  # category
                value = _value_to_str(raw)
                columns[name].append(value)
                allowed = set(str(c) for c in (f.get("categories") or []))
                if allowed and value not in allowed:
                    warnings.append(
                        {
                            "code": "unseen_category",
                            "severity": "ood",
                            "feature": name,
                            "message": f"'{display}' value '{value[:60]}' was not seen during training and is ignored by the encoder.",
                        }
                    )
        row_warnings.append(warnings)
        row_errors.append(errors)
    df = pd.DataFrame(columns)
    return df, row_warnings, row_errors


def _predict_frame(bundle: dict[str, Any], X: pd.DataFrame, batch_size: int = 5000) -> dict[str, Any]:
    model = bundle["model"]
    task_type = bundle["task_type"]
    classes = bundle.get("classes") or []
    n = len(X)
    if task_type == "classification":
        predictions: list[Any] = []
        probabilities: list[float | None] = []
        all_probs: list[dict[str, float] | None] = []
        for start in range(0, n, batch_size):
            Xc = X.iloc[start : start + batch_size]
            proba = np.asarray(model.predict_proba(Xc), dtype=float)
            idx = proba.argmax(axis=1)
            for i in range(len(idx)):
                predictions.append(classes[int(idx[i])])
                probabilities.append(round(float(proba[i, idx[i]]), 6))
                all_probs.append({str(classes[c]): round(float(proba[i, c]), 6) for c in range(len(classes))})
        return {"predictions": predictions, "probabilities": probabilities, "all_probabilities": all_probs}
    preds: list[float] = []
    for start in range(0, n, batch_size):
        Xc = X.iloc[start : start + batch_size]
        preds.extend([round(float(p), 6) for p in np.asarray(model.predict(Xc), dtype=float)])
    interval = bundle.get("interval_method") or {}
    q = interval.get("q") if interval.get("method") == "split_conformal_absolute_residual" else None
    lows = [round(p - q, 6) for p in preds] if q is not None else [None] * len(preds)
    highs = [round(p + q, 6) for p in preds] if q is not None else [None] * len(preds)
    return {
        "predictions": preds,
        "interval_low": lows,
        "interval_high": highs,
        "nominal_coverage": interval.get("nominal_coverage") if q is not None else None,
    }


def _get_ood_policy(user: User) -> str:
    settings = user.settings_json or {}
    policy = str(settings.get("ood_policy", "warn"))
    return policy if policy in ("warn", "block") else "warn"


def predict_single(db: Session, user: User, model_row: TrainedModel, payload: dict[str, Any], storage: LocalStorage | None = None) -> dict[str, Any]:
    storage = storage or get_storage()
    bundle = load_model_bundle(model_row, storage)
    input_schema = bundle["input_schema"]
    feature_names = [f["name"] for f in input_schema.get("features", [])]
    if not isinstance(payload, dict):
        raise AppError("VALIDATION_ERROR", "Prediction input must be a JSON object of feature values.", 422)
    extra = [k for k in payload.keys() if k not in feature_names]
    X, row_warnings, row_errors = _coerce_rows([payload], input_schema)
    if row_errors and row_errors[0]:
        raise AppError("VALIDATION_ERROR", "Input validation failed.", 422, details={"errors": row_errors[0], "extra_columns": extra})
    warnings = list(row_warnings[0])
    if extra:
        warnings.append(
            {"code": "extra_columns_ignored", "severity": "info", "feature": None, "message": f"Extra fields were ignored: {', '.join(extra[:10])}."}
        )
    if _get_ood_policy(user) == "block" and any(w["severity"] == "ood" for w in warnings):
        raise AppError(
            "VALIDATION_ERROR",
            "Prediction blocked: one or more inputs are outside the training distribution (out-of-distribution policy is set to block).",
            422,
            details={"warnings": warnings, "policy": "block"},
        )
    result = _predict_frame(bundle, X)
    task_type = bundle["task_type"]
    if task_type == "classification":
        output: dict[str, Any] = {
            "type": "classification",
            "prediction": result["predictions"][0],
            "model_estimated_probability": result["probabilities"][0],
            "probabilities": result["all_probabilities"][0],
            "note": "Probabilities are model-estimated, not certainty. Explanations describe the model, not real-world causes.",
        }
    else:
        output = {
            "type": "regression",
            "prediction": result["predictions"][0],
            "prediction_interval": [result["interval_low"][0], result["interval_high"][0]] if result["interval_low"][0] is not None else None,
            "interval_nominal_coverage": result.get("nominal_coverage"),
            "note": "The prediction interval is a range for an individual value, not an accuracy or confidence score.",
        }
    output["warnings"] = warnings
    output["model_id"] = model_row.id
    output["model_version"] = model_row.version_no
    output["model_name"] = model_row.name
    output["target_column"] = model_row.target_column
    output["generated_at"] = utcnow().isoformat() + "Z"
    clean_input = {name: _json_safe(payload.get(name)) for name in feature_names if name in payload}
    prediction = Prediction(
        user_id=user.id,
        model_id=model_row.id,
        input_json=clean_input,
        output_json=_json_safe(output),
        warnings_json=[w["message"] for w in warnings],
    )
    db.add(prediction)
    db.flush()
    output["prediction_id"] = prediction.id
    prediction.output_json = _json_safe(output)
    audit(
        db,
        "prediction.created",
        actor_user_id=user.id,
        resource_type="prediction",
        resource_id=prediction.id,
        metadata={"model_id": model_row.id, "task_type": task_type, "warnings": len(warnings)},
    )
    db.commit()
    return {"prediction_id": prediction.id, "output": output}


def _batch_rows_and_columns(raw_df: pd.DataFrame) -> tuple[list[dict[str, Any]], list[str]]:
    columns = [str(c) for c in raw_df.columns]
    records: list[dict[str, Any]] = []
    for rec in raw_df.to_dict(orient="records"):
        records.append({str(k): (None if v == "" or (isinstance(v, float) and np.isnan(v)) else v) for k, v in rec.items()})
    return records, columns


def _process_batch(db: Session, batch: PredictionBatch, raw_df: pd.DataFrame, bundle: dict[str, Any], storage: LocalStorage) -> None:
    input_schema = bundle["input_schema"]
    features = input_schema.get("features", [])
    feature_names = [f["name"] for f in features]
    file_columns = [str(c) for c in raw_df.columns]
    missing_required = [f.get("display_name", f["name"]) for f in features if f.get("required") and f["name"] not in raw_df.columns]
    if missing_required:
        raise AppError("VALIDATION_ERROR", "Batch file is missing required columns: " + ", ".join(missing_required), 400, details={"missing_columns": missing_required})
    extra = [c for c in file_columns if c not in feature_names]
    records, columns = _batch_rows_and_columns(raw_df)
    X, row_warnings, row_errors = _coerce_rows(records, input_schema)
    X = X[feature_names]
    task_type = bundle["task_type"]
    result = _predict_frame(bundle, X) if len(X) else {
        "predictions": [],
        **({"probabilities": [], "all_probabilities": []} if task_type == "classification" else {"interval_low": [], "interval_high": [], "nominal_coverage": None}),
    }
    output_buffer = io.StringIO(newline="")
    writer = csv.writer(output_buffer, lineterminator="\n")
    header = list(columns)
    if task_type == "classification":
        header += ["prediction", "model_estimated_probability", "warnings"]
    else:
        header += ["prediction", "interval_low", "interval_high", "warnings"]
    writer.writerow(header)

    rows_errors = 0
    rows_warnings = 0
    valid_preds: list[Any] = []
    for i, rec in enumerate(records):
        warnings = list(row_warnings[i])
        errors = list(row_errors[i])
        messages = [w["message"] for w in warnings] + [f"ERROR: {e}" for e in errors]
        if errors:
            rows_errors += 1
        if warnings:
            rows_warnings += 1
        out_row: list[Any] = [rec.get(c) for c in columns]
        if task_type == "classification":
            if errors:
                out_row += [None, None, escape_spreadsheet_cell("; ".join(messages))]
            else:
                pred = result["predictions"][i]
                valid_preds.append(pred)
                out_row += [pred if not isinstance(pred, str) else escape_spreadsheet_cell(pred), result["probabilities"][i], escape_spreadsheet_cell("; ".join(messages))]
        else:
            if errors:
                out_row += [None, None, None, escape_spreadsheet_cell("; ".join(messages))]
            else:
                pred = result["predictions"][i]
                valid_preds.append(pred)
                out_row += [pred, result["interval_low"][i], result["interval_high"][i], escape_spreadsheet_cell("; ".join(messages))]
        # Escape user-supplied text cells that could be interpreted as formulas on export.
        escaped_row = [escape_spreadsheet_cell(v) if isinstance(v, str) else v for v in out_row]
        writer.writerow(escaped_row)

    csv_bytes = output_buffer.getvalue().encode("utf-8")
    output_key = storage.new_key(f"batches/{batch.user_id}", ".csv")
    storage.save_bytes(output_key, csv_bytes)

    summary: dict[str, Any] = {
        "rows": len(records),
        "rows_predicted": len(valid_preds),
        "rows_with_errors": rows_errors,
        "rows_with_warnings": rows_warnings,
        "task_type": task_type,
        "extra_columns_ignored": extra,
        "model_id": batch.model_id,
        "generated_at": utcnow().isoformat() + "Z",
    }
    if task_type == "classification" and valid_preds:
        counts: dict[str, int] = {}
        for p in valid_preds:
            counts[str(p)] = counts.get(str(p), 0) + 1
        summary["class_counts"] = counts
        probs = [result["probabilities"][i] for i in range(len(records)) if not row_errors[i]]
        if probs:
            summary["mean_probability"] = round(float(np.mean(probs)), 6)
    elif valid_preds:
        arr = np.asarray(valid_preds, dtype=float)
        summary["prediction_stats"] = {
            "mean": round(float(arr.mean()), 6),
            "min": round(float(arr.min()), 6),
            "max": round(float(arr.max()), 6),
        }
        if result.get("nominal_coverage") is not None:
            summary["interval_nominal_coverage"] = result["nominal_coverage"]

    drift_json: dict[str, Any] = {}
    try:
        if len(X) > 0:
            drift_json = compute_drift(bundle, X)
    except Exception as exc:  # pragma: no cover
        logger.warning("Drift computation failed: %s", exc)
        drift_json = {"error": str(exc)[:200], "features": [], "overall_flag": False}

    batch.status = "succeeded"
    batch.output_storage_key = output_key
    batch.processed_rows = len(records)
    batch.summary_json = summary
    batch.drift_json = drift_json
    batch.completed_at = utcnow()
    audit(
        db,
        "prediction.batch_completed",
        actor_user_id=batch.user_id,
        resource_type="prediction_batch",
        resource_id=batch.id,
        metadata={"rows": len(records), "errors": rows_errors, "drift_flag": drift_json.get("overall_flag", False)},
    )
    db.commit()


def run_batch_prediction(batch_id: str) -> None:
    """Worker entry point for queued batch predictions."""
    db = SessionLocal()
    storage = get_storage()
    batch = db.get(PredictionBatch, batch_id)
    if batch is None:
        db.close()
        return
    try:
        if batch.status in ("succeeded", "failed"):
            return
        batch.status = "running"
        db.commit()
        model_row = db.get(TrainedModel, batch.model_id)
        if model_row is None or model_row.deleted_at is not None:
            raise AppError("NOT_FOUND", "The model for this batch no longer exists.", 404)
        bundle = load_model_bundle(model_row, storage)
        raw_bytes = storage.read_bytes(batch.input_storage_key or "")
        raw_df = pd.read_csv(io.StringIO(raw_bytes.decode("utf-8")), dtype=str, keep_default_na=False, na_filter=False)
        raw_df = raw_df.astype(object)
        for col in raw_df.columns:
            raw_df[col] = raw_df[col].map(lambda v: np.nan if v == "" else v)
        _process_batch(db, batch, raw_df, bundle, storage)
    except AppError as exc:
        db.rollback()
        fresh = db.get(PredictionBatch, batch_id)
        if fresh is not None:
            fresh.status = "failed"
            fresh.error_message = exc.message
            fresh.completed_at = utcnow()
            db.commit()
    except Exception as exc:  # pragma: no cover
        logger.exception("Batch prediction %s failed", batch_id)
        db.rollback()
        fresh = db.get(PredictionBatch, batch_id)
        if fresh is not None:
            fresh.status = "failed"
            fresh.error_message = f"Batch prediction failed: {str(exc)[:300]}"
            fresh.completed_at = utcnow()
            db.commit()
    finally:
        db.close()


def create_batch_prediction(
    db: Session,
    user: User,
    model_row: TrainedModel,
    content: bytes,
    filename: str,
    *,
    idempotency_key: str | None = None,
    storage: LocalStorage | None = None,
) -> tuple[PredictionBatch, bool]:
    """Validate a batch file, create a batch record and run it.

    Returns (batch, queued). Small batches run synchronously; large batches
    are queued in the background and the API returns 202.
    """
    from ..workers.runner import submit_batch_prediction

    storage = storage or get_storage()
    if idempotency_key:
        existing = (
            db.query(PredictionBatch).filter(PredictionBatch.user_id == user.id, PredictionBatch.idempotency_key == idempotency_key).first()
        )
        if existing is not None:
            return existing, False
    parsed = parse_upload(content, filename)
    raw_df = parsed.df
    rows = len(raw_df)
    if rows == 0:
        raise AppError("PARSE_FAILED", "The batch file has no data rows.", 400)
    check_batch_rows(user, rows)
    bundle = load_model_bundle(model_row, storage)
    features = bundle["input_schema"].get("features", [])
    missing_required = [f.get("display_name", f["name"]) for f in features if f.get("required") and f["name"] not in raw_df.columns]
    if missing_required:
        raise AppError(
            "VALIDATION_ERROR",
            "Batch file is missing required columns: " + ", ".join(missing_required),
            400,
            details={"missing_columns": missing_required, "required_columns": [f.get("display_name", f["name"]) for f in features if f.get("required")]},
        )
    batch = PredictionBatch(
        user_id=user.id,
        model_id=model_row.id,
        status="queued",
        original_filename=sanitize_filename(filename, "batch.csv"),
        row_count=rows,
        idempotency_key=idempotency_key,
        summary_json={"file_parse_warnings": parsed.warnings},
    )
    db.add(batch)
    db.flush()
    input_key = storage.new_key(f"batches/{user.id}", ".csv")
    storage.save_bytes(input_key, raw_df.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    batch.input_storage_key = input_key
    audit(
        db,
        "prediction.batch_created",
        actor_user_id=user.id,
        resource_type="prediction_batch",
        resource_id=batch.id,
        metadata={"model_id": model_row.id, "rows": rows},
    )
    db.commit()

    from ..config import get_settings

    settings = get_settings()
    if rows <= settings.batch_async_threshold:
        try:
            batch.status = "running"
            db.commit()
            _process_batch(db, batch, raw_df, bundle, storage)
        except AppError as exc:
            db.rollback()
            fresh = db.get(PredictionBatch, batch.id)
            if fresh is not None:
                fresh.status = "failed"
                fresh.error_message = exc.message
                fresh.completed_at = utcnow()
                db.commit()
                batch = fresh
        except Exception as exc:  # pragma: no cover
            logger.exception("Synchronous batch failed for %s", batch.id)
            db.rollback()
            fresh = db.get(PredictionBatch, batch.id)
            if fresh is not None:
                fresh.status = "failed"
                fresh.error_message = f"Batch prediction failed: {str(exc)[:300]}"
                fresh.completed_at = utcnow()
                db.commit()
                batch = fresh
        db.refresh(batch)
        return batch, False
    submit_batch_prediction(batch.id)
    return batch, True


def batch_to_dict(batch: PredictionBatch) -> dict[str, Any]:
    return {
        "id": batch.id,
        "model_id": batch.model_id,
        "status": batch.status,
        "original_filename": batch.original_filename,
        "row_count": batch.row_count,
        "processed_rows": batch.processed_rows,
        "error_message": batch.error_message,
        "summary": batch.summary_json or {},
        "drift": batch.drift_json or {},
        "created_at": batch.created_at.isoformat() + "Z" if batch.created_at else None,
        "completed_at": batch.completed_at.isoformat() + "Z" if batch.completed_at else None,
        "download_available": bool(batch.output_storage_key),
    }


def prediction_to_dict(pred: Prediction, model_name: str | None = None) -> dict[str, Any]:
    return {
        "id": pred.id,
        "model_id": pred.model_id,
        "model_name": model_name,
        "input": pred.input_json or {},
        "output": pred.output_json or {},
        "warnings": pred.warnings_json or [],
        "created_at": pred.created_at.isoformat() + "Z" if pred.created_at else None,
    }
