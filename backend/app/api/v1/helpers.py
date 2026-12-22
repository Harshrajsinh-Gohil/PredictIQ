"""Shared serializers, pagination and ownership helpers for API routes."""
from __future__ import annotations

import base64
import binascii
import json
from datetime import datetime
from typing import Any

from fastapi import Request
from sqlalchemy.orm import Session

from ...config import get_settings, TERMS_VERSION, PRIVACY_VERSION, APP_VERSION
from ...core.errors import AppError
from ...models.orm import Dataset, DatasetVersion, ModelCandidate, ModelEvaluation, PredictionBatch, Report, TrainedModel, TrainingJob, User


def iso(value: datetime | None) -> str | None:
    return value.isoformat() + "Z" if value else None


def user_to_dict(user: User) -> dict[str, Any]:
    settings = user.settings_json or {}
    return {
        "id": user.id,
        "name": user.name,
        "email": user.email,
        "role": user.role,
        "status": user.status,
        "email_verified": user.email_verified_at is not None,
        "email_verified_at": iso(user.email_verified_at),
        "settings": {
            "theme": settings.get("theme", "light"),
            "llm_assisted": bool(settings.get("llm_assisted", False)),
            "disable_ai_summaries": bool(settings.get("disable_ai_summaries", False)),
            "ood_policy": settings.get("ood_policy", "warn"),
            "default_preset": settings.get("default_preset", "balanced"),
        },
        "terms_version_accepted": user.terms_version_accepted,
        "privacy_version_accepted": user.privacy_version_accepted,
        "quota_override": user.quota_override or {},
        "created_at": iso(user.created_at),
        "last_login_at": iso(user.last_login_at),
    }


def version_to_dict(version: DatasetVersion, *, include_transform_log: bool = True) -> dict[str, Any]:
    return {
        "id": version.id,
        "dataset_id": version.dataset_id,
        "version_no": version.version_no,
        "rows": version.rows,
        "columns": version.columns,
        "encoding": version.encoding,
        "delimiter": version.delimiter,
        "sheet_name": version.sheet_name,
        "content_sha256": version.content_sha256,
        "size_bytes": version.size_bytes,
        "parent_version_id": version.parent_version_id,
        "transform_log": (version.transform_log_json or []) if include_transform_log else [],
        "created_at": iso(version.created_at),
    }


def dataset_to_dict(dataset: Dataset, current: DatasetVersion | None, *, quality_score: float | None = None, quality_grade: str | None = None, version_count: int | None = None) -> dict[str, Any]:
    return {
        "id": dataset.id,
        "name": dataset.name,
        "original_filename": dataset.original_filename,
        "status": dataset.status,
        "source_type": dataset.source_type,
        "license_note": dataset.license_note,
        "current_version_id": dataset.current_version_id,
        "current_version": version_to_dict(current) if current else None,
        "quality_score": quality_score,
        "quality_grade": quality_grade,
        "version_count": version_count,
        "created_at": iso(dataset.created_at),
        "updated_at": iso(dataset.updated_at),
    }


def job_to_dict(job: TrainingJob, *, dataset_name: str | None = None, include_result: bool = False, candidates: list[tuple[ModelCandidate, dict[str, dict[str, Any]]]] | None = None, model_id: str | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": job.id,
        "dataset_version_id": job.dataset_version_id,
        "dataset_name": dataset_name,
        "task_type": job.task_type,
        "target_column": job.target_column,
        "preset": job.preset,
        "seed": job.seed,
        "status": job.status,
        "progress": job.progress,
        "stage": job.stage,
        "outcome": job.outcome,
        "primary_metric": job.principal_metric,
        "error_code": job.error_code,
        "error_message": job.error_message,
        "warnings": job.warnings_json or [],
        "split": job.split_spec_json or {},
        "queued_at": iso(job.queued_at),
        "started_at": iso(job.started_at),
        "completed_at": iso(job.completed_at),
        "cancelled_at": iso(job.cancelled_at),
        "cancel_requested": bool(job.cancel_requested),
        "model_id": model_id,
        "config": job.config_json or {},
    }
    if candidates is not None:
        data["candidates"] = [
            {
                "id": c.id,
                "algorithm": c.algorithm,
                "display_name": c.display_name,
                "status": c.status,
                "is_baseline": bool(c.is_baseline),
                "is_selected": bool((job.result_json or {}).get("selected_candidate_id") == c.id),
                "is_best_baseline": bool(((job.result_json or {}).get("baseline_comparison") or {}).get("baseline_candidate_id") == c.id),
                "simplicity_rank": c.simplicity_rank,
                "failure_reason": c.failure_reason,
                "params": c.params_json or {},
                "train_seconds": c.train_seconds,
                "tuning_trials": c.tuning_trials,
                "cv_primary_mean": c.cv_primary_mean,
                "cv_primary_std": c.cv_primary_std,
                "validation_primary": c.validation_primary,
                "delta_vs_baseline": c.delta_vs_baseline,
                "train_primary": ((c.details_json or {}).get("train_primary")),
                "validation_metrics": ((c.details_json or {}).get("validation") or {}).get("metrics", {}),
                "evaluations": [
                    {
                        "split": ev.split_name,
                        "metric": ev.metric_name,
                        "value": ev.metric_value,
                        "ci_low": ev.metric_ci_low,
                        "ci_high": ev.metric_ci_high,
                    }
                    for ev in evaluations_by_split.get(c.id, [])
                ],
            }
            for c, evaluations_by_split in candidates
        ]
    if include_result:
        data["result"] = job.result_json or {}
    return data


def load_job_candidates(db: Session, job: TrainingJob) -> list[tuple[ModelCandidate, dict[str, dict[str, Any]]]]:
    cands = list(job.candidates)
    evals = db.query(ModelEvaluation).filter(ModelEvaluation.candidate_id.in_([c.id for c in cands] or ["-"])).all() if cands else []
    by_candidate: dict[str, list[ModelEvaluation]] = {}
    for ev in evals:
        by_candidate.setdefault(ev.candidate_id, []).append(ev)
    return [(c, by_candidate) for c in cands]


def model_to_dict(model: TrainedModel, *, job: TrainingJob | None = None, dataset_name: str | None = None) -> dict[str, Any]:
    result = (job.result_json if job else None) or {}
    test = result.get("test") or {}
    baseline = model.baseline_comparison_json or {}
    return {
        "id": model.id,
        "job_id": model.job_id,
        "name": model.name,
        "version_no": model.version_no,
        "is_active": bool(model.is_active),
        "recommended": bool(model.recommended),
        "task_type": model.task_type,
        "target_column": model.target_column,
        "algorithm": model.algorithm,
        "display_algorithm": result.get("selected_display_name") or model.algorithm,
        "dataset_name": dataset_name,
        "primary_metric": result.get("primary_metric") or (job.principal_metric if job else None),
        "primary_reason": result.get("primary_reason"),
        "test_primary_value": test.get("primary_value"),
        "test_primary_ci": test.get("primary_ci"),
        "test_metrics": test.get("metrics") or {},
        "validation_metrics": (result.get("validation") or {}).get("metrics") or {},
        "baseline_comparison": baseline,
        "calibration": model.calibration_json or {},
        "interval_method": model.interval_method_json or {},
        "notes": model.notes,
        "library_versions": model.library_versions_json or {},
        "python_version": model.python_version,
        "artifact_sha256": model.artifact_sha256,
        "created_at": iso(model.created_at),
        "updated_at": iso(model.updated_at),
    }


def report_to_dict(report: Report) -> dict[str, Any]:
    return {
        "id": report.id,
        "model_id": report.model_id,
        "job_id": report.job_id,
        "format": report.format,
        "template_version": report.template_version,
        "status": report.status,
        "filename": report.filename,
        "sha256": report.sha256,
        "size_bytes": report.size_bytes,
        "error_message": report.error_message,
        "narrative_mode": report.narrative_mode,
        "include_predictions": report.include_predictions,
        "created_at": iso(report.created_at),
        "completed_at": iso(report.completed_at),
        "download_available": bool(report.storage_key and report.status == "succeeded"),
    }


def encode_cursor(created_at: datetime, row_id: str) -> str:
    raw = json.dumps([created_at.isoformat(), row_id]).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_cursor(cursor: str | None) -> tuple[datetime, str] | None:
    if not cursor:
        return None
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
        created, row_id = json.loads(raw.decode("utf-8"))
        return datetime.fromisoformat(created), str(row_id)
    except (binascii.Error, ValueError, TypeError, json.JSONDecodeError):
        raise AppError("VALIDATION_ERROR", "Invalid pagination cursor.", 422)


def paginate(query, model_cls, cursor: str | None, limit: int):
    from sqlalchemy import or_

    limit = max(1, min(int(limit or 20), 100))
    decoded = decode_cursor(cursor)
    query = query.order_by(model_cls.created_at.desc(), model_cls.id.desc())
    if decoded is not None:
        created, row_id = decoded
        query = query.filter(or_(model_cls.created_at < created, (model_cls.created_at == created) & (model_cls.id < row_id)))
    rows = query.limit(limit + 1).all()
    next_cursor = None
    if len(rows) > limit:
        rows = rows[:limit]
        last = rows[-1]
        next_cursor = encode_cursor(last.created_at, last.id)
    return rows, next_cursor


def require_verified_for_upload(user: User, size_bytes: int) -> None:
    settings = get_settings()
    threshold = settings.email_verified_upload_mb_threshold * 1024 * 1024
    if user.email_verified_at is None and size_bytes > threshold:
        raise AppError(
            "FORBIDDEN",
            f"Verify your email address before uploading files larger than {settings.email_verified_upload_mb_threshold} MB.",
            403,
            details={"reason": "email_not_verified"},
        )


def legal_meta() -> dict[str, str]:
    return {"terms": TERMS_VERSION, "privacy": PRIVACY_VERSION, "app_version": APP_VERSION}
