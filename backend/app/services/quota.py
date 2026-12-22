"""Per-user quotas and usage accounting (blueprint section 3.3)."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import func
from sqlalchemy.orm import Session

from ..config import get_settings
from ..core.errors import AppError
from ..database import utcnow
from ..models.orm import Dataset, DatasetVersion, PredictionBatch, Report, TrainedModel, TrainingJob, User
from .storage import LocalStorage, get_storage

ACTIVE_JOB_STATUSES = ("queued", "validating", "preprocessing", "training", "tuning", "evaluating", "finalizing")


def user_limits(user: User) -> dict[str, int]:
    settings = get_settings()
    limits = {
        "max_upload_mb": settings.max_upload_mb,
        "max_rows": settings.max_rows,
        "max_cols": settings.max_cols,
        "storage_bytes": settings.storage_per_user_bytes,
        "max_datasets": settings.max_datasets_per_user,
        "training_jobs_per_day": settings.training_jobs_per_day,
        "concurrent_jobs_per_user": settings.concurrent_jobs_per_user,
        "batch_max_rows": settings.batch_max_rows,
    }
    override = user.quota_override or {}
    for key in ("storage_bytes", "max_datasets", "training_jobs_per_day", "concurrent_jobs_per_user", "batch_max_rows", "max_upload_mb"):
        if key in override and override[key] is not None:
            try:
                limits[key] = int(override[key])
            except (TypeError, ValueError):
                pass
    return limits


def storage_used_bytes(db: Session, user_id: str, storage: LocalStorage | None = None) -> int:
    storage = storage or get_storage()
    total = 0
    # Include soft-deleted datasets whose files are kept for dependent models.
    dataset_ids = [row[0] for row in db.query(Dataset.id).filter(Dataset.user_id == user_id).all()]
    if dataset_ids:
        total += int(
            db.query(func.coalesce(func.sum(DatasetVersion.size_bytes), 0))
            .filter(DatasetVersion.dataset_id.in_(dataset_ids))
            .scalar()
            or 0
        )
    for (key,) in db.query(TrainedModel.artifact_storage_key).filter(TrainedModel.user_id == user_id).all():
        total += storage.size(key)
    for key, size in db.query(Report.storage_key, Report.size_bytes).filter(Report.user_id == user_id).all():
        total += int(size or 0) if size else storage.size(key or "")
    for (key,) in db.query(PredictionBatch.output_storage_key).filter(
        PredictionBatch.user_id == user_id, PredictionBatch.output_storage_key.isnot(None)
    ).all():
        total += storage.size(key)
    return total


def datasets_used(db: Session, user_id: str) -> int:
    return int(db.query(func.count(Dataset.id)).filter(Dataset.user_id == user_id, Dataset.deleted_at.is_(None)).scalar() or 0)


def jobs_today(db: Session, user_id: str) -> int:
    start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    _ = utcnow  # keep the clock helper imported for test monkeypatching
    return int(
        db.query(func.count(TrainingJob.id))
        .filter(TrainingJob.user_id == user_id, TrainingJob.queued_at >= start)
        .scalar()
        or 0
    )


def active_jobs_for_user(db: Session, user_id: str) -> int:
    return int(
        db.query(func.count(TrainingJob.id))
        .filter(TrainingJob.user_id == user_id, TrainingJob.status.in_(ACTIVE_JOB_STATUSES))
        .scalar()
        or 0
    )


def active_jobs_system(db: Session) -> int:
    return int(
        db.query(func.count(TrainingJob.id)).filter(TrainingJob.status.in_(ACTIVE_JOB_STATUSES)).scalar() or 0
    )


def quota_overview(db: Session, user: User, storage: LocalStorage | None = None) -> dict[str, Any]:
    limits = user_limits(user)
    used_storage = storage_used_bytes(db, user.id, storage)
    return {
        "usage": {
            "storage_bytes": used_storage,
            "datasets": datasets_used(db, user.id),
            "training_jobs_today": jobs_today(db, user.id),
            "active_training_jobs": active_jobs_for_user(db, user.id),
        },
        "limits": limits,
        "period": utcnow().strftime("%Y-%m-%d"),
    }


def check_storage_quota(db: Session, user: User, additional_bytes: int) -> None:
    limits = user_limits(user)
    used = storage_used_bytes(db, user.id)
    if used + additional_bytes > limits["storage_bytes"]:
        raise AppError(
            "QUOTA_EXCEEDED",
            "Storage quota exceeded. Delete unused datasets, models or reports to free space.",
            409,
            details={
                "quota": "storage_bytes",
                "limit": limits["storage_bytes"],
                "used": used,
                "requested": additional_bytes,
            },
        )


def check_dataset_count_quota(db: Session, user: User) -> None:
    limits = user_limits(user)
    used = datasets_used(db, user.id)
    if used >= limits["max_datasets"]:
        raise AppError(
            "QUOTA_EXCEEDED",
            f"Dataset limit reached ({limits['max_datasets']} datasets). Delete a dataset before uploading another.",
            409,
            details={"quota": "max_datasets", "limit": limits["max_datasets"], "used": used},
        )


def check_training_quota(db: Session, user: User) -> None:
    settings = get_settings()
    limits = user_limits(user)
    today = jobs_today(db, user.id)
    if today >= limits["training_jobs_per_day"]:
        raise AppError(
            "QUOTA_EXCEEDED",
            f"Daily training job limit reached ({limits['training_jobs_per_day']} per day).",
            409,
            details={"quota": "training_jobs_per_day", "limit": limits["training_jobs_per_day"], "used": today},
        )
    active_user = active_jobs_for_user(db, user.id)
    if active_user >= limits["concurrent_jobs_per_user"]:
        raise AppError(
            "QUOTA_EXCEEDED",
            "You already have a training job running. Wait for it to finish or cancel it.",
            409,
            details={"quota": "concurrent_jobs_per_user", "limit": limits["concurrent_jobs_per_user"], "used": active_user},
        )
    active_system = active_jobs_system(db)
    if active_system >= settings.concurrent_jobs_system:
        raise AppError(
            "QUOTA_EXCEEDED",
            "The training queue is full. Try again in a few minutes.",
            503,
            details={"quota": "concurrent_jobs_system", "limit": settings.concurrent_jobs_system, "used": active_system},
        )


def check_batch_rows(user: User, rows: int) -> None:
    limits = user_limits(user)
    if rows > limits["batch_max_rows"]:
        raise AppError(
            "VALIDATION_ERROR",
            f"Batch file has {rows:,} rows; the limit is {limits['batch_max_rows']:,} rows per request.",
            400,
            details={"rows": rows, "limit": limits["batch_max_rows"]},
        )
