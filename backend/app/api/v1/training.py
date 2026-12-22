"""Training job routes: create (with leakage/ack/quota checks), list, status,
cancel, retry and delete (blueprint section 8.2)."""
from __future__ import annotations

from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, Header, Query, Response
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ...core.deps import get_current_user, require_verified_email
from ...core.errors import AppError
from ...database import get_db, utcnow
from ...models.orm import (
    Dataset,
    DatasetProfile,
    DatasetVersion,
    ModelCandidate,
    TrainedModel,
    TrainingJob,
    User,
)
from ...schemas.schemas import TrainingJobRequest
from ...services.audit import audit
from ...services.ingestion import read_csv_strings, typed_dataframe
from ...services.leakage import run_leakage_check
from ...services.quota import check_training_quota
from ...services.storage import get_storage
from ...services.sufficiency import check_sufficiency
from ...services.task_detection import feature_selection
from ...workers.runner import submit_training_job
from .helpers import iso, job_to_dict, load_job_candidates, paginate

router = APIRouter(prefix="/training", tags=["training"])

ACTIVE_STATUSES = ("queued", "validating", "preprocessing", "training", "tuning", "evaluating", "finalizing")


def _owned_job(db: Session, user: User, job_id: str) -> TrainingJob:
    job = db.get(TrainingJob, job_id)
    if job is None or job.user_id != user.id:
        raise AppError("NOT_FOUND", "Training job not found.", 404)
    return job


def _dataset_name_for_job(db: Session, job: TrainingJob) -> str | None:
    version = db.get(DatasetVersion, job.dataset_version_id)
    if version is None:
        return None
    dataset = db.get(Dataset, version.dataset_id)
    return dataset.name if dataset else None


def _model_id_for_job(db: Session, job_id: str) -> str | None:
    row = db.query(TrainedModel).filter(TrainedModel.job_id == job_id, TrainedModel.deleted_at.is_(None)).first()
    return row.id if row else None


@router.post("/jobs", status_code=202)
def create_training_job(
    payload: TrainingJobRequest,
    response: Response,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    user: User = Depends(require_verified_email),
    db: Session = Depends(get_db),
):
    key = (idempotency_key or "").strip()[:100] or None
    if key:
        existing = db.query(TrainingJob).filter(TrainingJob.user_id == user.id, TrainingJob.idempotency_key == key).first()
        if existing is not None:
            response.status_code = 200
            return job_to_dict(existing, dataset_name=_dataset_name_for_job(db, existing), candidates=[], model_id=_model_id_for_job(db, existing.id))

    if payload.dataset_version_id:
        version = db.get(DatasetVersion, payload.dataset_version_id)
        dataset = db.get(Dataset, version.dataset_id) if version else None
    elif payload.dataset_id:
        dataset = db.get(Dataset, payload.dataset_id)
        version = db.get(DatasetVersion, dataset.current_version_id) if dataset and dataset.current_version_id else None
    else:
        raise AppError("VALIDATION_ERROR", "Provide dataset_id or dataset_version_id.", 422)
    if version is None or dataset is None or dataset.user_id != user.id or dataset.deleted_at is not None:
        raise AppError("NOT_FOUND", "Dataset or dataset version not found.", 404)

    schema = version.schema_json
    columns = schema.get("columns", [])
    column_map = {c["name"]: c for c in columns}
    target = payload.target_column
    if target not in column_map:
        raise AppError("NOT_FOUND", f"Target column '{target}' was not found in the dataset.", 404)
    if target in payload.exclude_columns:
        raise AppError("VALIDATION_ERROR", "The target column cannot be excluded from features.", 422)
    unknown_excluded = [c for c in payload.exclude_columns if c not in column_map]
    if unknown_excluded:
        raise AppError("VALIDATION_ERROR", f"Unknown columns in exclude_columns: {', '.join(unknown_excluded[:5])}.", 422)
    if payload.group_column:
        if payload.group_column not in column_map or payload.group_column == target:
            raise AppError("VALIDATION_ERROR", "group_column must be a valid non-target column.", 422)
    sensitive_cols = list(dict.fromkeys(payload.sensitive_columns))
    for col in sensitive_cols:
        if col not in column_map or col == target:
            raise AppError("VALIDATION_ERROR", f"Invalid sensitive column '{col}'.", 422)

    fsel = feature_selection(
        schema,
        target,
        exclude_columns=payload.exclude_columns,
        include_sensitive=payload.include_sensitive,
        include_high_cardinality=payload.include_high_cardinality,
        include_identifiers=False,
    )
    allowed_features = [f["name"] for f in fsel["features"]]
    if payload.features is not None:
        unknown = [f for f in payload.features if f not in allowed_features]
        if unknown:
            raise AppError("VALIDATION_ERROR", f"Requested features are not available: {', '.join(unknown[:5])}.", 422)
        requested = set(payload.features)
        feature_cols = [f for f in allowed_features if f in requested]
    else:
        feature_cols = allowed_features
    for list_name, values in (
        ("ordinal_columns", payload.ordinal_columns),
        ("frequency_encoding_columns", payload.frequency_encoding_columns),
        ("target_encoding_columns", payload.target_encoding_columns),
    ):
        for col in values:
            if col not in feature_cols:
                raise AppError("VALIDATION_ERROR", f"'{col}' in {list_name} is not an active feature column.", 422)
            if column_map[col]["dtype"] not in ("categorical", "boolean", "mixed"):
                raise AppError("VALIDATION_ERROR", f"'{col}' in {list_name} must be a categorical feature.", 422)

    storage = get_storage()
    raw = read_csv_strings(storage.read_bytes(version.storage_key))
    typed = typed_dataframe(raw, schema)

    profile_row = db.query(DatasetProfile).filter(DatasetProfile.dataset_version_id == version.id).first()
    profile_json = profile_row.profile_json if profile_row else {}
    group_ok = payload.group_column if payload.group_column else None
    leak = run_leakage_check(typed, schema, profile_json, target, payload.task_type, feature_cols, group_column=group_ok)
    # Hard refusals (single class, too few rows, too many classes) come before
    # warnings that only need an acknowledgement.
    suff = check_sufficiency(
        typed, schema, target, payload.task_type, feature_cols, acknowledge_imbalance=payload.acknowledge_imbalance
    )
    if not suff["ok"]:
        raise AppError(
            "VALIDATION_ERROR",
            "Training cannot start: " + " ".join(r["message"] for r in suff["refusals"][:2]),
            422,
            details={"refusals": suff["refusals"], "warnings": suff["warnings"], "sufficiency": suff["summary"]},
        )
    needs_ack = [w for w in leak["warnings"] if w.get("requires_acknowledgement")]
    if needs_ack and not payload.acknowledge_warnings:
        raise AppError(
            "ACKNOWLEDGEMENT_REQUIRED",
            "Review and acknowledge the leakage and data-sanity warnings before training.",
            409,
            details={"leakage_warnings": leak["warnings"], "target_warnings": []},
        )
    check_training_quota(db, user)

    config: dict = {
        "exclude_columns": list(dict.fromkeys(payload.exclude_columns)),
        "feature_columns": feature_cols,
        "include_sensitive": payload.include_sensitive,
        "include_high_cardinality": payload.include_high_cardinality,
        "acknowledge_imbalance": payload.acknowledge_imbalance,
        "acknowledge_warnings": payload.acknowledge_warnings,
        "group_column": group_ok,
        "sensitive_columns": sensitive_cols,
        "ordinal_columns": list(payload.ordinal_columns),
        "frequency_encoding_columns": list(payload.frequency_encoding_columns),
        "target_encoding_columns": list(payload.target_encoding_columns),
    }
    for field in ("numeric_imputer", "categorical_imputer", "scaling", "winsorize_outliers", "datetime_features", "rare_category_min_frequency"):
        value = getattr(payload, field)
        if value is not None:
            config[field] = value

    job = TrainingJob(
        user_id=user.id,
        dataset_version_id=version.id,
        task_type=payload.task_type,
        target_column=target,
        preset=payload.preset,
        config_json=config,
        seed=payload.seed,
        status="queued",
        progress=0,
        stage="queued",
        idempotency_key=key,
    )
    db.add(job)
    try:
        db.flush()
        audit(
            db,
            "training.job_created",
            actor_user_id=user.id,
            resource_type="training_job",
            resource_id=job.id,
            metadata={"task_type": payload.task_type, "target": target, "preset": payload.preset},
        )
        db.commit()
    except IntegrityError:
        db.rollback()
        existing = db.query(TrainingJob).filter(TrainingJob.user_id == user.id, TrainingJob.idempotency_key == key).first()
        if existing is not None:
            response.status_code = 200
            return job_to_dict(existing, dataset_name=_dataset_name_for_job(db, existing), candidates=[], model_id=_model_id_for_job(db, existing.id))
        raise
    submit_training_job(job.id)
    response.headers["Location"] = f"/api/v1/training/jobs/{job.id}"
    return job_to_dict(job, dataset_name=dataset.name, candidates=[], model_id=None)


@router.get("/jobs")
def list_training_jobs(
    limit: int = Query(20, ge=1, le=100),
    cursor: Optional[str] = None,
    status: Optional[str] = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(TrainingJob).filter(TrainingJob.user_id == user.id)
    if status:
        query = query.filter(TrainingJob.status == status)
    rows, next_cursor = paginate(query, TrainingJob, cursor, limit)
    return {
        "items": [job_to_dict(job, dataset_name=_dataset_name_for_job(db, job), candidates=[], model_id=_model_id_for_job(db, job.id)) for job in rows],
        "next_cursor": next_cursor,
    }


@router.get("/jobs/{job_id}")
def get_training_job(job_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    job = _owned_job(db, user, job_id)
    return {
        "job": job_to_dict(
            job,
            dataset_name=_dataset_name_for_job(db, job),
            include_result=True,
            candidates=load_job_candidates(db, job),
            model_id=_model_id_for_job(db, job.id),
        )
    }


@router.post("/jobs/{job_id}/cancel")
def cancel_training_job(job_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    job = _owned_job(db, user, job_id)
    if job.status not in ACTIVE_STATUSES:
        raise AppError("CONFLICT", "This job has already finished and cannot be cancelled.", 409)
    job.cancel_requested = True
    if job.status == "queued":
        job.status = "cancelled"
        job.outcome = "cancelled"
        job.stage = "cancelled"
        job.error_code = "CANCELLED"
        job.error_message = "The job was cancelled by the user."
        job.cancelled_at = utcnow()
        job.completed_at = utcnow()
    db.commit()
    audit(db, "training.job_cancel_requested", actor_user_id=user.id, resource_type="training_job", resource_id=job.id, commit=True)
    return {"job": job_to_dict(job, dataset_name=_dataset_name_for_job(db, job), candidates=[], model_id=_model_id_for_job(db, job.id))}


@router.post("/jobs/{job_id}/retry", status_code=202)
def retry_training_job(job_id: str, response: Response, user: User = Depends(require_verified_email), db: Session = Depends(get_db)):
    job = _owned_job(db, user, job_id)
    if job.status not in ("failed", "cancelled"):
        raise AppError("CONFLICT", "Only failed or cancelled jobs can be retried.", 409)
    check_training_quota(db, user)
    db.query(ModelCandidate).filter(ModelCandidate.job_id == job.id).delete(synchronize_session=False)
    job.status = "queued"
    job.progress = 0
    job.stage = "queued"
    job.outcome = None
    job.error_code = None
    job.error_message = None
    job.result_json = None
    job.warnings_json = []
    job.worker_id = None
    job.cancel_requested = False
    job.queued_at = utcnow()
    job.started_at = None
    job.completed_at = None
    job.cancelled_at = None
    job.idempotency_key = None
    db.commit()
    audit(db, "training.job_retried", actor_user_id=user.id, resource_type="training_job", resource_id=job.id, commit=True)
    submit_training_job(job.id)
    response.headers["Location"] = f"/api/v1/training/jobs/{job.id}"
    return job_to_dict(job, dataset_name=_dataset_name_for_job(db, job), candidates=[], model_id=None)


@router.delete("/jobs/{job_id}", status_code=204)
def delete_training_job(job_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    job = _owned_job(db, user, job_id)
    if job.status in ACTIVE_STATUSES:
        raise AppError("CONFLICT", "Cancel the training job before deleting it.", 409)
    model = db.query(TrainedModel).filter(TrainedModel.job_id == job.id).first()
    if model is not None:
        raise AppError(
            "CONFLICT",
            "This job produced a model. Delete the model first if you also want to remove the job record.",
            409,
            details={"model_id": model.id},
        )
    db.delete(job)
    db.commit()
    audit(db, "training.job_deleted", actor_user_id=user.id, resource_type="training_job", resource_id=job_id, commit=True)
    return Response(status_code=204)
