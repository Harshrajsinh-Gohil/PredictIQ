"""Dataset upload, preview, analysis, cleaning, versioning, task suggestions
and leakage checks (blueprint sections 6.2, 6.3, 6.5, 8.2)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from sqlalchemy import func
from sqlalchemy.orm import Session

from ...config import get_settings
from ...core.deps import get_current_user
from ...core.errors import AppError
from ...core.rate_limit import limiter
from ...core.security import sha256_hex
from ...database import get_db, utcnow
from ...models.orm import (
    Dataset,
    DatasetProfile,
    DatasetVersion,
    ModelCandidate,
    ModelExplanation,
    Prediction,
    PredictionBatch,
    Report,
    TrainedModel,
    TrainingJob,
    User,
)
from ...schemas.schemas import DatasetUpdateRequest, TransformRequest
from ...services.audit import audit
from ...services.cleaning import apply_cleaning
from ...services.ingestion import dataframe_to_csv_bytes, parse_upload, read_csv_strings, typed_dataframe
from ...services.leakage import run_leakage_check
from ...services.profiling import infer_schema, profile_dataframe
from ...services.quota import check_dataset_count_quota, check_storage_quota
from ...services.storage import get_storage
from ...services.sufficiency import check_sufficiency
from ...services.task_detection import feature_selection, suggest_tasks, target_warnings
from .helpers import dataset_to_dict, iso, paginate, require_verified_for_upload, version_to_dict

router = APIRouter(prefix="/datasets", tags=["datasets"])


def _owned_dataset(db: Session, user: User, dataset_id: str, *, include_deleted: bool = False) -> Dataset:
    query = db.query(Dataset).filter(Dataset.id == dataset_id, Dataset.user_id == user.id)
    if not include_deleted:
        query = query.filter(Dataset.deleted_at.is_(None))
    dataset = query.first()
    if dataset is None:
        raise AppError("NOT_FOUND", "Dataset not found.", 404)
    return dataset


def _resolve_version(db: Session, dataset: Dataset, version_id: str | None) -> DatasetVersion:
    if version_id:
        version = db.get(DatasetVersion, version_id)
        if version is None or version.dataset_id != dataset.id:
            raise AppError("NOT_FOUND", "Dataset version not found.", 404)
        return version
    version = db.get(DatasetVersion, dataset.current_version_id) if dataset.current_version_id else None
    if version is None:
        raise AppError("NOT_FOUND", "Dataset has no versions.", 404)
    return version


def _profile_row(db: Session, version: DatasetVersion) -> DatasetProfile:
    row = db.query(DatasetProfile).filter(DatasetProfile.dataset_version_id == version.id).first()
    if row is None:
        raise AppError("NOT_FOUND", "Profile not found for this version.", 404)
    return row


def _analysis_payload(version: DatasetVersion, profile_row: DatasetProfile) -> dict[str, Any]:
    return {
        "version": version_to_dict(version),
        "schema": version.schema_json,
        "profile": profile_row.profile_json,
        "quality": profile_row.quality_json,
    }


def _ingest_and_store(
    db: Session,
    user: User,
    raw_df,
    display_names: dict[str, str],
    *,
    encoding: str | None,
    delimiter: str | None,
    sheet_name: str | None,
    sheet_names: list[str] | None,
    ingestion_warnings: list[str],
    original_filename: str,
):
    schema = infer_schema(raw_df, display_names)
    canonical = dataframe_to_csv_bytes(raw_df)
    digest = sha256_hex(canonical)
    profile, quality = profile_dataframe(
        raw_df,
        schema,
        file_size_bytes=len(canonical),
        content_sha256=digest,
        encoding=encoding,
        delimiter=delimiter,
        sheet_name=sheet_name,
        sheet_names=sheet_names,
    )
    profile["ingestion"] = {
        "warnings": ingestion_warnings,
        "original_filename": original_filename,
    }
    return schema, canonical, digest, profile, quality


@router.post("/upload", status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    sheet_name: Optional[str] = Form(None),
    header_row: int = Form(1),
    encoding: Optional[str] = Form(None),
    delimiter: Optional[str] = Form(None),
    name: Optional[str] = Form(None),
    license_note: Optional[str] = Form(None),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    settings = get_settings()
    limiter.check(f"upload:{user.id}", settings.uploads_per_hour, 3600, "Upload limit reached. Try again later.")
    filename = file.filename or "upload.csv"
    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise AppError("VALIDATION_ERROR", f"The file exceeds the {settings.max_upload_mb} MB upload limit.", 413, details={"limit_mb": settings.max_upload_mb})
    require_verified_for_upload(user, len(data))
    check_dataset_count_quota(db, user)
    check_storage_quota(db, user, len(data))

    parsed = parse_upload(
        data,
        filename,
        sheet_name=(sheet_name or None),
        header_row=int(header_row or 1),
        encoding=(encoding or None),
        delimiter=(delimiter or None),
    )
    schema, canonical, digest, profile, quality = _ingest_and_store(
        db,
        user,
        parsed.df,
        parsed.display_names,
        encoding=parsed.encoding,
        delimiter=parsed.delimiter,
        sheet_name=parsed.sheet_name,
        sheet_names=parsed.sheet_names,
        ingestion_warnings=parsed.warnings,
        original_filename=filename,
    )
    storage = get_storage()
    key = storage.new_key(f"datasets/{user.id}", ".csv")
    storage.save_bytes(key, canonical)
    display_stem = Path(filename).stem.strip()[:200] or "dataset"
    dataset = Dataset(
        user_id=user.id,
        name=(name.strip()[:200] if name and name.strip() else display_stem),
        original_filename=filename[:255],
        status="ready",
        source_type="upload",
        license_note=(license_note or None),
    )
    db.add(dataset)
    db.flush()
    version = DatasetVersion(
        dataset_id=dataset.id,
        version_no=1,
        storage_key=key,
        content_sha256=digest,
        rows=schema["row_count"],
        columns=schema["column_count"],
        encoding=parsed.encoding,
        delimiter=parsed.delimiter,
        sheet_name=parsed.sheet_name,
        schema_json=schema,
        parent_version_id=None,
        transform_log_json=[],
        size_bytes=len(canonical),
    )
    db.add(version)
    db.flush()
    profile_row = DatasetProfile(dataset_version_id=version.id, profile_json=profile, quality_json=quality, profiler_version="1.0")
    db.add(profile_row)
    dataset.current_version_id = version.id
    db.flush()
    audit(
        db,
        "dataset.uploaded",
        actor_user_id=user.id,
        resource_type="dataset",
        resource_id=dataset.id,
        metadata={"rows": schema["row_count"], "columns": schema["column_count"], "size_bytes": len(canonical)},
    )
    db.commit()
    return {
        "dataset": dataset_to_dict(dataset, version, quality_score=quality.get("score"), quality_grade=quality.get("grade"), version_count=1),
        "version": version_to_dict(version),
        "analysis": _analysis_payload(version, profile_row),
    }


@router.get("")
def list_datasets(
    limit: int = Query(20, ge=1, le=100),
    cursor: Optional[str] = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(Dataset).filter(Dataset.user_id == user.id, Dataset.deleted_at.is_(None))
    rows, next_cursor = paginate(query, Dataset, cursor, limit)
    items = []
    for dataset in rows:
        current = db.get(DatasetVersion, dataset.current_version_id) if dataset.current_version_id else None
        profile_row = db.query(DatasetProfile).filter(DatasetProfile.dataset_version_id == current.id).first() if current else None
        quality = (profile_row.quality_json if profile_row else {}) or {}
        version_count = int(db.query(func.count(DatasetVersion.id)).filter(DatasetVersion.dataset_id == dataset.id).scalar() or 0)
        items.append(dataset_to_dict(dataset, current, quality_score=quality.get("score"), quality_grade=quality.get("grade"), version_count=version_count))
    return {"items": items, "next_cursor": next_cursor}


@router.get("/{dataset_id}")
def get_dataset(dataset_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    dataset = _owned_dataset(db, user, dataset_id)
    versions = db.query(DatasetVersion).filter(DatasetVersion.dataset_id == dataset.id).order_by(DatasetVersion.version_no.asc()).all()
    current = db.get(DatasetVersion, dataset.current_version_id) if dataset.current_version_id else None
    profile_row = db.query(DatasetProfile).filter(DatasetProfile.dataset_version_id == current.id).first() if current else None
    quality = (profile_row.quality_json if profile_row else {}) or {}
    data = dataset_to_dict(dataset, current, quality_score=quality.get("score"), quality_grade=quality.get("grade"), version_count=len(versions))
    data["versions"] = [version_to_dict(v) for v in versions]
    return {"dataset": data}


@router.patch("/{dataset_id}")
def update_dataset(dataset_id: str, payload: DatasetUpdateRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    dataset = _owned_dataset(db, user, dataset_id)
    if payload.name is not None:
        dataset.name = payload.name.strip()
    if payload.license_note is not None:
        dataset.license_note = payload.license_note
    dataset.updated_at = utcnow()
    db.commit()
    audit(db, "dataset.updated", actor_user_id=user.id, resource_type="dataset", resource_id=dataset.id, commit=True)
    current = db.get(DatasetVersion, dataset.current_version_id) if dataset.current_version_id else None
    return {"dataset": dataset_to_dict(dataset, current)}


@router.get("/{dataset_id}/versions")
def list_versions(dataset_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    dataset = _owned_dataset(db, user, dataset_id)
    versions = db.query(DatasetVersion).filter(DatasetVersion.dataset_id == dataset.id).order_by(DatasetVersion.version_no.asc()).all()
    return {
        "current_version_id": dataset.current_version_id,
        "versions": [{**version_to_dict(v), "is_current": v.id == dataset.current_version_id} for v in versions],
    }


@router.get("/{dataset_id}/preview")
def preview_dataset(
    dataset_id: str,
    version_id: Optional[str] = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dataset = _owned_dataset(db, user, dataset_id)
    version = _resolve_version(db, dataset, version_id)
    storage = get_storage()
    raw = read_csv_strings(storage.read_bytes(version.storage_key))
    total = int(len(raw))
    page = raw.iloc[offset : offset + limit]
    columns = [
        {"name": c["name"], "display_name": c.get("display_name", c["name"]), "dtype": c["dtype"]}
        for c in version.schema_json.get("columns", [])
    ]
    rows = []
    for rec in page.to_dict(orient="records"):
        rows.append([None if (isinstance(v, float) and v != v) else v for v in rec.values()])
    return {"columns": columns, "rows": rows, "total": total, "offset": offset, "limit": limit}


@router.get("/{dataset_id}/analysis")
def dataset_analysis(dataset_id: str, version_id: Optional[str] = None, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    dataset = _owned_dataset(db, user, dataset_id)
    version = _resolve_version(db, dataset, version_id)
    return _analysis_payload(version, _profile_row(db, version))


@router.post("/{dataset_id}/transform", status_code=201)
def transform_dataset(dataset_id: str, payload: TransformRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    dataset = _owned_dataset(db, user, dataset_id)
    current = _resolve_version(db, dataset, None)
    storage = get_storage()
    raw = read_csv_strings(storage.read_bytes(current.storage_key))
    cleaned, display_names, log_entries, warnings = apply_cleaning(raw, current.schema_json, payload.actions, actor_id=user.id)
    schema, canonical, digest, profile, quality = _ingest_and_store(
        db,
        user,
        cleaned,
        display_names,
        encoding="utf-8",
        delimiter=",",
        sheet_name=current.sheet_name,
        sheet_names=None,
        ingestion_warnings=[],
        original_filename=dataset.original_filename,
    )
    check_storage_quota(db, user, len(canonical))
    max_no = int(db.query(func.coalesce(func.max(DatasetVersion.version_no), 0)).filter(DatasetVersion.dataset_id == dataset.id).scalar() or 0)
    key = storage.new_key(f"datasets/{user.id}", ".csv")
    storage.save_bytes(key, canonical)
    version = DatasetVersion(
        dataset_id=dataset.id,
        version_no=max_no + 1,
        storage_key=key,
        content_sha256=digest,
        rows=schema["row_count"],
        columns=schema["column_count"],
        encoding="utf-8",
        delimiter=",",
        sheet_name=current.sheet_name,
        schema_json=schema,
        parent_version_id=current.id,
        transform_log_json=(current.transform_log_json or []) + log_entries,
        size_bytes=len(canonical),
    )
    db.add(version)
    db.flush()
    profile_row = DatasetProfile(dataset_version_id=version.id, profile_json=profile, quality_json=quality, profiler_version="1.0")
    db.add(profile_row)
    dataset.current_version_id = version.id
    dataset.updated_at = utcnow()
    db.flush()
    audit(
        db,
        "dataset.transformed",
        actor_user_id=user.id,
        resource_type="dataset",
        resource_id=dataset.id,
        metadata={"version_no": version.version_no, "actions": [a["action"] for a in log_entries], "rows": schema["row_count"]},
    )
    db.commit()
    return {
        "dataset": dataset_to_dict(dataset, version, quality_score=quality.get("score"), quality_grade=quality.get("grade")),
        "version": version_to_dict(version),
        "analysis": _analysis_payload(version, profile_row),
        "applied": log_entries,
        "warnings": warnings,
    }


@router.get("/{dataset_id}/task-suggestions")
def task_suggestions(dataset_id: str, version_id: Optional[str] = None, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    dataset = _owned_dataset(db, user, dataset_id)
    version = _resolve_version(db, dataset, version_id)
    profile_row = _profile_row(db, version)
    result = suggest_tasks(version.schema_json, profile_row.profile_json)
    result["version_id"] = version.id
    return result


@router.get("/{dataset_id}/leakage-check")
def leakage_check(
    dataset_id: str,
    target: str = Query(..., min_length=1, max_length=300),
    task_type: str = Query(...),
    version_id: Optional[str] = None,
    group_column: Optional[str] = None,
    include_sensitive: bool = False,
    include_high_cardinality: bool = False,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if task_type not in ("classification", "regression"):
        raise AppError("VALIDATION_ERROR", "task_type must be classification or regression.", 422)
    dataset = _owned_dataset(db, user, dataset_id)
    version = _resolve_version(db, dataset, version_id)
    schema = version.schema_json
    if not any(c["name"] == target for c in schema.get("columns", [])):
        raise AppError("NOT_FOUND", f"Target column '{target}' was not found in the dataset.", 404)
    profile_row = _profile_row(db, version)
    storage = get_storage()
    typed = typed_dataframe(read_csv_strings(storage.read_bytes(version.storage_key)), schema)
    fsel = feature_selection(
        schema,
        target,
        include_sensitive=include_sensitive,
        include_high_cardinality=include_high_cardinality,
        include_identifiers=False,
    )
    feature_cols = [f["name"] for f in fsel["features"]]
    group_ok = group_column if group_column and any(c["name"] == group_column for c in schema["columns"]) and group_column != target else None
    leak = run_leakage_check(typed, schema, profile_row.profile_json, target, task_type, feature_cols, group_column=group_ok)
    suff = check_sufficiency(typed, schema, target, task_type, feature_cols, acknowledge_imbalance=False)
    return {
        "version_id": version.id,
        "target": target,
        "task_type": task_type,
        "leakage": leak,
        "target_warnings": target_warnings(schema, target),
        "features": fsel["features"],
        "excluded": fsel["excluded"],
        "sufficiency": suff,
    }


@router.delete("/{dataset_id}")
def delete_dataset(
    dataset_id: str,
    mode: Optional[str] = Query(None, pattern="^(delete_all|keep_models)$"),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dataset = _owned_dataset(db, user, dataset_id)
    versions = db.query(DatasetVersion).filter(DatasetVersion.dataset_id == dataset.id).all()
    version_ids = [v.id for v in versions]
    jobs = db.query(TrainingJob).filter(TrainingJob.dataset_version_id.in_(version_ids)).all() if version_ids else []
    job_ids = [j.id for j in jobs]
    models = db.query(TrainedModel).filter(TrainedModel.job_id.in_(job_ids)).all() if job_ids else []
    model_ids = [m.id for m in models]
    predictions_count = int(db.query(func.count(Prediction.id)).filter(Prediction.model_id.in_(model_ids)).scalar() or 0) if model_ids else 0
    reports_count = int(db.query(func.count(Report.id)).filter(Report.model_id.in_(model_ids)).scalar() or 0) if model_ids else 0
    deps = {"training_jobs": len(jobs), "models": len(models), "predictions": predictions_count, "reports": reports_count}

    if mode == "keep_models" and models:
        dataset.deleted_at = utcnow()
        dataset.status = "deleted"
        dataset.updated_at = utcnow()
        db.commit()
        audit(db, "dataset.deleted", actor_user_id=user.id, resource_type="dataset", resource_id=dataset.id, metadata={"mode": "keep_models", "kept_models": len(models)})
        return {"message": "Dataset deleted. Dependent models were kept and marked with a deleted source dataset.", "kept_models": len(models), "dependencies": deps}

    if (jobs or models) and mode != "delete_all":
        raise AppError(
            "CONFLICT",
            "This dataset has dependent training jobs or models. Confirm how to delete it.",
            409,
            details={
                "dependencies": deps,
                "options": [
                    {"mode": "delete_all", "description": "Delete the dataset and all dependent jobs, models, predictions and reports."},
                    {"mode": "keep_models", "description": "Delete the dataset but keep models working and mark them as having a deleted source dataset."},
                ],
            },
        )

    storage = get_storage()
    keys: list[str] = [v.storage_key for v in versions if v.storage_key]
    keys += [m.artifact_storage_key for m in models if m.artifact_storage_key]
    batches = db.query(PredictionBatch).filter(PredictionBatch.model_id.in_(model_ids)).all() if model_ids else []
    reports = db.query(Report).filter(Report.model_id.in_(model_ids)).all() if model_ids else []
    for b in batches:
        keys += [k for k in (b.input_storage_key, b.output_storage_key) if k]
    keys += [r.storage_key for r in reports if r.storage_key]
    if model_ids:
        db.query(Report).filter(Report.model_id.in_(model_ids)).delete(synchronize_session=False)
        db.query(ModelExplanation).filter(ModelExplanation.model_id.in_(model_ids)).delete(synchronize_session=False)
        db.query(Prediction).filter(Prediction.model_id.in_(model_ids)).delete(synchronize_session=False)
        db.query(PredictionBatch).filter(PredictionBatch.model_id.in_(model_ids)).delete(synchronize_session=False)
        db.query(TrainedModel).filter(TrainedModel.id.in_(model_ids)).delete(synchronize_session=False)
    if job_ids:
        db.query(ModelCandidate).filter(ModelCandidate.job_id.in_(job_ids)).delete(synchronize_session=False)
        db.query(TrainingJob).filter(TrainingJob.id.in_(job_ids)).delete(synchronize_session=False)
    if version_ids:
        db.query(DatasetProfile).filter(DatasetProfile.dataset_version_id.in_(version_ids)).delete(synchronize_session=False)
    db.query(DatasetVersion).filter(DatasetVersion.dataset_id == dataset.id).delete(synchronize_session=False)
    db.delete(dataset)
    audit(db, "dataset.deleted", actor_user_id=user.id, resource_type="dataset", resource_id=dataset_id, metadata={"mode": "delete_all", "dependencies": deps})
    db.commit()
    for key in keys:
        storage.delete(key)
    return {"message": "Dataset and dependent items were deleted.", "deleted_models": len(models), "deleted_jobs": len(jobs), "dependencies": deps}
