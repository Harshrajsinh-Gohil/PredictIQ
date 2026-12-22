"""User profile, preferences, sessions, data export, quota and account deletion."""
from __future__ import annotations

from datetime import timedelta

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.orm import Session

from ...core.deps import get_current_user
from ...core.errors import AppError
from ...core.security import verify_password
from ...database import get_db, utcnow
from ...models.orm import (
    AuthSession,
    ConsentRecord,
    DataDeletionRequest,
    Dataset,
    DatasetProfile,
    DatasetVersion,
    EmailToken,
    ModelCandidate,
    ModelExplanation,
    Prediction,
    PredictionBatch,
    Report,
    TrainedModel,
    TrainingJob,
    User,
)
from ...schemas.schemas import AccountDeleteRequest, UserUpdateRequest
from ...services.audit import audit
from ...services.quota import quota_overview
from ...services.storage import get_storage
from .helpers import iso, user_to_dict

router = APIRouter(prefix="/users", tags=["users"])


@router.get("/me")
def get_me(user: User = Depends(get_current_user)):
    return {"user": user_to_dict(user)}


@router.patch("/me")
def update_me(payload: UserUpdateRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if payload.name is not None:
        user.name = payload.name.strip()
    if payload.settings is not None:
        merged = dict(user.settings_json or {})
        merged.update(payload.settings)
        if payload.settings.get("llm_assisted") is True and not merged.get("llm_assisted"):
            raise AppError("VALIDATION_ERROR", "Invalid settings update.", 422)
        user.settings_json = merged
    db.commit()
    audit(db, "user.updated", actor_user_id=user.id, resource_type="user", resource_id=user.id, metadata={"fields": [k for k in payload.model_dump(exclude_none=True).keys()]}, commit=True)
    return {"user": user_to_dict(user)}


@router.get("/me/quota")
def my_quota(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return quota_overview(db, user)


@router.get("/me/sessions")
def my_sessions(request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    current_sid = getattr(request.state, "session_id", None)
    now = utcnow()
    rows = (
        db.query(AuthSession)
        .filter(AuthSession.user_id == user.id, AuthSession.revoked_at.is_(None), AuthSession.expires_at > now)
        .order_by(AuthSession.issued_at.desc())
        .limit(50)
        .all()
    )
    return {
        "sessions": [
            {
                "id": s.id,
                "user_agent": s.user_agent,
                "issued_at": iso(s.issued_at),
                "expires_at": iso(s.expires_at),
                "current": s.id == current_sid,
            }
            for s in rows
        ]
    }


@router.delete("/me/sessions/{session_id}", status_code=204)
def revoke_session(session_id: str, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    session = db.get(AuthSession, session_id)
    if session is None or session.user_id != user.id:
        raise AppError("NOT_FOUND", "Session not found.", 404)
    if session.revoked_at is None:
        session.revoked_at = utcnow()
    db.commit()
    audit(db, "user.session_revoked", actor_user_id=user.id, resource_type="session", resource_id=session.id, commit=True)
    return Response(status_code=204)


@router.get("/me/export")
def export_my_data(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    datasets = db.query(Dataset).filter(Dataset.user_id == user.id, Dataset.deleted_at.is_(None)).all()
    dataset_ids = [d.id for d in datasets]
    versions = db.query(DatasetVersion).filter(DatasetVersion.dataset_id.in_(dataset_ids)).all() if dataset_ids else []
    version_ids = [v.id for v in versions]
    jobs = db.query(TrainingJob).filter(TrainingJob.user_id == user.id).all()
    job_ids = [j.id for j in jobs]
    models = db.query(TrainedModel).filter(TrainedModel.user_id == user.id, TrainedModel.deleted_at.is_(None)).all()
    predictions = db.query(Prediction).filter(Prediction.user_id == user.id).order_by(Prediction.created_at.desc()).limit(5000).all()
    batches = db.query(PredictionBatch).filter(PredictionBatch.user_id == user.id).order_by(PredictionBatch.created_at.desc()).limit(1000).all()
    reports = db.query(Report).filter(Report.user_id == user.id).order_by(Report.created_at.desc()).limit(1000).all()
    consents = db.query(ConsentRecord).filter(ConsentRecord.user_id == user.id).all()
    export = {
        "exported_at": iso(utcnow()),
        "account": user_to_dict(user),
        "consents": [{"document": c.document, "version": c.version, "accepted_at": iso(c.accepted_at)} for c in consents],
        "datasets": [
            {
                "id": d.id,
                "name": d.name,
                "original_filename": d.original_filename,
                "status": d.status,
                "license_note": d.license_note,
                "created_at": iso(d.created_at),
                "versions": [
                    {
                        "id": v.id,
                        "version_no": v.version_no,
                        "rows": v.rows,
                        "columns": v.columns,
                        "encoding": v.encoding,
                        "delimiter": v.delimiter,
                        "content_sha256": v.content_sha256,
                        "schema": v.schema_json,
                        "transform_log": v.transform_log_json,
                        "created_at": iso(v.created_at),
                    }
                    for v in versions
                    if v.dataset_id == d.id
                ],
            }
            for d in datasets
        ],
        "training_jobs": [
            {
                "id": j.id,
                "task_type": j.task_type,
                "target_column": j.target_column,
                "preset": j.preset,
                "status": j.status,
                "outcome": j.outcome,
                "primary_metric": j.principal_metric,
                "config": j.config_json,
                "split": j.split_spec_json,
                "result": j.result_json,
                "created_at": iso(j.queued_at),
                "completed_at": iso(j.completed_at),
            }
            for j in jobs
        ],
        "models": [
            {
                "id": m.id,
                "job_id": m.job_id,
                "name": m.name,
                "version_no": m.version_no,
                "task_type": m.task_type,
                "target_column": m.target_column,
                "algorithm": m.algorithm,
                "input_schema": m.input_schema_json,
                "pipeline_config": m.pipeline_config_json,
                "calibration": m.calibration_json,
                "interval_method": m.interval_method_json,
                "baseline_comparison": m.baseline_comparison_json,
                "created_at": iso(m.created_at),
            }
            for m in models
        ],
        "predictions": [
            {
                "id": p.id,
                "model_id": p.model_id,
                "input": p.input_json,
                "output": p.output_json,
                "warnings": p.warnings_json,
                "created_at": iso(p.created_at),
            }
            for p in predictions
        ],
        "prediction_batches": [
            {
                "id": b.id,
                "model_id": b.model_id,
                "status": b.status,
                "row_count": b.row_count,
                "summary": b.summary_json,
                "drift": b.drift_json,
                "created_at": iso(b.created_at),
            }
            for b in batches
        ],
        "reports": [
            {
                "id": r.id,
                "model_id": r.model_id,
                "format": r.format,
                "status": r.status,
                "filename": r.filename,
                "sha256": r.sha256,
                "created_at": iso(r.created_at),
            }
            for r in reports
        ],
    }
    audit(db, "user.data_exported", actor_user_id=user.id, resource_type="user", resource_id=user.id, commit=True)
    return export


@router.delete("/me", status_code=204)
def delete_my_account(payload: AccountDeleteRequest, response: Response, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not verify_password(payload.password, user.password_hash):
        raise AppError("UNAUTHENTICATED", "Password confirmation failed.", 401)
    storage = get_storage()
    user_id = user.id
    datasets = db.query(Dataset).filter(Dataset.user_id == user_id).all()
    dataset_ids = [d.id for d in datasets]
    versions = db.query(DatasetVersion).filter(DatasetVersion.dataset_id.in_(dataset_ids)).all() if dataset_ids else []
    version_ids = [v.id for v in versions]
    jobs = db.query(TrainingJob).filter(TrainingJob.user_id == user_id).all()
    job_ids = [j.id for j in jobs]
    models = db.query(TrainedModel).filter(TrainedModel.user_id == user_id).all()
    model_ids = [m.id for m in models]

    keys: list[str] = [v.storage_key for v in versions if v.storage_key]
    keys += [m.artifact_storage_key for m in models if m.artifact_storage_key]
    reports = db.query(Report).filter(Report.user_id == user_id).all()
    keys += [r.storage_key for r in reports if r.storage_key]
    batches = db.query(PredictionBatch).filter(PredictionBatch.user_id == user_id).all()
    for b in batches:
        if b.input_storage_key:
            keys.append(b.input_storage_key)
        if b.output_storage_key:
            keys.append(b.output_storage_key)

    # Delete dependent records in dependency order.
    if model_ids:
        db.query(Report).filter(Report.model_id.in_(model_ids)).delete(synchronize_session=False)
        db.query(ModelExplanation).filter(ModelExplanation.model_id.in_(model_ids)).delete(synchronize_session=False)
        db.query(Prediction).filter(Prediction.model_id.in_(model_ids)).delete(synchronize_session=False)
        db.query(PredictionBatch).filter(PredictionBatch.model_id.in_(model_ids)).delete(synchronize_session=False)
        db.query(TrainedModel).filter(TrainedModel.id.in_(model_ids)).delete(synchronize_session=False)
    db.query(Prediction).filter(Prediction.user_id == user_id).delete(synchronize_session=False)
    db.query(Report).filter(Report.user_id == user_id).delete(synchronize_session=False)
    db.query(PredictionBatch).filter(PredictionBatch.user_id == user_id).delete(synchronize_session=False)
    if job_ids:
        db.query(ModelCandidate).filter(ModelCandidate.job_id.in_(job_ids)).delete(synchronize_session=False)
        db.query(TrainingJob).filter(TrainingJob.id.in_(job_ids)).delete(synchronize_session=False)
    if version_ids:
        db.query(DatasetProfile).filter(DatasetProfile.dataset_version_id.in_(version_ids)).delete(synchronize_session=False)
    if dataset_ids:
        db.query(DatasetVersion).filter(DatasetVersion.dataset_id.in_(dataset_ids)).delete(synchronize_session=False)
        db.query(Dataset).filter(Dataset.id.in_(dataset_ids)).delete(synchronize_session=False)
    db.query(EmailToken).filter(EmailToken.user_id == user_id).delete(synchronize_session=False)
    db.query(ConsentRecord).filter(ConsentRecord.user_id == user_id).delete(synchronize_session=False)
    db.query(AuthSession).filter(AuthSession.user_id == user_id).delete(synchronize_session=False)
    db.add(DataDeletionRequest(user_id=user_id, scope="account", completed_at=utcnow()))
    audit(db, "account.deleted", actor_user_id=user_id, resource_type="user", resource_id=user_id, metadata={"datasets": len(dataset_ids), "models": len(model_ids)})
    db.delete(user)
    db.commit()
    for key in keys:
        storage.delete(key)
    response.delete_cookie(key="refresh_token", path="/api/v1/auth")
    return Response(status_code=204)
