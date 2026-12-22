"""Admin console routes (role admin only, every action audited)."""
from __future__ import annotations

import time
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from ...core.deps import require_admin
from ...core.errors import AppError
from ...database import get_db, utcnow
from ...models.orm import (
    AuditLog,
    AuthSession,
    Dataset,
    FeatureFlag,
    Prediction,
    PredictionBatch,
    Report,
    TrainedModel,
    TrainingJob,
    User,
)
from ...schemas.schemas import AdminQuotaRequest, AdminStatusRequest, FeatureFlagRequest
from ...services.audit import audit
from .helpers import paginate, user_to_dict

router = APIRouter(prefix="/admin", tags=["admin"])

DEFAULT_FLAGS = {
    "what_if_analysis": False,
    "mfa_totp": False,
    "domain_business": False,
    "domain_agriculture": False,
    "domain_weather": False,
    "domain_sports": False,
    "domain_finance": False,
    "domain_cybersecurity": False,
    "domain_healthcare": False,
    "onnx_serving": False,
}

_PROCESS_START = time.time()


@router.get("/users")
def admin_list_users(
    limit: int = Query(20, ge=1, le=100),
    cursor: Optional[str] = None,
    q: Optional[str] = Query(None, max_length=120),
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    query = db.query(User).filter(User.deleted_at.is_(None))
    if q:
        pattern = f"%{q.strip()}%"
        query = query.filter(or_(User.email.ilike(pattern), User.name.ilike(pattern)))
    rows, next_cursor = paginate(query, User, cursor, limit)
    items = []
    for user in rows:
        data = user_to_dict(user)
        data["datasets"] = int(db.query(func.count(Dataset.id)).filter(Dataset.user_id == user.id, Dataset.deleted_at.is_(None)).scalar() or 0)
        data["models"] = int(db.query(func.count(TrainedModel.id)).filter(TrainedModel.user_id == user.id, TrainedModel.deleted_at.is_(None)).scalar() or 0)
        data["jobs"] = int(db.query(func.count(TrainingJob.id)).filter(TrainingJob.user_id == user.id).scalar() or 0)
        items.append(data)
    audit(db, "admin.users_viewed", actor_user_id=admin.id, resource_type="admin", metadata={"count": len(items)}, commit=True)
    return {"items": items, "next_cursor": next_cursor}


@router.patch("/users/{user_id}/quota")
def admin_update_quota(user_id: str, payload: AdminQuotaRequest, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    target = db.get(User, user_id)
    if target is None or target.deleted_at is not None:
        raise AppError("NOT_FOUND", "User not found.", 404)
    cleaned = {k: v for k, v in payload.quota_override.items() if v is not None}
    target.quota_override = cleaned
    audit(db, "admin.quota_updated", actor_user_id=admin.id, resource_type="user", resource_id=target.id, metadata={"quota_override": cleaned}, commit=True)
    return {"user": user_to_dict(target)}


@router.patch("/users/{user_id}/status")
def admin_update_status(user_id: str, payload: AdminStatusRequest, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    target = db.get(User, user_id)
    if target is None or target.deleted_at is not None:
        raise AppError("NOT_FOUND", "User not found.", 404)
    if target.id == admin.id and payload.status == "disabled":
        raise AppError("VALIDATION_ERROR", "You cannot disable your own admin account.", 422)
    target.status = payload.status
    revoked = 0
    if payload.status == "disabled":
        revoked = (
            db.query(AuthSession)
            .filter(AuthSession.user_id == target.id, AuthSession.revoked_at.is_(None))
            .update({AuthSession.revoked_at: utcnow()}, synchronize_session=False)
        )
    audit(
        db,
        "admin.user_status_updated",
        actor_user_id=admin.id,
        resource_type="user",
        resource_id=target.id,
        metadata={"status": payload.status, "reason": payload.reason, "sessions_revoked": revoked},
        commit=True,
    )
    return {"user": user_to_dict(target), "sessions_revoked": revoked}


@router.get("/audit-logs")
def admin_audit_logs(
    limit: int = Query(50, ge=1, le=100),
    cursor: Optional[str] = None,
    action: Optional[str] = Query(None, max_length=80),
    actor_user_id: Optional[str] = Query(None, max_length=36),
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    query = db.query(AuditLog)
    if action:
        query = query.filter(AuditLog.action == action)
    if actor_user_id:
        query = query.filter(AuditLog.actor_user_id == actor_user_id)
    rows, next_cursor = paginate(query, AuditLog, cursor, limit)
    return {
        "items": [
            {
                "id": a.id,
                "actor_user_id": a.actor_user_id,
                "action": a.action,
                "resource_type": a.resource_type,
                "resource_id": a.resource_id,
                "ip_hash": a.ip_hash,
                "request_id": a.request_id,
                "outcome": a.outcome,
                "metadata": a.metadata_json or {},
                "created_at": a.created_at.isoformat() + "Z" if a.created_at else None,
            }
            for a in rows
        ],
        "next_cursor": next_cursor,
    }


@router.get("/metrics")
def admin_metrics(admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    job_counts = {status: int(count) for status, count in db.query(TrainingJob.status, func.count(TrainingJob.id)).group_by(TrainingJob.status).all()}
    active_statuses = ("queued", "validating", "preprocessing", "training", "tuning", "evaluating", "finalizing")
    return {
        "users": {
            "total": int(db.query(func.count(User.id)).filter(User.deleted_at.is_(None)).scalar() or 0),
            "active": int(db.query(func.count(User.id)).filter(User.deleted_at.is_(None), User.status == "active").scalar() or 0),
            "admins": int(db.query(func.count(User.id)).filter(User.deleted_at.is_(None), User.role == "admin").scalar() or 0),
            "verified": int(db.query(func.count(User.id)).filter(User.deleted_at.is_(None), User.email_verified_at.isnot(None)).scalar() or 0),
        },
        "datasets": int(db.query(func.count(Dataset.id)).filter(Dataset.deleted_at.is_(None)).scalar() or 0),
        "training_jobs": job_counts,
        "active_training_jobs": sum(job_counts.get(s, 0) for s in active_statuses),
        "models": int(db.query(func.count(TrainedModel.id)).filter(TrainedModel.deleted_at.is_(None)).scalar() or 0),
        "predictions": int(db.query(func.count(Prediction.id)).scalar() or 0),
        "prediction_batches": int(db.query(func.count(PredictionBatch.id)).scalar() or 0),
        "reports": int(db.query(func.count(Report.id)).scalar() or 0),
        "audit_logs": int(db.query(func.count(AuditLog.id)).scalar() or 0),
        "uptime_seconds": round(time.time() - _PROCESS_START, 1),
        "environment": __import__("os").getenv("PREDICTIQ_ENV", "development"),
    }


def _flag_rows(db: Session) -> list[dict]:
    rows = {f.key: f for f in db.query(FeatureFlag).all()}
    out = []
    for key in sorted(set(DEFAULT_FLAGS) | set(rows)):
        row = rows.get(key)
        out.append(
            {
                "key": key,
                "enabled": bool(row.enabled) if row is not None else bool(DEFAULT_FLAGS.get(key, False)),
                "rollout": row.rollout_json if row is not None else {},
                "updated_at": row.updated_at.isoformat() + "Z" if row is not None and row.updated_at else None,
            }
        )
    return out


@router.get("/feature-flags")
def admin_get_flags(admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    return {"flags": _flag_rows(db), "note": "v2/v3 domain engines and v1.1 features are disabled until their gates are complete."}


@router.patch("/feature-flags/{key}")
def admin_set_flag(key: str, payload: FeatureFlagRequest, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    if not key or len(key) > 60 or not all(ch.isalnum() or ch == "_" for ch in key):
        raise AppError("VALIDATION_ERROR", "Invalid feature flag key.", 422)
    known = set(DEFAULT_FLAGS)
    if key not in known:
        raise AppError("NOT_FOUND", f"Unknown feature flag '{key}'.", 404)
    if payload.enabled and key.startswith("domain_"):
        raise AppError(
            "CONFLICT",
            "Domain engines cannot be enabled in v1.0. They are planned for v2 with their own connectors, evaluation protocols and legal review.",
            409,
        )
    row = db.get(FeatureFlag, key)
    if row is None:
        row = FeatureFlag(key=key, enabled=payload.enabled)
        db.add(row)
    else:
        row.enabled = payload.enabled
    audit(db, "admin.feature_flag_updated", actor_user_id=admin.id, resource_type="feature_flag", resource_id=key, metadata={"enabled": payload.enabled}, commit=True)
    return {"flags": _flag_rows(db)}
