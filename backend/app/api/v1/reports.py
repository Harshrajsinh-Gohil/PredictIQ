"""Report routes: create, list, status, signed download, delete (blueprint 8.2/8.3)."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query, Request, Response
from sqlalchemy.orm import Session

from ...config import REPORT_TEMPLATE_VERSION, get_settings
from ...core.deps import get_current_user
from ...core.errors import AppError
from ...core.security import create_download_token, decode_access_token, decode_download_token
from ...database import get_db, utcnow
from ...models.orm import Report, TrainedModel, User
from ...schemas.schemas import ReportCreateRequest
from ...services.audit import audit
from ...services.storage import get_storage
from ...workers.runner import submit_report
from .helpers import paginate, report_to_dict

router = APIRouter(prefix="/reports", tags=["reports"])

MEDIA_TYPES = {
    "pdf": "application/pdf",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "csv": "text/csv; charset=utf-8",
}


def _owned_report(db: Session, user: User, report_id: str) -> Report:
    row = db.query(Report).filter(Report.id == report_id, Report.user_id == user.id).first()
    if row is None:
        raise AppError("NOT_FOUND", "Report not found.", 404)
    return row


def _owned_model(db: Session, user: User, model_id: str) -> TrainedModel:
    row = (
        db.query(TrainedModel)
        .filter(TrainedModel.id == model_id, TrainedModel.user_id == user.id, TrainedModel.deleted_at.is_(None))
        .first()
    )
    if row is None:
        raise AppError("NOT_FOUND", "Model not found.", 404)
    return row


@router.post("", status_code=202)
def create_report(payload: ReportCreateRequest, response: Response, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    model = _owned_model(db, user, payload.model_id)
    report = Report(
        user_id=user.id,
        job_id=model.job_id,
        model_id=model.id,
        format=payload.format,
        template_version=REPORT_TEMPLATE_VERSION,
        status="queued",
        narrative_mode=payload.narrative_mode,
        include_predictions=payload.include_predictions,
    )
    db.add(report)
    db.flush()
    audit(
        db,
        "report.requested",
        actor_user_id=user.id,
        resource_type="report",
        resource_id=report.id,
        metadata={"format": payload.format, "model_id": model.id, "narrative_mode": payload.narrative_mode},
    )
    db.commit()
    submit_report(report.id)
    response.headers["Location"] = f"/api/v1/reports/{report.id}"
    return {"report": report_to_dict(report)}


@router.get("")
def list_reports(
    limit: int = Query(20, ge=1, le=100),
    cursor: Optional[str] = None,
    model_id: Optional[str] = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(Report).filter(Report.user_id == user.id)
    if model_id:
        query = query.filter(Report.model_id == model_id)
    rows, next_cursor = paginate(query, Report, cursor, limit)
    return {"items": [report_to_dict(r) for r in rows], "next_cursor": next_cursor}


@router.get("/{report_id}")
def get_report(report_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return {"report": report_to_dict(_owned_report(db, user, report_id))}


@router.get("/{report_id}/download-link")
def report_download_link(report_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    report = _owned_report(db, user, report_id)
    if report.status != "succeeded" or not report.storage_key:
        raise AppError("CONFLICT", "Report is not ready for download.", 409, details={"status": report.status})
    settings = get_settings()
    token = create_download_token(user.id, report.id)
    audit(db, "report.download_link_created", actor_user_id=user.id, resource_type="report", resource_id=report.id, commit=True)
    return {
        "url": f"/api/v1/reports/{report.id}/download?token={token}",
        "expires_in_seconds": settings.download_token_seconds,
        "filename": report.filename,
    }


def _resolve_download_principal(db: Session, token: Optional[str], authorization: Optional[str]) -> str:
    if token:
        payload = decode_download_token(token)
        return str(payload["sub"])
    if authorization and authorization.lower().startswith("bearer "):
        payload = decode_access_token(authorization.split(" ", 1)[1])
        user = db.get(User, payload.get("sub"))
        if user is None or user.deleted_at is not None or user.status != "active":
            raise AppError("UNAUTHENTICATED", "Account is not available.", 401)
        return user.id
    raise AppError("UNAUTHENTICATED", "Authentication or a signed download token is required.", 401)


@router.get("/{report_id}/download")
def download_report(report_id: str, request: Request, token: Optional[str] = Query(None), db: Session = Depends(get_db)):
    user_id = _resolve_download_principal(db, token, request.headers.get("authorization"))
    report = db.get(Report, report_id)
    if report is None or report.user_id != user_id:
        raise AppError("NOT_FOUND", "Report not found.", 404)
    if report.status != "succeeded" or not report.storage_key:
        raise AppError("CONFLICT", "Report is not ready for download.", 409, details={"status": report.status})
    storage = get_storage()
    data = storage.read_bytes(report.storage_key)
    filename = report.filename or f"predictiq_report.{report.format}"
    media = MEDIA_TYPES.get(report.format, "application/octet-stream")
    audit(db, "report.downloaded", actor_user_id=user_id, resource_type="report", resource_id=report.id, commit=True)
    return Response(
        content=data,
        media_type=media,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )


@router.delete("/{report_id}", status_code=204)
def delete_report(report_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    report = _owned_report(db, user, report_id)
    storage = get_storage()
    key = report.storage_key
    db.delete(report)
    audit(db, "report.deleted", actor_user_id=user.id, resource_type="report", resource_id=report_id)
    db.commit()
    if key:
        storage.delete(key)
    return Response(status_code=204)
