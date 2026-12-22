"""Prediction routes: single, batch, batch status/download, history, delete."""
from __future__ import annotations

import base64
import binascii
import json
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Header, Query, Response, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from ...config import get_settings
from ...core.deps import get_current_user
from ...core.errors import AppError
from ...database import get_db, utcnow
from ...models.orm import Prediction, PredictionBatch, TrainedModel, User
from ...schemas.schemas import SinglePredictionRequest
from ...services.audit import audit
from ...services.prediction import (
    batch_to_dict,
    create_batch_prediction,
    predict_single,
    prediction_to_dict,
    sanitize_filename,
)
from ...services.storage import get_storage
from .helpers import iso

router = APIRouter(prefix="/predictions", tags=["predictions"])


def _owned_model(db: Session, user: User, model_id: str) -> TrainedModel:
    row = (
        db.query(TrainedModel)
        .filter(TrainedModel.id == model_id, TrainedModel.user_id == user.id, TrainedModel.deleted_at.is_(None))
        .first()
    )
    if row is None:
        raise AppError("NOT_FOUND", "Model not found.", 404)
    return row


def _owned_batch(db: Session, user: User, batch_id: str) -> PredictionBatch:
    row = db.query(PredictionBatch).filter(PredictionBatch.id == batch_id, PredictionBatch.user_id == user.id).first()
    if row is None:
        raise AppError("NOT_FOUND", "Batch prediction not found.", 404)
    return row


@router.post("/single", status_code=201)
def single_prediction(payload: SinglePredictionRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    model = _owned_model(db, user, payload.model_id)
    result = predict_single(db, user, model, payload.input)
    return result


@router.post("/batch", status_code=202)
async def batch_prediction(
    response: Response,
    model_id: str = Form(...),
    file: UploadFile = File(...),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    settings = get_settings()
    model = _owned_model(db, user, model_id)
    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise AppError("VALIDATION_ERROR", f"The file exceeds the {settings.max_upload_mb} MB upload limit.", 413, details={"limit_mb": settings.max_upload_mb})
    batch, queued = create_batch_prediction(
        db, user, model, data, file.filename or "batch.csv", idempotency_key=(idempotency_key or "").strip()[:100] or None
    )
    response.status_code = 202 if queued else 201
    if queued:
        response.headers["Location"] = f"/api/v1/predictions/batch/{batch.id}"
    return {"batch": batch_to_dict(batch)}


@router.get("/batch/{batch_id}")
def get_batch(batch_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    batch = _owned_batch(db, user, batch_id)
    return {"batch": batch_to_dict(batch)}


@router.get("/batch/{batch_id}/download")
def download_batch(batch_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    batch = _owned_batch(db, user, batch_id)
    if batch.status != "succeeded" or not batch.output_storage_key:
        raise AppError("CONFLICT", "Batch results are not available for download.", 409)
    storage = get_storage()
    data = storage.read_bytes(batch.output_storage_key)
    filename = sanitize_filename(f"predictiq_batch_{batch.id[:8]}.csv", "predictiq_batch.csv")
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )


def _decode_offset(cursor: Optional[str]) -> int:
    if not cursor:
        return 0
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8")
        data = json.loads(raw)
        offset = int(data.get("offset", 0))
        return max(0, offset)
    except (binascii.Error, ValueError, TypeError, json.JSONDecodeError):
        raise AppError("VALIDATION_ERROR", "Invalid pagination cursor.", 422)


@router.get("/history")
def prediction_history(
    limit: int = Query(20, ge=1, le=100),
    cursor: Optional[str] = None,
    model_id: Optional[str] = None,
    kind: Optional[str] = Query(None, pattern="^(single|batch)$"),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    limit = max(1, min(limit, 100))
    offset = _decode_offset(cursor)
    items: list[dict] = []
    if kind in (None, "single"):
        query = db.query(Prediction).filter(Prediction.user_id == user.id)
        if model_id:
            query = query.filter(Prediction.model_id == model_id)
        preds = query.order_by(Prediction.created_at.desc()).limit(limit + offset + 1).all()
        names = {m.id: m.name for m in db.query(TrainedModel).filter(TrainedModel.id.in_([p.model_id for p in preds] or ["-"])).all()}
        for p in preds:
            items.append({"kind": "single", **prediction_to_dict(p, names.get(p.model_id))})
    if kind in (None, "batch"):
        query = db.query(PredictionBatch).filter(PredictionBatch.user_id == user.id)
        if model_id:
            query = query.filter(PredictionBatch.model_id == model_id)
        batches = query.order_by(PredictionBatch.created_at.desc()).limit(limit + offset + 1).all()
        names = {m.id: m.name for m in db.query(TrainedModel).filter(TrainedModel.id.in_([b.model_id for b in batches] or ["-"])).all()}
        for b in batches:
            items.append({"kind": "batch", **batch_to_dict(b), "model_name": names.get(b.model_id)})
    items.sort(key=lambda i: i.get("created_at") or "", reverse=True)
    page = items[offset : offset + limit]
    next_cursor = None
    if len(items) > offset + limit:
        next_cursor = base64.urlsafe_b64encode(json.dumps({"offset": offset + limit}).encode("utf-8")).decode("ascii")
    return {"items": page, "next_cursor": next_cursor}


@router.get("/{prediction_id}")
def get_prediction(prediction_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    pred = db.get(Prediction, prediction_id)
    if pred is None or pred.user_id != user.id:
        raise AppError("NOT_FOUND", "Prediction not found.", 404)
    model = db.get(TrainedModel, pred.model_id)
    return {"prediction": prediction_to_dict(pred, model.name if model else None)}


@router.delete("/{prediction_id}", status_code=204)
def delete_prediction(prediction_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    pred = db.get(Prediction, prediction_id)
    if pred is not None and pred.user_id == user.id:
        db.delete(pred)
        audit(db, "prediction.deleted", actor_user_id=user.id, resource_type="prediction", resource_id=prediction_id, commit=True)
        return Response(status_code=204)
    batch = db.query(PredictionBatch).filter(PredictionBatch.id == prediction_id, PredictionBatch.user_id == user.id).first()
    if batch is None:
        raise AppError("NOT_FOUND", "Prediction or batch prediction not found.", 404)
    storage = get_storage()
    keys = [k for k in (batch.input_storage_key, batch.output_storage_key) if k]
    batch_id = batch.id
    db.delete(batch)
    audit(db, "prediction.batch_deleted", actor_user_id=user.id, resource_type="prediction_batch", resource_id=batch_id)
    db.commit()
    for key in keys:
        storage.delete(key)
    return Response(status_code=204)
