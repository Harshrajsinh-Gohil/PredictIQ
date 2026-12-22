"""Trained model routes: list, detail, schema, evaluation, explanations, rename, delete."""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy.orm import Session

from ...core.deps import get_current_user
from ...core.errors import AppError
from ...database import get_db
from ...models.orm import (
    Dataset,
    DatasetVersion,
    ModelEvaluation,
    ModelExplanation,
    Prediction,
    PredictionBatch,
    Report,
    TrainedModel,
    TrainingJob,
    User,
)
from ...schemas.schemas import LocalExplainRequest, ModelUpdateRequest
from ...services import explainability
from ...services.audit import audit
from ...services.prediction import _coerce_rows, _predict_frame, _json_safe
from ...services.registry import load_model_bundle
from ...services.storage import get_storage
from .helpers import model_to_dict, paginate

router = APIRouter(prefix="/models", tags=["models"])


def _owned_model(db: Session, user: User, model_id: str) -> TrainedModel:
    row = (
        db.query(TrainedModel)
        .filter(TrainedModel.id == model_id, TrainedModel.user_id == user.id, TrainedModel.deleted_at.is_(None))
        .first()
    )
    if row is None:
        raise AppError("NOT_FOUND", "Model not found.", 404)
    return row


def _job_context(db: Session, model: TrainedModel) -> tuple[TrainingJob | None, str | None]:
    job = db.get(TrainingJob, model.job_id)
    dataset_name = None
    if job is not None:
        version = db.get(DatasetVersion, job.dataset_version_id)
        dataset = db.get(Dataset, version.dataset_id) if version else None
        dataset_name = dataset.name if dataset else None
    return job, dataset_name


@router.get("")
def list_models(
    limit: int = Query(20, ge=1, le=100),
    cursor: Optional[str] = None,
    task_type: Optional[str] = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(TrainedModel).filter(TrainedModel.user_id == user.id, TrainedModel.deleted_at.is_(None))
    if task_type:
        query = query.filter(TrainedModel.task_type == task_type)
    rows, next_cursor = paginate(query, TrainedModel, cursor, limit)
    items = []
    for model in rows:
        job, dataset_name = _job_context(db, model)
        items.append(model_to_dict(model, job=job, dataset_name=dataset_name))
    return {"items": items, "next_cursor": next_cursor}


@router.get("/{model_id}")
def get_model(model_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    model = _owned_model(db, user, model_id)
    job, dataset_name = _job_context(db, model)
    result = (job.result_json if job else None) or {}
    explanation_row = (
        db.query(ModelExplanation)
        .filter(ModelExplanation.model_id == model.id, ModelExplanation.kind == "global")
        .order_by(ModelExplanation.created_at.desc())
        .first()
    )
    data = model_to_dict(model, job=job, dataset_name=dataset_name)
    data["input_schema"] = model.input_schema_json or {}
    data["pipeline_config"] = model.pipeline_config_json or {}
    data["explanation_global"] = explanation_row.data_json if explanation_row else None
    data["evaluation"] = {
        "validation": result.get("validation") or {},
        "test": result.get("test") or {},
        "comparison": result.get("comparison") or [],
        "fairness": result.get("fairness") or {},
        "warnings": result.get("warnings") or [],
        "split": result.get("split") or (job.split_spec_json if job else {}),
        "reproducibility": result.get("reproducibility") or {},
        "sufficiency": result.get("sufficiency") or {},
    }
    return {"model": data}


@router.patch("/{model_id}")
def update_model(model_id: str, payload: ModelUpdateRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    model = _owned_model(db, user, model_id)
    if payload.name is not None:
        model.name = payload.name.strip()
    if payload.notes is not None:
        model.notes = payload.notes
    db.commit()
    audit(db, "model.updated", actor_user_id=user.id, resource_type="model", resource_id=model.id, commit=True)
    job, dataset_name = _job_context(db, model)
    return {"model": model_to_dict(model, job=job, dataset_name=dataset_name)}


@router.delete("/{model_id}", status_code=204)
def delete_model(model_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    model = _owned_model(db, user, model_id)
    storage = get_storage()
    keys = [model.artifact_storage_key]
    for b in db.query(PredictionBatch).filter(PredictionBatch.model_id == model.id).all():
        keys += [k for k in (b.input_storage_key, b.output_storage_key) if k]
    for r in db.query(Report).filter(Report.model_id == model.id).all():
        if r.storage_key:
            keys.append(r.storage_key)
    db.query(Report).filter(Report.model_id == model.id).delete(synchronize_session=False)
    db.query(ModelExplanation).filter(ModelExplanation.model_id == model.id).delete(synchronize_session=False)
    db.query(Prediction).filter(Prediction.model_id == model.id).delete(synchronize_session=False)
    db.query(PredictionBatch).filter(PredictionBatch.model_id == model.id).delete(synchronize_session=False)
    db.delete(model)
    audit(db, "model.deleted", actor_user_id=user.id, resource_type="model", resource_id=model_id)
    db.commit()
    for key in keys:
        storage.delete(key)
    return Response(status_code=204)


@router.get("/{model_id}/schema")
def model_schema(model_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    model = _owned_model(db, user, model_id)
    return {"model_id": model.id, "task_type": model.task_type, "input_schema": model.input_schema_json or {}}


@router.get("/{model_id}/evaluation")
def model_evaluation(model_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    model = _owned_model(db, user, model_id)
    job, _ = _job_context(db, model)
    result = (job.result_json if job else None) or {}
    rows = (
        db.query(ModelEvaluation).filter(ModelEvaluation.candidate_id == model.candidate_id).order_by(ModelEvaluation.metric_name.asc()).all()
        if model.candidate_id
        else []
    )
    by_split: dict[str, list[dict[str, Any]]] = {"cv": [], "validation": [], "test": []}
    for ev in rows:
        by_split.setdefault(ev.split_name, []).append(
            {"metric": ev.metric_name, "value": ev.metric_value, "ci_low": ev.metric_ci_low, "ci_high": ev.metric_ci_high, "extra": ev.extra_json}
        )
    return {
        "model_id": model.id,
        "task_type": model.task_type,
        "target_column": model.target_column,
        "primary_metric": result.get("primary_metric") or (job.principal_metric if job else None),
        "primary_reason": result.get("primary_reason"),
        "metrics": by_split,
        "validation_details": (result.get("validation") or {}).get("details") or {},
        "test_details": (result.get("test") or {}).get("details") or {},
        "validation_rows": (result.get("validation") or {}).get("rows"),
        "test_rows": (result.get("test") or {}).get("rows"),
        "split_labels": {
            "cv": "Cross-validation (training folds)",
            "validation": "Validation (used for model selection and tuning)",
            "test": "Test (held out, evaluated once)",
        },
        "baseline_comparison": model.baseline_comparison_json or {},
        "calibration": model.calibration_json or {},
        "interval_method": model.interval_method_json or {},
        "fairness": result.get("fairness") or {},
        "warnings": result.get("warnings") or [],
        "comparison": result.get("comparison") or [],
        "split": result.get("split") or (job.split_spec_json if job else {}),
    }


@router.get("/{model_id}/explain")
def model_global_explanation(model_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    model = _owned_model(db, user, model_id)
    row = (
        db.query(ModelExplanation)
        .filter(ModelExplanation.model_id == model.id, ModelExplanation.kind == "global")
        .order_by(ModelExplanation.created_at.desc())
        .first()
    )
    if row is not None:
        return {"model_id": model.id, "explanation": row.data_json}
    storage = get_storage()
    bundle = load_model_bundle(model, storage)
    explanation = explainability.compute_global_explanation(bundle)
    row = ModelExplanation(model_id=model.id, kind="global", method=str(explanation.get("method", "unknown")), data_json=explanation)
    db.add(row)
    db.commit()
    return {"model_id": model.id, "explanation": explanation}


@router.post("/{model_id}/explain/local")
def model_local_explanation(model_id: str, payload: LocalExplainRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    model = _owned_model(db, user, model_id)
    storage = get_storage()
    bundle = load_model_bundle(model, storage)
    input_schema = bundle["input_schema"]
    feature_names = [f["name"] for f in input_schema.get("features", [])]
    X, _warnings, errors = _coerce_rows([payload.input], input_schema)
    if errors and errors[0]:
        raise AppError("VALIDATION_ERROR", "Input validation failed.", 422, details={"errors": errors[0]})
    frame = _predict_frame(bundle, X)
    task_type = bundle["task_type"]
    pred_idx = None
    prediction_value: Any = None
    if task_type == "classification":
        prediction_value = frame["predictions"][0]
        classes = bundle.get("classes") or []
        try:
            pred_idx = classes.index(prediction_value)
        except ValueError:
            pred_idx = None
    else:
        prediction_value = frame["predictions"][0]
    local = explainability.explain_local(bundle, X, pred_idx)
    clean_input = {name: _json_safe(payload.input.get(name)) for name in feature_names if name in payload.input}
    row = ModelExplanation(
        model_id=model.id,
        kind="sample",
        method=str(local.get("method", "unknown")),
        data_json={"input": clean_input, "prediction": prediction_value, "explanation": local},
    )
    db.add(row)
    db.flush()
    audit(
        db,
        "model.local_explanation",
        actor_user_id=user.id,
        resource_type="model",
        resource_id=model.id,
        metadata={"method": local.get("method"), "explanation_id": row.id},
    )
    db.commit()
    return {
        "model_id": model.id,
        "task_type": task_type,
        "prediction": prediction_value,
        "model_estimated_probability": frame["probabilities"][0] if task_type == "classification" else None,
        "probabilities": frame["all_probabilities"][0] if task_type == "classification" else None,
        "local_explanation": local,
        "explanation_id": row.id,
    }
