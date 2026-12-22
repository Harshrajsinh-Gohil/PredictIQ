"""Analytics route: chart data assembled from stored job and model results only."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ...core.deps import get_current_user
from ...core.errors import AppError
from ...database import get_db
from ...models.orm import ModelExplanation, TrainedModel, TrainingJob, User
from .helpers import job_to_dict, load_job_candidates, model_to_dict
from .models import _job_context

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/{entity_id}")
def analytics(entity_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    model = (
        db.query(TrainedModel)
        .filter(TrainedModel.id == entity_id, TrainedModel.user_id == user.id, TrainedModel.deleted_at.is_(None))
        .first()
    )
    if model is not None:
        job, dataset_name = _job_context(db, model)
        result = (job.result_json if job else None) or {}
        explanation = (
            db.query(ModelExplanation)
            .filter(ModelExplanation.model_id == model.id, ModelExplanation.kind == "global")
            .order_by(ModelExplanation.created_at.desc())
            .first()
        )
        test = result.get("test") or {}
        validation = result.get("validation") or {}
        return {
            "kind": "model",
            "model": model_to_dict(model, job=job, dataset_name=dataset_name),
            "primary_metric": result.get("primary_metric") or (job.principal_metric if job else None),
            "primary_reason": result.get("primary_reason"),
            "comparison": result.get("comparison") or [],
            "baseline_comparison": model.baseline_comparison_json or {},
            "test": {
                "metrics": test.get("metrics") or {},
                "details": test.get("details") or {},
                "rows": test.get("rows"),
                "primary_ci": test.get("primary_ci"),
                "split": test.get("split"),
            },
            "validation": {
                "metrics": validation.get("metrics") or {},
                "details": validation.get("details") or {},
                "rows": validation.get("rows"),
                "split": validation.get("split"),
            },
            "feature_importance": (explanation.data_json if explanation else None) or {"method": "unavailable", "features": []},
            "fairness": result.get("fairness") or {},
            "warnings": result.get("warnings") or [],
            "split": result.get("split") or (job.split_spec_json if job else {}),
            "calibration": model.calibration_json or {},
            "interval_method": model.interval_method_json or {},
        }
    job = db.get(TrainingJob, entity_id)
    if job is not None and job.user_id == user.id:
        from .training import _dataset_name_for_job

        return {
            "kind": "job",
            "job": job_to_dict(job, dataset_name=_dataset_name_for_job(db, job), include_result=True, candidates=load_job_candidates(db, job)),
        }
    raise AppError("NOT_FOUND", "No model or training job found for this ID.", 404)
