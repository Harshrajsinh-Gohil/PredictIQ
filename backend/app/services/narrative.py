"""Generative AI assistant and narrative summaries (blueprint section 6.12).

Default = deterministic templates filled from stored structured results.
Optional = an OpenAI-compatible LLM rephrases ONLY from a structured JSON of
stored facts. Every number in LLM output is validated against those facts;
on any mismatch or error the deterministic template is used instead.
Raw uploaded datasets are never sent to an LLM.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx
from sqlalchemy.orm import Session

from ..config import get_settings
from ..core.errors import AppError
from ..models.orm import (
    Dataset,
    DatasetProfile,
    DatasetVersion,
    ModelCandidate,
    ModelExplanation,
    ModelEvaluation,
    Prediction,
    PredictionBatch,
    TrainedModel,
    TrainingJob,
    User,
)

logger = logging.getLogger("predictiq.narrative")

DISCLAIMER = (
    "Predictions are estimates, not guarantees. Explanations describe model associations, not real-world causes. "
    "PredictIQ does not provide medical, legal, financial or investment advice."
)

METRIC_GLOSSARY: dict[str, str] = {
    "accuracy": "Accuracy is the share of all predictions that were correct. It can hide poor performance on small classes.",
    "balanced_accuracy": "Balanced accuracy averages recall across classes, so each class counts equally.",
    "precision_macro": "Macro precision is the average precision across classes: of the items predicted as a class, how many were right.",
    "precision_weighted": "Weighted precision is precision averaged by class frequency.",
    "recall_macro": "Macro recall is the average recall across classes: of the items that truly belong to a class, how many were found.",
    "recall_weighted": "Weighted recall is recall averaged by class frequency.",
    "f1_macro": "F1-macro is the harmonic mean of precision and recall, averaged equally across classes. It is preferred for imbalanced data.",
    "f1_weighted": "Weighted F1 is F1 averaged by class frequency.",
    "roc_auc": "ROC-AUC is the chance that a randomly chosen positive example gets a higher score than a randomly chosen negative one. 0.5 is random guessing, 1.0 is perfect ranking.",
    "pr_auc": "PR-AUC (average precision) focuses on how well the model finds the positive class when it is rare.",
    "log_loss": "Log loss measures how far the estimated probabilities are from the true outcomes. Lower is better.",
    "brier": "Brier score measures the average squared error of estimated probabilities. Lower is better.",
    "mae": "MAE (mean absolute error) is the average size of the prediction error in target units.",
    "mse": "MSE (mean squared error) is the average squared prediction error. Large errors count more.",
    "rmse": "RMSE (root mean squared error) is in target units and penalises large errors more than MAE.",
    "r2": "R² is the share of the target's variation explained by the model. 0 is no better than predicting the mean; 1 is perfect.",
    "medae": "Median absolute error is the typical size of the prediction error, ignoring extreme misses.",
    "mape": "MAPE is the average percentage error; it is only shown when the target has no zeros.",
}

METRIC_LABELS: dict[str, str] = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "precision_macro": "Precision (macro)",
    "precision_weighted": "Precision (weighted)",
    "recall_macro": "Recall (macro)",
    "recall_weighted": "Recall (weighted)",
    "f1_macro": "F1 (macro)",
    "f1_weighted": "F1 (weighted)",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "log_loss": "Log loss",
    "brier": "Brier score",
    "mae": "MAE",
    "mse": "MSE",
    "rmse": "RMSE",
    "r2": "R²",
    "medae": "Median absolute error",
    "mape": "MAPE",
}

LOWER_IS_BETTER = {"log_loss", "brier", "mae", "mse", "rmse", "medae", "mape"}


def metric_label(name: str) -> str:
    return METRIC_LABELS.get(name, name.replace("_", " ").title())


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{f:.{digits}f}"


def _fmt_pct(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return str(value)


# --------------------------------------------------------------------------- #
# Facts builders (only the current user's stored data)
# --------------------------------------------------------------------------- #
def _owned_model(db: Session, user: User, model_id: str) -> TrainedModel:
    row = (
        db.query(TrainedModel)
        .filter(TrainedModel.id == model_id, TrainedModel.user_id == user.id, TrainedModel.deleted_at.is_(None))
        .first()
    )
    if row is None:
        raise AppError("NOT_FOUND", "Model not found.", 404)
    return row


def _owned_dataset(db: Session, user: User, dataset_id: str) -> Dataset:
    row = db.query(Dataset).filter(Dataset.id == dataset_id, Dataset.user_id == user.id, Dataset.deleted_at.is_(None)).first()
    if row is None:
        raise AppError("NOT_FOUND", "Dataset not found.", 404)
    return row


def _latest_global_explanation(db: Session, model_id: str) -> dict[str, Any] | None:
    row = (
        db.query(ModelExplanation)
        .filter(ModelExplanation.model_id == model_id, ModelExplanation.kind == "global")
        .order_by(ModelExplanation.created_at.desc())
        .first()
    )
    return row.data_json if row else None


def build_model_facts(db: Session, user: User, model_id: str) -> dict[str, Any]:
    model = _owned_model(db, user, model_id)
    job = db.get(TrainingJob, model.job_id)
    result = (job.result_json if job else None) or {}
    version = db.get(DatasetVersion, job.dataset_version_id) if job else None
    dataset = db.get(Dataset, version.dataset_id) if version else None
    profile_row = db.query(DatasetProfile).filter(DatasetProfile.dataset_version_id == version.id).first() if version else None
    profile = (profile_row.profile_json if profile_row else {}) or {}
    overview = profile.get("overview", {})
    quality = profile.get("quality", {}) or {}

    explanation = _latest_global_explanation(db, model.id) or {}
    top_features = (explanation.get("features") or [])[:8]
    comparison = result.get("comparison") or []
    validation = result.get("validation") or {}
    test = result.get("test") or {}
    baseline = model.baseline_comparison_json or {}
    calibration = model.calibration_json or {}
    interval = model.interval_method_json or {}

    predictions_count = int(db.query(Prediction).filter(Prediction.user_id == user.id, Prediction.model_id == model.id).count())
    batches_count = int(db.query(PredictionBatch).filter(PredictionBatch.user_id == user.id, PredictionBatch.model_id == model.id).count())
    recent = (
        db.query(Prediction)
        .filter(Prediction.user_id == user.id, Prediction.model_id == model.id)
        .order_by(Prediction.created_at.desc())
        .limit(5)
        .all()
    )
    recent_out = []
    for p in recent:
        out = p.output_json or {}
        recent_out.append(
            {
                "prediction_id": p.id,
                "created_at": p.created_at.isoformat() + "Z" if p.created_at else None,
                "prediction": out.get("prediction"),
                "model_estimated_probability": out.get("model_estimated_probability"),
                "probabilities": out.get("probabilities"),
                "prediction_interval": out.get("prediction_interval"),
                "warnings": out.get("warnings") or [],
            }
        )
    # Latest prediction + local explanation (computed from the signed model artifact).
    latest_prediction = None
    if recent:
        latest = recent[0]
        out = latest.output_json or {}
        latest_prediction = {
            "prediction_id": latest.id,
            "created_at": latest.created_at.isoformat() + "Z" if latest.created_at else None,
            "input": latest.input_json or {},
            "output": {k: out.get(k) for k in ("prediction", "model_estimated_probability", "probabilities", "prediction_interval", "warnings") if k in out},
        }
        try:
            from .explainability import explain_local
            from .prediction import _coerce_rows, _predict_frame
            from .registry import load_model_bundle
            from .storage import get_storage

            bundle = load_model_bundle(model, get_storage())
            X, _w, errs = _coerce_rows([latest.input_json or {}], bundle["input_schema"])
            if errs and errs[0]:
                raise ValueError("Input no longer matches the model schema.")
            frame = _predict_frame(bundle, X)
            pred_idx = None
            if bundle["task_type"] == "classification":
                classes = bundle.get("classes") or []
                try:
                    pred_idx = classes.index(frame["predictions"][0])
                except ValueError:
                    pred_idx = None
            local = explain_local(bundle, X, pred_idx)
            latest_prediction["local_explanation"] = {
                "method": local.get("method"),
                "method_label": local.get("method_label"),
                "base_value": local.get("base_value"),
                "contributions": (local.get("contributions") or [])[:8],
                "caution": local.get("caution"),
            }
        except Exception as exc:
            logger.info("Local explanation for latest prediction unavailable: %s", exc)
            latest_prediction["local_explanation"] = None

    warnings = list(result.get("warnings") or [])
    limitations: list[str] = []
    if job and job.split_spec_json:
        split = job.split_spec_json
        limitations.append(
            f"Metrics come from a single split: {split.get('train_rows')} training rows, {split.get('validation_rows')} validation rows and {split.get('test_rows')} held-out test rows. Small test sets give uncertain estimates."
        )
    limitations.append("The model learns statistical associations in the uploaded data. It does not establish causes.")
    limitations.append("Performance can drop if future data differs from the training data. Batch predictions include a drift summary.")
    if calibration.get("status") == "calibrated":
        limitations.append(
            f"Classification probabilities were calibrated on validation data with the {calibration.get('method')} method. They are model-estimated probabilities, not certainty."
        )
    elif model.task_type == "classification":
        limitations.append("Probabilities were not calibrated for this model. They are model-estimated, not certainty.")
    if interval.get("method") == "split_conformal_absolute_residual":
        limitations.append(
            f"Regression prediction intervals have a nominal coverage of {_fmt_pct(interval.get('nominal_coverage'), 0)}. Empirical coverage on the test set was {_fmt_pct(interval.get('test_empirical_coverage'), 1)}. A prediction interval describes an individual value, not accuracy of the model."
        )
    if (result.get("fairness") or {}).get("columns"):
        limitations.append(
            "Fairness checks show per-group metrics on the test set. Fairness depends on context; a missing disparity flag is not proof of fairness."
        )
    if baseline.get("reliable") is False:
        limitations.append("The model was not shown to beat the baseline reliably.")

    facts: dict[str, Any] = {
        "model": {
            "id": model.id,
            "name": model.name,
            "version_no": model.version_no,
            "algorithm": model.algorithm,
            "selected_display_name": result.get("selected_display_name") or model.algorithm,
            "task_type": model.task_type,
            "target_column": model.target_column,
            "target_display_name": (model.input_schema_json or {}).get("target", {}).get("name", model.target_column),
            "created_at": model.created_at.isoformat() + "Z" if model.created_at else None,
            "primary_metric": result.get("primary_metric") or job.principal_metric if job else None,
            "primary_reason": result.get("primary_reason"),
            "calibration": calibration,
            "interval_method": interval,
            "baseline_comparison": baseline,
            "recommended": bool(model.recommended),
        },
        "dataset": {
            "id": dataset.id if dataset else None,
            "name": dataset.name if dataset else None,
            "version_no": version.version_no if version else None,
            "content_sha256": version.content_sha256 if version else None,
            "rows": overview.get("rows"),
            "columns": overview.get("columns"),
            "duplicate_rows": overview.get("duplicate_rows"),
            "missing_pct": overview.get("missing_pct"),
            "quality_score": quality.get("score"),
            "quality_grade": quality.get("grade"),
            "quality_items": quality.get("items", []),
            "sensitive_columns": profile.get("sensitive_columns", []),
            "class_balance": profile.get("class_balance", {}),
        },
        "training": {
            "job_id": job.id if job else None,
            "preset": job.preset if job else None,
            "seed": job.seed if job else None,
            "split": job.split_spec_json if job else None,
            "rows_used": (result.get("sufficiency") or {}).get("usable_rows"),
            "features_used": len((model.input_schema_json or {}).get("features", [])),
            "feature_columns": [f["name"] for f in (model.input_schema_json or {}).get("features", [])],
            "preprocessing": (model.pipeline_config_json or {}).get("preprocessing"),
            "best_params": (model.pipeline_config_json or {}).get("best_params"),
            "duration_seconds": result.get("duration_seconds"),
            "reproducibility": result.get("reproducibility"),
        },
        "comparison": comparison,
        "validation": {"metrics": validation.get("metrics", {}), "rows": validation.get("rows"), "split": validation.get("split")},
        "test": {
            "metrics": test.get("metrics", {}),
            "primary": test.get("primary"),
            "primary_value": test.get("primary_value"),
            "primary_ci": test.get("primary_ci"),
            "rows": test.get("rows"),
            "split": test.get("split"),
        },
        "explanation": {
            "method": explanation.get("method"),
            "method_label": explanation.get("method_label"),
            "sample_size": explanation.get("sample_size"),
            "features": top_features,
            "caution": explanation.get("caution"),
        }
        if explanation
        else None,
        "warnings": warnings,
        "fairness": result.get("fairness") or {},
        "predictions": {"count": predictions_count, "batches": batches_count, "recent": recent_out},
        "latest_prediction": latest_prediction,
        "limitations": limitations,
    }
    return facts


def build_dataset_facts(db: Session, user: User, dataset_id: str) -> dict[str, Any]:
    dataset = _owned_dataset(db, user, dataset_id)
    version = db.get(DatasetVersion, dataset.current_version_id) if dataset.current_version_id else None
    if version is None:
        versions = db.query(DatasetVersion).filter(DatasetVersion.dataset_id == dataset.id).order_by(DatasetVersion.version_no.desc()).all()
        version = versions[0] if versions else None
    if version is None:
        raise AppError("NOT_FOUND", "Dataset has no versions.", 404)
    profile_row = db.query(DatasetProfile).filter(DatasetProfile.dataset_version_id == version.id).first()
    profile = (profile_row.profile_json if profile_row else {}) or {}
    quality = profile.get("quality", {}) or {}
    overview = profile.get("overview", {})
    columns = []
    for col in profile.get("columns", []):
        columns.append(
            {
                "name": col.get("name"),
                "display_name": col.get("display_name"),
                "dtype": col.get("dtype"),
                "missing_pct": col.get("missing_pct"),
                "distinct_count": col.get("distinct_count"),
                "sensitive": bool(col.get("sensitive")),
                "sensitive_reasons": col.get("sensitive_reasons", []),
            }
        )
    return {
        "dataset": {
            "id": dataset.id,
            "name": dataset.name,
            "version_no": version.version_no,
            "content_sha256": version.content_sha256,
            "rows": overview.get("rows"),
            "columns": overview.get("columns"),
            "memory_bytes": overview.get("memory_bytes"),
            "size_bytes": overview.get("size_bytes"),
            "encoding": overview.get("encoding"),
            "delimiter": overview.get("delimiter"),
            "sheet_name": overview.get("sheet_name"),
            "duplicate_rows": overview.get("duplicate_rows"),
            "missing_cells": overview.get("missing_cells"),
            "missing_pct": overview.get("missing_pct"),
            "numeric_columns": overview.get("numeric_columns"),
            "categorical_columns": overview.get("categorical_columns"),
            "datetime_columns": overview.get("datetime_columns"),
            "formula_cells": overview.get("formula_cells"),
        },
        "quality": {"score": quality.get("score"), "grade": quality.get("grade"), "items": quality.get("items", [])},
        "columns": columns,
        "sensitive_columns": profile.get("sensitive_columns", []),
        "class_balance": profile.get("class_balance", {}),
        "transform_log": version.transform_log_json or [],
    }


# --------------------------------------------------------------------------- #
# Deterministic templates
# --------------------------------------------------------------------------- #
def _metrics_lines(metrics: dict[str, Any], limit: int | None = None) -> list[str]:
    lines = []
    items = list(metrics.items())
    if limit:
        items = items[:limit]
    for name, value in items:
        if value is None:
            continue
        lines.append(f"{metric_label(name)}: {_fmt(value)}")
    return lines


def template_model_summary(facts: dict[str, Any]) -> str:
    model = facts["model"]
    dataset = facts["dataset"]
    training = facts["training"]
    baseline = model.get("baseline_comparison") or {}
    test = facts.get("test") or {}
    validation = facts.get("validation") or {}
    primary = model.get("primary_metric") or "primary metric"
    lines: list[str] = []
    lines.append(f"Model: {model['name']} (version {model['version_no']}, {model.get('selected_display_name') or model['algorithm']}).")
    lines.append(f"Task: {model['task_type']} predicting '{model['target_column']}'.")
    if dataset.get("name"):
        lines.append(
            f"Dataset: {dataset['name']} (version {dataset.get('version_no')}), {_fmt(dataset.get('rows'), 0)} rows × {_fmt(dataset.get('columns'), 0)} columns, quality score {_fmt(dataset.get('quality_score'), 1)}/100 (grade {dataset.get('quality_grade') or 'n/a'})."
        )
    if training.get("rows_used") is not None:
        lines.append(
            f"Training setup: preset {training.get('preset')}, seed {training.get('seed')}, {_fmt(training.get('rows_used'), 0)} usable rows, {training.get('features_used')} features. Primary metric: {metric_label(primary)} — {model.get('primary_reason') or ''}"
        )
    if baseline:
        lines.append(
            f"Comparison against baseline: {baseline.get('baseline_display_name', baseline.get('baseline_algorithm'))} scored {_fmt(baseline.get('baseline_validation'))} vs {_fmt(baseline.get('model_validation'))} for {baseline.get('model_display_name', model['algorithm'])} on validation {metric_label(primary)} (improvement {_fmt(baseline.get('delta'))}, 95% CI {_fmt(baseline.get('ci_low'))} to {_fmt(baseline.get('ci_high'))}; cross-validation {_fmt(baseline.get('cv_mean'))} vs baseline {_fmt(baseline.get('baseline_cv_mean'))})."
        )
    if validation.get("metrics"):
        lines.append(f"Validation metrics ({validation.get('rows')} rows, used for model selection): " + "; ".join(_metrics_lines({primary: validation.get("metrics", {}).get(primary), **{k: v for k, v in validation.get("metrics", {}).items() if k != primary}})) + ".")
    if test.get("metrics"):
        ci = test.get("primary_ci") or [None, None]
        lines.append(
            f"Test metrics ({test.get('rows')} rows, held out and evaluated once): " + "; ".join(_metrics_lines(test.get("metrics", {}))) + f". {metric_label(primary)} 95% CI: {_fmt(ci[0])} to {_fmt(ci[1])}."
        )
    explanation = facts.get("explanation")
    if explanation and explanation.get("features"):
        top = ", ".join(f"{f['display_name']} ({_fmt(f['share_pct'], 1)}%)" for f in explanation["features"][:5])
        lines.append(f"Top features by model importance ({explanation.get('method_label')}): {top}. {explanation.get('caution') or ''}")
    warnings = facts.get("warnings") or []
    if warnings:
        lines.append("Warnings: " + " ".join(warnings))
    lines.append("Limitations: " + " ".join(facts.get("limitations") or []))
    lines.append(DISCLAIMER)
    return "\n\n".join(lines)


def template_dataset_summary(facts: dict[str, Any]) -> str:
    ds = facts["dataset"]
    parts = [
        f"Dataset '{ds['name']}' (version {ds.get('version_no')}) has {_fmt(ds.get('rows'), 0)} rows and {_fmt(ds.get('columns'), 0)} columns.",
        f"Data quality score: {_fmt(facts['quality'].get('score'), 1)}/100 (grade {facts['quality'].get('grade') or 'n/a'}).",
    ]
    items = facts["quality"].get("items") or []
    if items:
        parts.append("Quality checks: " + " ".join(f"{i['check']}: {i['detail']}" for i in items))
    if facts.get("sensitive_columns"):
        parts.append(
            "Potentially sensitive columns (excluded from training by default): "
            + ", ".join(f"{c['display_name']} ({'; '.join(c['reasons'])})" for c in facts["sensitive_columns"])
            + "."
        )
    if facts.get("transform_log"):
        parts.append(f"{len(facts['transform_log'])} cleaning action(s) have been applied in this version.")
    parts.append("The system only suggests a task and target. You confirm them before training.")
    return " ".join(parts)


def _comparison_lines(facts: dict[str, Any]) -> str:
    primary = facts["model"].get("primary_metric") or "primary"
    rows = [r for r in facts.get("comparison") or [] if r.get("status") == "succeeded" and r.get("validation_primary") is not None]
    if not rows:
        return "No candidate model completed successfully for this training job."
    rows_sorted = sorted(rows, key=lambda r: -(r.get("validation_primary") or 0))
    parts = [f"Validation {metric_label(primary)} for each completed candidate:"]
    for r in rows_sorted:
        tag = "baseline" if r.get("is_baseline") else "candidate"
        selected = " [selected]" if r.get("is_selected") else ""
        parts.append(
            f"{r.get('display_name')} ({tag}){selected}: validation {_fmt(r.get('validation_primary'))}, cross-validation {_fmt(r.get('cv_primary_mean'))} ± {_fmt(r.get('cv_primary_std'))}, improvement over best baseline {_fmt(r.get('delta_vs_baseline'))}."
        )
    baseline = facts["model"].get("baseline_comparison") or {}
    if baseline:
        parts.append(f"Selection rule: {baseline.get('rule')}")
        if baseline.get("reliable"):
            parts.append("The improvement over the baseline was judged reliable.")
        else:
            parts.append("The improvement was not judged reliable.")
    parts.append(f"Higher {metric_label(primary)} is better." if primary not in LOWER_IS_BETTER else f"Lower {metric_label(primary)} is better.")
    return " ".join(parts)


def _metric_answer(facts: dict[str, Any]) -> str:
    primary = facts["model"].get("primary_metric") or ""
    test = facts.get("test") or {}
    validation = facts.get("validation") or {}
    parts = []
    if primary:
        parts.append(f"The primary metric for this job is {metric_label(primary)}. {METRIC_GLOSSARY.get(primary, '')}".strip())
        parts.append(f"Why it was chosen: {facts['model'].get('primary_reason') or 'not recorded'}.")
    if test.get("metrics"):
        ci = test.get("primary_ci") or [None, None]
        parts.append(
            f"On the held-out test set ({test.get('rows')} rows): " + "; ".join(_metrics_lines(test["metrics"])) + f". 95% CI for {metric_label(primary)}: {_fmt(ci[0])} to {_fmt(ci[1])}."
        )
    if validation.get("metrics"):
        first_metrics = dict(list(validation["metrics"].items())[:4])
        parts.append(f"On the validation set ({validation.get('rows')} rows): " + "; ".join(_metrics_lines(first_metrics)) + ".")
    extra = []
    for name in ("f1_macro", "roc_auc", "rmse", "mae", "r2", "brier"):
        if test.get("metrics", {}).get(name) is not None and name != primary:
            extra.append(f"{METRIC_GLOSSARY.get(name, '')}")
    if extra:
        parts.append(" ".join(dict.fromkeys(extra)))
    return " ".join(parts)


def answer_with_template(facts: dict[str, Any], question: str) -> dict[str, Any]:
    q = (question or "").lower().strip()
    model = facts.get("model") or {}
    is_model_facts = bool(model)

    def contains(*words: str) -> bool:
        return any(w in q for w in words)

    if not is_model_facts and facts.get("dataset"):
        return {"intent": "dataset_quality", "answer": template_dataset_summary(facts), "method": "template", "ai_assisted": False}

    if contains("why", "predict this", "explain the prediction", "explain my prediction", "contribution", "influence"):
        latest = facts.get("latest_prediction")
        if not latest:
            return {
                "intent": "prediction_explanation",
                "answer": "There is no stored prediction for this model yet. Run a prediction in the Prediction Center first, then ask again. In general, the model combines the input features with the weights learned during training; the global feature importance shows which inputs matter most overall.",
                "method": "template",
                "ai_assisted": False,
            }
        out = latest.get("output") or {}
        parts = [f"The most recent stored prediction for this model is {out.get('prediction')}."]
        if out.get("model_estimated_probability") is not None:
            parts.append(f"The model-estimated probability for that class is {_fmt(out.get('model_estimated_probability'))}. This is an estimate, not certainty.")
        if out.get("probabilities"):
            parts.append("All class probabilities: " + ", ".join(f"{k}: {_fmt(v)}" for k, v in out["probabilities"].items()) + ".")
        if out.get("prediction_interval"):
            parts.append(f"Prediction interval: {_fmt(out['prediction_interval'][0])} to {_fmt(out['prediction_interval'][1])}.")
        local = latest.get("local_explanation")
        if local and local.get("contributions"):
            parts.append(f"Local feature contributions ({local.get('method_label')}, relative to a baseline value of {_fmt(local.get('base_value'))}):")
            for c in local["contributions"][:6]:
                direction = "pushes the prediction up" if c.get("direction") == "positive" else "pushes the prediction down"
                parts.append(f"- {c.get('display_name')} = {c.get('value')} ({direction}, contribution {_fmt(c.get('contribution'))}).")
            parts.append(local.get("caution") or "Feature attributions describe the model, not real-world causes.")
        else:
            top = (facts.get("explanation") or {}).get("features") or []
            if top:
                parts.append("A local explanation was not available for this prediction. The most important features overall for this model are: " + ", ".join(f"{f['display_name']} ({_fmt(f['share_pct'], 1)}%)" for f in top[:5]) + ".")
        if out.get("warnings"):
            parts.append("Warnings for this prediction: " + " ".join(w.get("message", "") for w in out["warnings"]))
        return {"intent": "prediction_explanation", "answer": " ".join(parts), "method": "template", "ai_assisted": False}

    if contains("which model", "compare", "better", "best model", "comparison"):
        return {"intent": "model_comparison", "answer": _comparison_lines(facts), "method": "template", "ai_assisted": False}

    if contains("metric", "performance", "accuracy", "score", "rmse", "mae", "r2", "r²", "f1", "auc", "precision", "recall", "brier"):
        return {"intent": "metrics", "answer": _metric_answer(facts), "method": "template", "ai_assisted": False}

    if contains("feature", "important", "importance", "shap"):
        explanation = facts.get("explanation")
        if not explanation or not explanation.get("features"):
            return {"intent": "feature_importance", "answer": "No stored explanation is available for this model.", "method": "template", "ai_assisted": False}
        parts = [f"Feature importance ({explanation.get('method_label')}, computed on a sample of {explanation.get('sample_size')} rows from the stored model):"]
        for f in explanation["features"][:8]:
            parts.append(f"- {f['display_name']}: {_fmt(f['share_pct'], 1)}% of total importance (value {_fmt(f['importance'])}).")
        parts.append(explanation.get("caution") or "Explanations describe model associations, not real-world causes.")
        return {"intent": "feature_importance", "answer": " ".join(parts), "method": "template", "ai_assisted": False}

    if contains("dataset", "quality", "missing", "duplicate", "sensitive", "clean"):
        ds = facts["dataset"]
        parts = [
            f"Dataset '{ds.get('name')}' (version {ds.get('version_no')}) has {_fmt(ds.get('rows'), 0)} rows and {_fmt(ds.get('columns'), 0)} columns. Quality score: {_fmt(ds.get('quality_score'), 1)}/100 (grade {ds.get('quality_grade') or 'n/a'})."
        ]
        items = ds.get("quality_items") or []
        if items:
            parts.append("Quality checks: " + " ".join(f"{i['check']}: {i['detail']}" for i in items))
        if ds.get("sensitive_columns"):
            parts.append(
                "Potentially sensitive columns (excluded from training by default): "
                + ", ".join(f"{c['display_name']} ({'; '.join(c['reasons'])})" for c in ds["sensitive_columns"])
                + "."
            )
        return {"intent": "dataset_quality", "answer": " ".join(parts), "method": "template", "ai_assisted": False}

    if contains("limit", "uncertain", "reliable", "trust", "caveat", "interval", "calibrat", "warning"):
        calibration = model.get("calibration") or {}
        interval = model.get("interval_method") or {}
        parts = ["Limitations and uncertainty:"]
        parts.extend(f"- {l}" for l in facts.get("limitations") or [])
        if calibration:
            parts.append(f"Calibration status: {calibration.get('status')} {('(' + str(calibration.get('method')) + ')') if calibration.get('method') else ''}. {calibration.get('note') or ''}")
        if interval:
            parts.append(
                f"Prediction interval method: {interval.get('method')}, nominal coverage {_fmt_pct(interval.get('nominal_coverage'), 0)}, empirical coverage on test {_fmt_pct(interval.get('test_empirical_coverage'), 1)}."
            )
        return {"intent": "limitations", "answer": " ".join(parts), "method": "template", "ai_assisted": False}

    if contains("next step", "improve", "better", "advice", "recommend"):
        steps = [
            "Review the warnings and quality checks for this dataset.",
            "Add more rows, especially for minority classes or rare target ranges.",
            "Check for target leakage: remove columns that are only known after the outcome.",
            "Compare against a newer training run with the Balanced or Thorough preset.",
            "For production use, monitor drift on new batches before trusting predictions.",
        ]
        if model.get("baseline_comparison", {}).get("reliable") is False:
            steps.insert(0, "The model did not beat the baseline reliably; treat its predictions with caution and improve the data first.")
        if (facts.get("dataset") or {}).get("quality_score") is not None and float(facts["dataset"]["quality_score"]) < 80:
            steps.insert(0, "Fix the data-quality issues listed for this dataset before retraining.")
        return {"intent": "next_steps", "answer": "Suggested next steps: " + " ".join(f"{i + 1}. {s}" for i, s in enumerate(steps)), "method": "template", "ai_assisted": False}

    if contains("summary", "summarize", "overview", "executive"):
        return {"intent": "summary", "answer": template_model_summary(facts), "method": "template", "ai_assisted": False}

    return {
        "intent": "general",
        "answer": template_model_summary(facts),
        "method": "template",
        "ai_assisted": False,
    }


# --------------------------------------------------------------------------- #
# Optional LLM (provider-independent, structured facts only, number guard)
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = (
    "You are the PredictIQ assistant. You explain stored machine-learning results in simple, plain language. "
    "RULES: Use ONLY the numbers in the provided facts JSON. Never invent, estimate, or round numbers beyond what the facts show. "
    "Never present correlation as causation. Never claim guaranteed accuracy. Never call probabilities certainty. "
    "If the facts do not contain the answer, say that the stored results do not include it. "
    "Keep the answer under 200 words. Do not output raw dataset rows."
)


def _numbers_in_text(text: str) -> list[str]:
    cleaned = text.replace(",", "")
    return re.findall(r"-?\d+(?:\.\d+)?", cleaned)


def _facts_numbers(facts: Any) -> list[float]:
    numbers: list[float] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, (int, float)):
            f = float(obj)
            numbers.append(f)
            if 0.0 <= f <= 1.0:
                numbers.append(round(f * 100.0, 4))
            return
        if isinstance(obj, str):
            for token in _numbers_in_text(obj):
                try:
                    numbers.append(float(token))
                except ValueError:
                    pass
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(k)
                walk(v)
            return
        if isinstance(obj, (list, tuple)):
            for item in obj:
                walk(item)

    walk(facts)
    return numbers


def validate_llm_numbers(text: str, facts: dict[str, Any]) -> tuple[bool, list[str]]:
    allowed = _facts_numbers(facts)
    bad: list[str] = []
    for token in _numbers_in_text(text):
        try:
            value = float(token)
        except ValueError:
            continue
        if not any(abs(value - a) <= max(0.0051, abs(a) * 0.002) for a in allowed):
            bad.append(token)
    return len(bad) == 0, bad


def _strip_facts_for_llm(facts: dict[str, Any]) -> dict[str, Any]:
    """Facts contain only aggregates (no raw rows). Keep a bounded copy."""
    return facts


def llm_generate(question: str, facts: dict[str, Any]) -> tuple[str | None, str | None]:
    """Return (text, error). Never raises."""
    settings = get_settings()
    if not settings.llm_configured:
        return None, "LLM is not configured."
    payload_facts = json.dumps(_strip_facts_for_llm(facts), ensure_ascii=False, default=str)
    if len(payload_facts) > 60_000:
        payload_facts = payload_facts[:60_000]
    body = {
        "model": settings.llm_model,
        "temperature": 0.2,
        "max_tokens": 600,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps({"question": question, "facts": json.loads(payload_facts)}, ensure_ascii=False)},
        ],
    }
    try:
        resp = httpx.post(
            f"{settings.llm_base_url}/chat/completions",
            headers={"Authorization": f"Bearer {settings.llm_api_key}", "Content-Type": "application/json"},
            json=body,
            timeout=settings.llm_timeout_seconds,
        )
        if resp.status_code != 200:
            return None, f"LLM provider returned HTTP {resp.status_code}."
        data = resp.json()
        text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
        if not isinstance(text, str) or not text.strip():
            return None, "LLM returned an empty answer."
        text = text.strip()
        ok, bad = validate_llm_numbers(text, facts)
        if not ok:
            return None, f"LLM answer failed the number validation ({', '.join(bad[:5])})."
        return text[:4000], None
    except Exception as exc:
        return None, f"LLM request failed: {str(exc)[:160]}"


def user_llm_opted_in(user: User) -> bool:
    settings = user.settings_json or {}
    return bool(settings.get("llm_assisted")) and not settings.get("disable_ai_summaries", False)


def assistant_chat(db: Session, user: User, message: str, *, model_id: str | None = None, dataset_id: str | None = None) -> dict[str, Any]:
    message = (message or "").strip()
    if not message:
        raise AppError("VALIDATION_ERROR", "Message must not be empty.", 422)
    if len(message) > 2000:
        raise AppError("VALIDATION_ERROR", "Message is too long (maximum 2000 characters).", 422)
    if model_id:
        facts = build_model_facts(db, user, model_id)
        context = {"type": "model", "id": model_id}
    elif dataset_id:
        facts = build_dataset_facts(db, user, dataset_id)
        context = {"type": "dataset", "id": dataset_id}
    else:
        latest = (
            db.query(TrainedModel)
            .filter(TrainedModel.user_id == user.id, TrainedModel.deleted_at.is_(None))
            .order_by(TrainedModel.created_at.desc())
            .first()
        )
        if latest is not None:
            facts = build_model_facts(db, user, latest.id)
            context = {"type": "model", "id": latest.id}
        else:
            dataset = db.query(Dataset).filter(Dataset.user_id == user.id, Dataset.deleted_at.is_(None)).order_by(Dataset.created_at.desc()).first()
            if dataset is None:
                return {
                    "answer": "You do not have any datasets yet. Upload a dataset first, then train a model, and I can explain its results from the stored facts.",
                    "method": "template",
                    "ai_assisted": False,
                    "intent": "no_context",
                    "context": None,
                    "disclaimer": DISCLAIMER,
                }
            facts = build_dataset_facts(db, user, dataset.id)
            context = {"type": "dataset", "id": dataset.id}

    template_result = answer_with_template(facts, message)
    settings = get_settings()
    method = "template"
    ai_assisted = False
    answer = template_result["answer"]
    llm_fallback_reason = None
    if user_llm_opted_in(user) and settings.llm_configured:
        text, error = llm_generate(message, facts)
        if text:
            answer = text
            method = "llm"
            ai_assisted = True
        else:
            llm_fallback_reason = error
            answer = template_result["answer"] + f"\n\n(Deterministic template used because the AI-assisted draft was not accepted: {error})"
    return {
        "answer": answer,
        "method": method,
        "ai_assisted": ai_assisted,
        "intent": template_result["intent"],
        "context": context,
        "llm_configured": settings.llm_configured,
        "llm_enabled_for_user": user_llm_opted_in(user),
        "llm_fallback_reason": llm_fallback_reason,
        "disclaimer": DISCLAIMER,
    }


def generate_report_narrative(db: Session, user: User, model_id: str, mode: str = "template") -> dict[str, Any]:
    facts = build_model_facts(db, user, model_id)
    text = template_model_summary(facts)
    used_mode = "template"
    ai_assisted = False
    note = "Deterministic summary generated from stored results."
    if mode == "llm":
        settings = get_settings()
        if not user_llm_opted_in(user):
            note = "AI-assisted narrative was requested but is disabled in your settings. Deterministic template used."
        elif not settings.llm_configured:
            note = "AI-assisted narrative was requested but the LLM provider is not configured. Deterministic template used."
        else:
            llm_text, error = llm_generate(
                "Write an executive summary of this model's stored results in simple plain language.", facts
            )
            if llm_text:
                text = llm_text
                used_mode = "llm"
                ai_assisted = True
                note = "AI-assisted narrative generated from stored structured facts. Every number was checked against the facts."
            else:
                note = f"AI-assisted narrative was rejected ({error}). Deterministic template used."
    return {"text": text, "mode": used_mode, "ai_assisted": ai_assisted, "note": note, "facts": facts}
