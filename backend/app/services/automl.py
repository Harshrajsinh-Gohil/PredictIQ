"""AutoML engine: task-aware candidate selection, tuning, comparison against a
mandatory baseline, calibration, conformal intervals and one-time test
evaluation (blueprint sections 6.6, 6.7, 11).

The held-out test set is used exactly once, after model selection. All
numbers stored in the database are computed from real predictions.
"""
from __future__ import annotations

import logging
import math
import os
import platform
import time
from typing import Any, Callable

import numpy as np
import optuna
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sqlalchemy import func

from ..config import APP_VERSION, PROFILER_VERSION, get_settings
from ..database import SessionLocal, utcnow
from ..models.orm import (
    DatasetProfile,
    DatasetVersion,
    ModelCandidate,
    ModelEvaluation,
    ModelExplanation,
    TrainedModel,
    TrainingJob,
    new_id,
)
from . import explainability, fairness, leakage
from .algorithms import (
    PRESET_BUDGETS,
    build_estimator,
    default_params,
    get_candidate_specs,
    sample_params,
)
from .drift import build_reference_distribution
from .evaluation import (
    bootstrap_difference_ci,
    bootstrap_metric_ci,
    classification_metrics,
    primary_metric_for,
    primary_score,
    regression_metrics,
)
from .ingestion import read_csv_strings, typed_dataframe
from .preprocessing import build_input_schema, build_preprocessing
from .profiling import schema_column
from .registry import get_library_versions, save_artifact
from .storage import get_storage
from .sufficiency import check_sufficiency
from .task_detection import feature_selection

logger = logging.getLogger("predictiq.automl")
optuna.logging.set_verbosity(optuna.logging.WARNING)


class JobCancelled(BaseException):
    """Raised inside the worker when the user cancels the job."""


class JobFailed(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _check_cancel(db, job_id: str) -> None:
    db.expire_all()
    row = db.get(TrainingJob, job_id)
    if row is None or row.cancel_requested or row.status == "cancelled":
        raise JobCancelled()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    return value


def _native_value(v: Any) -> Any:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return int(f) if f.is_integer() else f
    return str(v)


def _class_key(v: Any) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "b:" + ("true" if bool(v) else "false")
    if isinstance(v, (int, np.integer)):
        return f"n:{int(v)}"
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f"n:{int(f)}" if f.is_integer() else f"f:{f}"
    return "s:" + str(v)


def encode_target(y: pd.Series, task_type: str) -> tuple[pd.Series, list[Any] | None]:
    if task_type == "classification":
        clean = y.dropna()
        native = [_native_value(v) for v in clean.tolist()]
        try:
            classes = sorted(set(native))
        except TypeError:
            classes = list(dict.fromkeys(native))
        key_to_idx = {_class_key(_native_value(c)): i for i, c in enumerate(classes)}
        encoded = y.map(lambda v: key_to_idx.get(_class_key(_native_value(v))) if pd.notna(v) else np.nan)
        return encoded, classes
    return pd.to_numeric(y, errors="coerce").astype(float), None


def make_splits(
    n: int,
    y_encoded: np.ndarray | None,
    task_type: str,
    seed: int,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    if groups is not None and len(groups) == n:
        try:
            g = pd.Series(groups).astype(str).to_numpy()
            unique = pd.unique(g)
            rng.shuffle(unique)
            counts = pd.Series(g).value_counts().to_dict()
            targets = {"train": 0.70, "val": 0.15, "test": 0.15}
            totals = {"train": 0, "val": 0, "test": 0}
            assignment: dict[str, str] = {}
            for grp in unique:
                best = max(targets, key=lambda k: targets[k] * n - totals[k])
                assignment[grp] = best
                totals[best] += int(counts.get(grp, 0))
            split_labels = np.array([assignment[x] for x in g])
            train_idx = idx[split_labels == "train"]
            val_idx = idx[split_labels == "val"]
            test_idx = idx[split_labels == "test"]
            if min(len(train_idx), len(val_idx), len(test_idx)) > 0:
                return train_idx, val_idx, test_idx, "group_holdout_70_15_15"
        except Exception:
            pass
    if task_type == "classification" and y_encoded is not None:
        try:
            train_idx, rest_idx = train_test_split(idx, test_size=0.30, random_state=seed, stratify=y_encoded)
            val_idx, test_idx = train_test_split(rest_idx, test_size=0.50, random_state=seed, stratify=y_encoded[rest_idx])
            return np.asarray(train_idx), np.asarray(val_idx), np.asarray(test_idx), "stratified_random_70_15_15"
        except ValueError:
            pass
    train_idx, rest_idx = train_test_split(idx, test_size=0.30, random_state=seed)
    val_idx, test_idx = train_test_split(rest_idx, test_size=0.50, random_state=seed)
    return np.asarray(train_idx), np.asarray(val_idx), np.asarray(test_idx), "random_70_15_15"


def make_cv_splitter(task_type: str, k: int, seed: int, groups: np.ndarray | None):
    if groups is not None:
        if task_type == "classification":
            return StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        try:
            return GroupKFold(n_splits=k, shuffle=True, random_state=seed)
        except TypeError:  # pragma: no cover - older sklearn
            return GroupKFold(n_splits=k)
    if task_type == "classification":
        return StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return KFold(n_splits=k, shuffle=True, random_state=seed)


def cv_folds(splitter, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray | None) -> list[tuple[np.ndarray, np.ndarray]]:
    if groups is not None and isinstance(splitter, (StratifiedGroupKFold, GroupKFold)):
        folds = list(splitter.split(X, y, groups))
    else:
        folds = list(splitter.split(X, y))
    return [(np.asarray(tr), np.asarray(va)) for tr, va in folds]


def build_pipe(
    schema: dict[str, Any],
    features: list[str],
    *,
    task_type: str,
    family: str,
    config: dict[str, Any],
    n_classes: int,
    seed: int,
    key: str,
    params: dict[str, Any],
    ctx: dict[str, Any],
) -> Pipeline:
    pre = build_preprocessing(schema, features, task_type=task_type, model_kind=family, config=config, n_classes=n_classes, seed=seed)
    est = build_estimator(key, params, ctx)
    return Pipeline([("preprocess", pre), ("model", est)])


def _evaluate(pipe, X, y, task_type: str, n_classes: int, classes: list[Any] | None):
    pred = np.asarray(pipe.predict(X))
    if task_type == "classification":
        proba = np.asarray(pipe.predict_proba(X)) if hasattr(pipe, "predict_proba") else None
        metrics, extra = classification_metrics(y, pred, proba, n_classes, classes)
    else:
        proba = None
        pred = pred.astype(float)
        metrics, extra = regression_metrics(y, pred)
    return pred, proba, metrics, extra


def _add_evaluations(
    db,
    candidate_id: str,
    primary_metric: str,
    *,
    cv_mean: float | None,
    cv_std: float | None,
    fold_scores: list[float],
    metrics: dict[str, Any],
    ci_low: float | None,
    ci_high: float | None,
    split_name: str = "validation",
) -> None:
    if cv_mean is not None:
        k = len(fold_scores)
        if cv_std is not None and k > 1:
            half = 1.96 * cv_std / math.sqrt(k)
            low, high = round(cv_mean - half, 6), round(cv_mean + half, 6)
        else:
            low = high = None
        db.add(
            ModelEvaluation(
                candidate_id=candidate_id,
                split_name="cv",
                metric_name=primary_metric,
                metric_value=round(float(cv_mean), 6),
                metric_ci_low=low,
                metric_ci_high=high,
                extra_json={"fold_scores": [round(float(s), 6) for s in fold_scores], "folds": k, "std": cv_std},
            )
        )
    for name, value in metrics.items():
        if value is None:
            continue
        db.add(
            ModelEvaluation(
                candidate_id=candidate_id,
                split_name=split_name,
                metric_name=name,
                metric_value=float(value),
                metric_ci_low=ci_low if name == primary_metric else None,
                metric_ci_high=ci_high if name == primary_metric else None,
            )
        )


def _tune_candidate(
    *,
    key: str,
    family: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    task_type: str,
    primary_metric: str,
    n_classes: int,
    folds: list[tuple[np.ndarray, np.ndarray]],
    trials: int,
    timeout: float,
    seed: int,
    config: dict[str, Any],
    schema: dict[str, Any],
    features: list[str],
    ctx: dict[str, Any],
    cancel_check: Callable[[], None],
) -> dict[str, Any]:
    def objective(trial):
        cancel_check()
        params = sample_params(key, trial)
        scores: list[float] = []
        try:
            pipe = build_pipe(schema, features, task_type=task_type, family=family, config=config, n_classes=n_classes, seed=seed, key=key, params=params, ctx=ctx)
            for step, (tr, va) in enumerate(folds):
                cancel_check()
                pipe.fit(X_train.iloc[tr], y_train[tr])
                pred = pipe.predict(X_train.iloc[va])
                proba = pipe.predict_proba(X_train.iloc[va]) if task_type == "classification" else None
                score = primary_score(primary_metric, y_train[va], np.asarray(pred), proba, n_classes)
                if not np.isfinite(score):
                    return float("-inf")
                scores.append(float(score))
                trial.report(float(score), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        except optuna.TrialPruned:
            raise
        except JobCancelled:
            raise
        except Exception:
            return float("-inf")
        trial.set_user_attr("fold_scores", scores)
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=max(2, trials // 3), n_warmup_steps=0)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

    def callback(_study, _trial):
        cancel_check()

    study.optimize(objective, n_trials=max(1, int(trials)), timeout=max(1.0, float(timeout)), callbacks=[callback], catch=(Exception,))
    completed = [
        t
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None and np.isfinite(t.value) and t.value > float("-inf")
    ]
    if completed:
        best_trial = max(completed, key=lambda t: t.value)
        fold_scores = [float(s) for s in best_trial.user_attrs.get("fold_scores", [])]
        return {
            "params": {str(k): _jsonable(v) for k, v in best_trial.params.items()},
            "trials": len(study.trials),
            "fold_scores": fold_scores,
            "status": "tuned",
            "best_trial": int(best_trial.number),
        }
    return {"params": default_params(key), "trials": len(study.trials), "fold_scores": [], "status": "default_params", "best_trial": None}


def build_ood_reference(X_train: pd.DataFrame, schema: dict[str, Any], feature_columns: list[str]) -> dict[str, Any]:
    ref: dict[str, Any] = {}
    for name in feature_columns:
        col = schema_column(schema, name) or {}
        dtype = col.get("dtype", "text")
        s = X_train[name]
        entry: dict[str, Any] = {"dtype": dtype, "display_name": col.get("display_name", name)}
        if dtype in ("integer", "number"):
            numeric = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=float)
            if len(numeric) == 0:
                continue
            q01, q99 = np.quantile(numeric, [0.01, 0.99])
            entry.update(
                {
                    "type": "numeric",
                    "min": float(np.min(numeric)),
                    "max": float(np.max(numeric)),
                    "q01": float(q01),
                    "q99": float(q99),
                    "median": float(np.median(numeric)),
                }
            )
        elif dtype == "datetime":
            parsed = pd.to_datetime(s, errors="coerce").dropna()
            if len(parsed) == 0:
                continue
            entry.update({"type": "datetime", "min": parsed.min().isoformat(sep=" "), "max": parsed.max().isoformat(sep=" ")})
        elif dtype == "boolean":
            categories = sorted({("true" if bool(v) else "false") for v in s.dropna().tolist()})
            entry.update({"type": "category", "categories": categories})
        else:
            counts = s.dropna().astype(str).value_counts()
            entry.update({"type": "category", "categories": [str(k) for k in counts.index[:200]]})
            if len(counts) > 200:
                entry["truncated_categories"] = True
        ref[name] = entry
    return ref


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def run_training_job(job_id: str) -> None:
    db = SessionLocal()
    job = db.get(TrainingJob, job_id)
    if job is None:
        db.close()
        return
    if job.status in ("succeeded", "failed", "cancelled"):
        db.close()
        return
    started = time.monotonic()
    storage = get_storage()
    try:
        job.status = "validating"
        job.stage = "validating"
        job.progress = 4
        job.started_at = job.started_at or utcnow()
        job.worker_id = f"local-{os.getpid()}"
        db.commit()

        version = db.get(DatasetVersion, job.dataset_version_id)
        if version is None:
            raise JobFailed("DATASET_NOT_FOUND", "The dataset version for this job no longer exists.")
        profile_row = db.query(DatasetProfile).filter(DatasetProfile.dataset_version_id == version.id).first()
        profile_json = profile_row.profile_json if profile_row else {}
        raw = read_csv_strings(storage.read_bytes(version.storage_key))
        schema = version.schema_json
        typed = typed_dataframe(raw, schema)

        config = dict(job.config_json or {})
        target = job.target_column
        task_type = job.task_type
        preset = job.preset if job.preset in PRESET_BUDGETS else "balanced"
        seed = int(job.seed)
        _check_cancel(db, job.id)

        # Feature selection is recomputed server-side; the client cannot inject arbitrary columns.
        feature_cols = config.get("feature_columns")
        if not feature_cols:
            fsel = feature_selection(
                schema,
                target,
                exclude_columns=config.get("exclude_columns") or [],
                include_sensitive=bool(config.get("include_sensitive")),
                include_high_cardinality=bool(config.get("include_high_cardinality")),
                include_identifiers=False,
            )
            feature_cols = [f["name"] for f in fsel["features"]]
        feature_cols = [f for f in feature_cols if f in typed.columns and f != target]

        leak = leakage.run_leakage_check(
            typed,
            schema,
            profile_json,
            target,
            task_type,
            feature_cols,
            group_column=config.get("group_column"),
        )
        needs_ack = [w for w in leak["warnings"] if w.get("requires_acknowledgement")]
        if needs_ack and not config.get("acknowledge_warnings"):
            raise JobFailed(
                "ACKNOWLEDGEMENT_REQUIRED",
                "Leakage or data-sanity warnings require explicit acknowledgement before training.",
            )

        suff = check_sufficiency(
            typed,
            schema,
            target,
            task_type,
            feature_cols,
            acknowledge_imbalance=bool(config.get("acknowledge_imbalance")),
        )
        if not suff["ok"]:
            raise JobFailed("DATA_INSUFFICIENT", " ".join(r["message"] for r in suff["refusals"]))
        feature_cols = list(suff.get("usable_features") or [])
        if not feature_cols:
            raise JobFailed("DATA_INSUFFICIENT", "No usable feature columns remain after exclusions.")
        job.warnings_json = [w["message"] for w in suff["warnings"]] + [w["message"] for w in leak["warnings"]]
        job.progress = 8
        job.stage = "preprocessing"
        db.commit()
        _check_cancel(db, job.id)

        # Prepare target and feature frames.
        y_encoded, classes = encode_target(typed[target], task_type)
        if task_type == "classification":
            mask = y_encoded.notna().to_numpy()
            n_classes = len(classes or [])
            if n_classes < 2:
                raise JobFailed("TARGET_SINGLE_CLASS", "The target has fewer than two classes after clearing missing values.")
        else:
            numeric_y = pd.to_numeric(y_encoded, errors="coerce")
            mask = numeric_y.notna().to_numpy() & np.isfinite(numeric_y.fillna(np.nan).to_numpy(dtype=float))
            n_classes = 0
        usable_idx = np.where(mask)[0]
        if len(usable_idx) == 0:
            raise JobFailed("DATA_INSUFFICIENT", "No rows remain with a valid target value.")
        X_all = typed[feature_cols].iloc[usable_idx].reset_index(drop=True)
        if task_type == "classification":
            y_all = y_encoded.iloc[usable_idx].astype(int).to_numpy()
            counts = np.bincount(y_all, minlength=n_classes)
            minority_frac = float(counts.min()) / max(1, len(y_all)) if len(counts) else 1.0
            imbalance = bool(minority_frac < 0.10 or (n_classes > 2 and minority_frac < 0.25))
        else:
            y_all = pd.to_numeric(y_encoded.iloc[usable_idx], errors="coerce").astype(float).to_numpy()
            counts = np.array([])
            imbalance = False

        group_vals = None
        group_column = config.get("group_column")
        if group_column and group_column in typed.columns and group_column != target:
            g = typed[group_column].iloc[usable_idx].reset_index(drop=True)
            if float(g.notna().mean()) >= 0.95:
                group_vals = g.astype(str).to_numpy()
            else:
                group_column = None

        if len(y_all) < 20:
            raise JobFailed("DATA_INSUFFICIENT", "Not enough usable rows after target preparation.")

        train_idx, val_idx, test_idx, split_method = make_splits(
            len(y_all), y_all if task_type == "classification" else None, task_type, seed, group_vals
        )
        if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
            raise JobFailed("SPLIT_FAILED", "Could not build non-empty train, validation and test splits.")
        X_train = X_all.iloc[train_idx].reset_index(drop=True)
        y_train = y_all[train_idx]
        X_val = X_all.iloc[val_idx].reset_index(drop=True)
        y_val = y_all[val_idx]
        X_test = X_all.iloc[test_idx].reset_index(drop=True)
        y_test = y_all[test_idx]
        groups_train = group_vals[train_idx] if group_vals is not None else None
        split_spec = {
            "method": split_method,
            "seed": seed,
            "train_rows": int(len(train_idx)),
            "validation_rows": int(len(val_idx)),
            "test_rows": int(len(test_idx)),
            "total_usable_rows": int(len(y_all)),
            "group_column": group_column,
        }
        job.split_spec_json = split_spec
        db.commit()

        primary_metric, primary_reason = primary_metric_for(task_type, y_all, n_classes if task_type == "classification" else 0)
        job.principal_metric = primary_metric
        db.commit()

        budget = PRESET_BUDGETS[preset]
        k = int(budget["cv_folds"])
        if task_type == "classification":
            k = min(k, int(counts.min()) if len(counts) else k)
        k = max(2, min(k, len(train_idx)))
        if len(train_idx) < 6:
            raise JobFailed("DATA_INSUFFICIENT", "Not enough training rows for cross-validation.")
        splitter = make_cv_splitter(task_type, k, seed, groups_train)
        try:
            folds = cv_folds(splitter, X_train, y_train, groups_train)
        except Exception as exc:
            raise JobFailed("SPLIT_FAILED", f"Could not build cross-validation folds: {exc}")
        if len(folds) < 2:
            raise JobFailed("DATA_INSUFFICIENT", "Not enough rows for at least two cross-validation folds.")

        selection = get_candidate_specs(task_type, preset, len(y_all), n_classes if task_type == "classification" else 0)
        specs = selection["specs"]
        candidates: list[tuple[ModelCandidate, dict[str, Any]]] = []
        for order, spec in enumerate(specs):
            cand = ModelCandidate(
                job_id=job.id,
                algorithm=spec["key"],
                display_name=spec["display_name"],
                is_baseline=spec["is_baseline"],
                simplicity_rank=spec["simplicity"],
                display_order=order,
                status="pending",
                details_json={},
            )
            db.add(cand)
            candidates.append((cand, spec))
        db.commit()

        ctx = {
            "task_type": task_type,
            "seed": seed,
            "n_classes": n_classes if task_type == "classification" else 0,
            "imbalance": imbalance,
            "n_rows": len(y_all),
            "scale_pos_weight": float(counts[1] / counts[0]) if (task_type == "classification" and n_classes == 2 and counts[0] > 0) else 1.0,
        }
        deadline = time.monotonic() + float(budget["time_cap_seconds"])

        def cancel_check() -> None:
            _check_cancel(db, job.id)

        val_preds: dict[str, dict[str, Any]] = {}
        fitted_pipes: dict[str, Pipeline] = {}

        # ---------------- Baselines ----------------
        job.stage = "training baselines"
        job.progress = 15
        db.commit()
        for cand, spec in candidates:
            if not spec["is_baseline"]:
                continue
            cancel_check()
            t0 = time.monotonic()
            try:
                pipe = build_pipe(
                    schema, feature_cols, task_type=task_type, family="dummy", config=config, n_classes=n_classes, seed=seed,
                    key=spec["key"], params={}, ctx=ctx,
                )
                pipe.fit(X_train, y_train)
                fit_seconds = time.monotonic() - t0
                pred_v, proba_v, metrics_v, extra_v = _evaluate(pipe, X_val, y_val, task_type, n_classes, classes)
                _, _, metrics_tr, _ = _evaluate(pipe, X_train, y_train, task_type, n_classes, classes)
                fold_scores: list[float] = []
                for tr, va in folds:
                    cancel_check()
                    try:
                        p = build_pipe(
                            schema, feature_cols, task_type=task_type, family="dummy", config=config, n_classes=n_classes, seed=seed,
                            key=spec["key"], params={}, ctx=ctx,
                        )
                        p.fit(X_train.iloc[tr], y_train[tr])
                        pr = p.predict(X_train.iloc[va])
                        pb = p.predict_proba(X_train.iloc[va]) if task_type == "classification" else None
                        s = primary_score(primary_metric, y_train[va], np.asarray(pr), pb, n_classes)
                        if np.isfinite(s):
                            fold_scores.append(float(s))
                    except Exception:
                        continue
                cv_mean = float(np.mean(fold_scores)) if fold_scores else None
                cv_std = float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0
                ci_low, ci_high = bootstrap_metric_ci(primary_metric, task_type, y_val, pred_v, proba_v, n_classes, n_boot=150, seed=seed)
                cand.status = "succeeded"
                cand.params_json = {}
                cand.train_seconds = round(fit_seconds, 4)
                cand.tuning_trials = 0
                cand.cv_primary_mean = round(cv_mean, 6) if cv_mean is not None else None
                cand.cv_primary_std = round(cv_std, 6) if cv_std is not None else None
                cand.validation_primary = metrics_v.get(primary_metric)
                cand.details_json = {
                    "validation": {"metrics": metrics_v, "details": extra_v},
                    "train_primary": metrics_tr.get(primary_metric),
                    "tuning_status": "baseline",
                    "trial_count": 0,
                }
                _add_evaluations(
                    db, cand.id, primary_metric, cv_mean=cv_mean, cv_std=cv_std, fold_scores=fold_scores,
                    metrics=metrics_v, ci_low=ci_low, ci_high=ci_high,
                )
                val_preds[cand.id] = {"y_true": y_val, "y_pred": pred_v, "proba": proba_v}
            except JobCancelled:
                raise
            except Exception as exc:
                logger.warning("Baseline %s failed: %s", spec["key"], exc)
                cand.status = "failed"
                cand.failure_reason = f"Baseline failed: {str(exc)[:300]}"
            db.commit()

        # ---------------- Real candidates ----------------
        real = [(c, s) for c, s in candidates if not s["is_baseline"]]
        for pos, (cand, spec) in enumerate(real):
            cancel_check()
            remaining = deadline - time.monotonic()
            remaining_candidates = max(1, len(real) - pos)
            if remaining <= 3.0:
                cand.status = "skipped"
                cand.failure_reason = "Time budget exhausted before this candidate could run."
                db.commit()
                continue
            cand.status = "running"
            job.stage = f"training: {spec['display_name']}"
            job.progress = int(18 + 60 * (pos / max(1, len(real))))
            db.commit()
            t0 = time.monotonic()
            try:
                per_timeout = max(2.0, remaining / remaining_candidates - 0.5)
                tuned = _tune_candidate(
                    key=spec["key"], family=spec["family"], X_train=X_train, y_train=y_train, task_type=task_type,
                    primary_metric=primary_metric, n_classes=n_classes, folds=folds, trials=int(budget["trials"]),
                    timeout=per_timeout, seed=seed, config=config, schema=schema, features=feature_cols, ctx=ctx,
                    cancel_check=cancel_check,
                )
                best_params = tuned["params"]
                fold_scores = tuned["fold_scores"]
                cv_mean = float(np.mean(fold_scores)) if fold_scores else None
                cv_std = float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0
                pipe = build_pipe(
                    schema, feature_cols, task_type=task_type, family=spec["family"], config=config, n_classes=n_classes,
                    seed=seed, key=spec["key"], params=best_params, ctx=ctx,
                )
                pipe.fit(X_train, y_train)
                pred_v, proba_v, metrics_v, extra_v = _evaluate(pipe, X_val, y_val, task_type, n_classes, classes)
                _, _, metrics_tr, _ = _evaluate(pipe, X_train, y_train, task_type, n_classes, classes)
                train_score = metrics_tr.get(primary_metric)
                ci_low, ci_high = bootstrap_metric_ci(primary_metric, task_type, y_val, pred_v, proba_v, n_classes, n_boot=200, seed=seed)
                cand.status = "succeeded"
                cand.params_json = _jsonable(best_params)
                cand.train_seconds = round(time.monotonic() - t0, 4)
                cand.tuning_trials = int(tuned["trials"])
                cand.cv_primary_mean = round(cv_mean, 6) if cv_mean is not None else None
                cand.cv_primary_std = round(cv_std, 6) if cv_std is not None else None
                cand.validation_primary = metrics_v.get(primary_metric)
                cand.details_json = {
                    "validation": {"metrics": metrics_v, "details": extra_v},
                    "train_primary": train_score,
                    "tuning_status": tuned["status"],
                    "trial_count": int(tuned["trials"]),
                    "best_trial": tuned.get("best_trial"),
                    "fold_scores": [round(float(s), 6) for s in fold_scores],
                }
                _add_evaluations(
                    db, cand.id, primary_metric, cv_mean=cv_mean, cv_std=cv_std, fold_scores=fold_scores,
                    metrics=metrics_v, ci_low=ci_low, ci_high=ci_high,
                )
                val_preds[cand.id] = {"y_true": y_val, "y_pred": pred_v, "proba": proba_v}
                fitted_pipes[cand.id] = pipe
            except JobCancelled:
                raise
            except Exception as exc:
                logger.warning("Candidate %s failed: %s", spec["key"], exc)
                cand.status = "failed"
                cand.failure_reason = str(exc)[:400] or "Candidate failed."
                cand.train_seconds = round(time.monotonic() - t0, 4)
            db.commit()

        cancel_check()
        job.progress = 82
        job.stage = "evaluating"
        db.commit()

        succeeded_real = [
            (c, s) for c, s in candidates if not s["is_baseline"] and c.status == "succeeded" and c.validation_primary is not None
        ]
        baselines_ok = [
            (c, s) for c, s in candidates if s["is_baseline"] and c.status == "succeeded" and c.validation_primary is not None
        ]

        def build_comparison(selected_id: str | None, baseline_id: str | None) -> list[dict[str, Any]]:
            rows = []
            for c, s in candidates:
                rows.append(
                    {
                        "candidate_id": c.id,
                        "algorithm": c.algorithm,
                        "display_name": c.display_name,
                        "is_baseline": bool(c.is_baseline),
                        "status": c.status,
                        "failure_reason": c.failure_reason,
                        "params": c.params_json or {},
                        "simplicity_rank": c.simplicity_rank,
                        "train_seconds": c.train_seconds,
                        "tuning_trials": c.tuning_trials,
                        "cv_primary_mean": c.cv_primary_mean,
                        "cv_primary_std": c.cv_primary_std,
                        "validation_primary": c.validation_primary,
                        "delta_vs_baseline": c.delta_vs_baseline,
                        "validation_metrics": (c.details_json or {}).get("validation", {}).get("metrics", {}),
                        "train_primary": (c.details_json or {}).get("train_primary"),
                        "is_selected": c.id == selected_id,
                        "is_best_baseline": c.id == baseline_id,
                    }
                )
            return rows

        reproducibility = {
            "dataset_version_id": version.id,
            "dataset_sha256": version.content_sha256,
            "transform_log": version.transform_log_json or [],
            "seed": seed,
            "preset": preset,
            "config": config,
            "split": split_spec,
            "primary_metric": primary_metric,
            "library_versions": get_library_versions(),
            "app_version": APP_VERSION,
            "profiler_version": PROFILER_VERSION,
        }

        def finish_no_model(reason_title: str, reasons: list[str], extra: dict[str, Any] | None = None) -> None:
            advice = [
                "Review the leakage and data-quality warnings for this dataset.",
                "Collect more rows, especially for minority classes or rare target ranges.",
                "Add features that are known before the outcome happens.",
                "If the target is random or mostly noise, no model can reliably predict it.",
                "Try a different target column or confirm the task type.",
            ]
            best_any = extra.get("best") if extra else None
            baseline_any = extra.get("baseline") if extra else None
            result = {
                "outcome": "no_reliable_model",
                "task_type": task_type,
                "target_column": target,
                "primary_metric": primary_metric,
                "primary_reason": primary_reason,
                "reason_title": reason_title,
                "reasons": reasons,
                "advice": advice,
                "comparison": build_comparison(None, baseline_any.id if baseline_any is not None else None),
                "warnings": list(job.warnings_json or []),
                "leakage_warnings": leak["warnings"],
                "sufficiency": suff["summary"],
                "split": split_spec,
                "reproducibility": reproducibility,
                "duration_seconds": round(time.monotonic() - started, 3),
            }
            if best_any is not None:
                result["best_candidate"] = {
                    "candidate_id": best_any.id,
                    "algorithm": best_any.algorithm,
                    "display_name": best_any.display_name,
                    "validation_primary": best_any.validation_primary,
                }
            if extra and "reliability" in extra:
                result["reliability"] = extra["reliability"]
            job.result_json = result
            job.status = "succeeded"
            job.outcome = "no_reliable_model"
            job.progress = 100
            job.stage = "complete"
            job.completed_at = utcnow()
            db.commit()

        if not succeeded_real or not baselines_ok:
            reasons = ["No candidate model finished successfully. Review the failure reasons below."]
            finish_no_model("No reliable model could be built", reasons, {"baseline": baselines_ok[0][0] if baselines_ok else None})
            return

        baseline_best, _ = max(baselines_ok, key=lambda cs: float(cs[0].validation_primary))
        best, best_spec = sorted(
            succeeded_real,
            key=lambda cs: (-float(cs[0].validation_primary), int(cs[1]["simplicity"]), float(cs[0].train_seconds or 0)),
        )[0]
        delta = float(best.validation_primary) - float(baseline_best.validation_primary)
        for c, s in succeeded_real:
            c.delta_vs_baseline = round(float(c.validation_primary) - float(baseline_best.validation_primary), 6)
        bp = val_preds.get(best.id)
        bb = val_preds.get(baseline_best.id)
        ci_low = ci_high = None
        n_boot = 0
        if bp is not None and bb is not None:
            ci_low, ci_high, n_boot = bootstrap_difference_ci(
                primary_metric, task_type, bp["y_true"], bp["y_pred"], bb["y_pred"], bp["proba"], bb["proba"], n_classes,
                n_boot=400, seed=seed,
            )
        margin = 0.01 if task_type == "classification" else 0.02
        cv_ok = (
            best.cv_primary_mean is not None
            and baseline_best.cv_primary_mean is not None
            and float(best.cv_primary_mean) > float(baseline_best.cv_primary_mean)
        )
        reasons: list[str] = []
        if delta <= margin:
            reasons.append(
                f"The best candidate improved validation {primary_metric} by {delta:.4f}, which does not exceed the required margin of {margin}."
            )
        if ci_low is None or ci_high is None:
            reasons.append("The improvement confidence interval could not be estimated (validation set too small).")
        elif ci_low <= 0:
            reasons.append(f"The 95% bootstrap confidence interval for the improvement [{ci_low:.4f}, {ci_high:.4f}] includes zero.")
        if not cv_ok:
            reasons.append("Cross-validation did not confirm an improvement over the baseline.")
        reliable = len(reasons) == 0
        baseline_comparison = {
            "baseline_candidate_id": baseline_best.id,
            "baseline_algorithm": baseline_best.algorithm,
            "baseline_display_name": baseline_best.display_name,
            "baseline_validation": baseline_best.validation_primary,
            "model_candidate_id": best.id,
            "model_algorithm": best.algorithm,
            "model_display_name": best.display_name,
            "model_validation": best.validation_primary,
            "delta": round(delta, 6),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "margin": margin,
            "cv_mean": best.cv_primary_mean,
            "baseline_cv_mean": baseline_best.cv_primary_mean,
            "cv_confirms": cv_ok,
            "bootstrap_rows": n_boot,
            "primary_metric": primary_metric,
            "primary_reason": primary_reason,
            "reliable": reliable,
            "rule": "A model is recommended only if the validation improvement exceeds the margin, the 95% paired bootstrap CI of the improvement excludes zero, and cross-validation confirms the improvement.",
        }
        if not reliable:
            finish_no_model(
                "No reliable improvement over the baseline",
                reasons,
                {
                    "best": best,
                    "baseline": baseline_best,
                    "reliability": {**baseline_comparison, "reasons": reasons},
                },
            )
            return

        # ---------------- Finalize the selected model ----------------
        cancel_check()
        job.stage = "finalizing"
        job.progress = 88
        db.commit()
        base_pipeline = fitted_pipes.get(best.id)
        if base_pipeline is None:
            base_pipeline = build_pipe(
                schema, feature_cols, task_type=task_type, family=best_spec["family"], config=config, n_classes=n_classes,
                seed=seed, key=best.algorithm, params=best.params_json or {}, ctx=ctx,
            )
            base_pipeline.fit(X_train, y_train)

        if task_type == "classification":
            calibration_json: dict[str, Any] = {}
            final_estimator = base_pipeline
            try:
                method = "sigmoid" if len(X_val) < 1000 else "isotonic"
                calibrated = CalibratedClassifierCV(estimator=FrozenEstimator(base_pipeline), method=method)
                calibrated.fit(X_val, y_val)
                final_estimator = calibrated
                calibration_json = {
                    "status": "calibrated",
                    "method": method,
                    "calibrated_on": "validation",
                    "n_calibration": int(len(X_val)),
                    "note": "Probabilities are model-estimated and calibrated; they are not certainty.",
                }
            except Exception as exc:
                logger.warning("Calibration failed: %s", exc)
                calibration_json = {
                    "status": "not_calibrated",
                    "reason": str(exc)[:200],
                    "note": "Probabilities are model-estimated, not certainty.",
                }
            interval_method: dict[str, Any] = {}
        else:
            calibration_json = {}
            final_estimator = base_pipeline
            val_pred_arr = np.asarray(base_pipeline.predict(X_val), dtype=float)
            abs_res = np.abs(np.asarray(y_val, dtype=float) - val_pred_arr)
            nominal = 0.90
            n_cal = int(len(abs_res))
            if n_cal >= 5:
                level = min(1.0, math.ceil((n_cal + 1) * nominal) / n_cal)
                q = float(np.quantile(abs_res, level, method="higher"))
                interval_method = {
                    "method": "split_conformal_absolute_residual",
                    "nominal_coverage": nominal,
                    "q": q,
                    "calibration_size": n_cal,
                    "note": "Prediction interval for an individual value, not an accuracy or confidence score.",
                }
            else:
                interval_method = {"method": "unavailable", "reason": "Validation set too small for conformal calibration."}

        # One-time evaluation on the independent test set.
        test_pred, test_proba, test_metrics, test_extra = _evaluate(final_estimator, X_test, y_test, task_type, n_classes, classes)
        if task_type == "regression" and interval_method.get("q") is not None:
            residuals = np.abs(np.asarray(y_test, dtype=float) - np.asarray(test_pred, dtype=float))
            interval_method["test_empirical_coverage"] = round(float(np.mean(residuals <= interval_method["q"])), 4)
        test_ci_low, test_ci_high = bootstrap_metric_ci(primary_metric, task_type, y_test, test_pred, test_proba, n_classes, n_boot=300, seed=seed)
        test_primary = test_metrics.get(primary_metric)

        warnings_list = list(job.warnings_json or [])
        train_score = (best.details_json or {}).get("train_primary")
        if train_score is not None and test_primary is not None:
            gap = float(train_score) - float(test_primary)
            threshold = 0.15 if task_type == "classification" else 0.20
            if gap > threshold:
                warnings_list.append(
                    f"Possible overfitting: training {primary_metric} ({float(train_score):.3f}) is much higher than test {primary_metric} ({float(test_primary):.3f})."
                )
        perfect = False
        if test_primary is not None and float(test_primary) >= 0.999:
            perfect = True
        if task_type == "classification" and test_metrics.get("accuracy") is not None and float(test_metrics["accuracy"]) >= 0.999:
            perfect = True
        if perfect:
            warnings_list.append(
                "Suspiciously perfect test score. Check for target leakage, identifier columns or duplicate rows before trusting this model."
            )

        fairness_json: dict[str, Any] = {}
        sensitive_cols = [c for c in (config.get("sensitive_columns") or []) if c in typed.columns and c != target]
        if sensitive_cols:
            try:
                test_full = typed.iloc[usable_idx].iloc[test_idx][sensitive_cols].reset_index(drop=True)
                fairness_json = fairness.compute_fairness(test_full, sensitive_cols, task_type, y_test, test_pred, classes, target)
            except Exception as exc:
                fairness_json = {"error": str(exc)[:200], "columns": [], "note": fairness.FAIRNESS_NOTE}

        input_schema = build_input_schema(X_all, schema, feature_cols, target, task_type, classes=classes)
        ood_ref = build_ood_reference(X_train, schema, feature_cols)
        ref_dist = build_reference_distribution(X_train, schema, feature_cols)
        rng = np.random.default_rng(seed)
        bg_n = min(100, len(X_train))
        bg_idx = np.sort(rng.choice(len(X_train), bg_n, replace=False))
        background = X_train.iloc[bg_idx].reset_index(drop=True)
        background_y = np.asarray(y_train)[bg_idx]
        display_names = {c["name"]: c.get("display_name", c["name"]) for c in schema["columns"]}
        model_id = new_id()
        library_versions = get_library_versions()
        bundle = {
            "format_version": "predictiq-bundle-1",
            "model_id": model_id,
            "job_id": job.id,
            "task_type": task_type,
            "target_column": target,
            "target_display_name": display_names.get(target, target),
            "classes": classes or [],
            "n_classes": n_classes if task_type == "classification" else 0,
            "feature_columns": feature_cols,
            "display_names": display_names,
            "input_schema": input_schema,
            "ood": ood_ref,
            "reference_distribution": ref_dist,
            "background": background,
            "background_y": background_y,
            "model": final_estimator,
            "base_pipeline": base_pipeline,
            "calibration": calibration_json,
            "interval_method": interval_method,
            "primary_metric": primary_metric,
            "seed": seed,
            "library_versions": library_versions,
            "python_version": platform.python_version(),
            "pipeline_config": {
                "preset": preset,
                "algorithm": best.algorithm,
                "preprocessing": config,
                "best_params": best.params_json or {},
            },
        }
        saved = save_artifact(job.user_id, bundle, storage)
        existing_models = int(
            db.query(func.count(TrainedModel.id)).filter(TrainedModel.user_id == job.user_id, TrainedModel.deleted_at.is_(None)).scalar() or 0
        )
        model = TrainedModel(
            id=model_id,
            job_id=job.id,
            candidate_id=best.id,
            user_id=job.user_id,
            name=f"{best.display_name} · {display_names.get(target, target)}",
            version_no=existing_models + 1,
            is_active=True,
            recommended=True,
            task_type=task_type,
            target_column=target,
            algorithm=best.algorithm,
            artifact_storage_key=saved["key"],
            artifact_sha256=saved["sha256"],
            signature=saved["signature"],
            pipeline_config_json=bundle["pipeline_config"],
            input_schema_json=input_schema,
            library_versions_json=library_versions,
            python_version=platform.python_version(),
            calibration_json=calibration_json,
            interval_method_json=interval_method,
            baseline_comparison_json=baseline_comparison,
        )
        db.add(model)
        _add_evaluations(
            db, best.id, primary_metric, cv_mean=None, cv_std=None, fold_scores=[], metrics=test_metrics,
            ci_low=test_ci_low, ci_high=test_ci_high, split_name="test",
        )
        db.flush()

        explanation_status: dict[str, Any] = {}
        try:
            explanation = explainability.compute_global_explanation(bundle)
            db.add(
                ModelExplanation(
                    model_id=model_id,
                    kind="global",
                    method=str(explanation.get("method", "unknown")),
                    data_json=explanation,
                )
            )
            explanation_status = {
                "status": "available" if explanation.get("method") != "unavailable" else "unavailable",
                "method": explanation.get("method"),
                "method_label": explanation.get("method_label"),
            }
        except Exception as exc:
            logger.warning("Global explanation failed: %s", exc)
            explanation_status = {"status": "unavailable", "reason": str(exc)[:200]}

        result = {
            "outcome": "model_created",
            "task_type": task_type,
            "target_column": target,
            "primary_metric": primary_metric,
            "primary_reason": primary_reason,
            "selected_candidate_id": best.id,
            "selected_algorithm": best.algorithm,
            "selected_display_name": best.display_name,
            "model_id": model_id,
            "baseline_comparison": baseline_comparison,
            "comparison": build_comparison(best.id, baseline_best.id),
            "validation": {
                "metrics": (best.details_json or {}).get("validation", {}).get("metrics", {}),
                "details": (best.details_json or {}).get("validation", {}).get("details", {}),
                "rows": int(len(y_val)),
                "split": "validation (used for model selection)",
            },
            "test": {
                "metrics": test_metrics,
                "details": test_extra,
                "primary": primary_metric,
                "primary_value": test_primary,
                "primary_ci": [test_ci_low, test_ci_high],
                "rows": int(len(y_test)),
                "split": "test (held out, evaluated once)",
            },
            "warnings": warnings_list,
            "fairness": fairness_json,
            "explanation": explanation_status,
            "calibration": calibration_json,
            "interval_method": interval_method,
            "leakage_warnings": leak["warnings"],
            "sufficiency": suff["summary"],
            "split": split_spec,
            "reproducibility": reproducibility,
            "duration_seconds": round(time.monotonic() - started, 3),
        }
        job.result_json = result
        job.warnings_json = warnings_list
        job.status = "succeeded"
        job.outcome = "model_created"
        job.progress = 100
        job.stage = "complete"
        job.completed_at = utcnow()
        db.commit()
        logger.info("Training job %s finished: model %s (%s %s=%.4f on test)", job.id, model_id, best.algorithm, primary_metric, test_primary or 0.0)

    except JobCancelled:
        db.rollback()
        try:
            fresh = db.get(TrainingJob, job_id)
            if fresh is not None:
                fresh.status = "cancelled"
                fresh.outcome = "cancelled"
                fresh.cancel_requested = True
                fresh.error_code = "CANCELLED"
                fresh.error_message = "The job was cancelled by the user."
                fresh.cancelled_at = utcnow()
                fresh.completed_at = utcnow()
                fresh.stage = "cancelled"
                for cand in fresh.candidates:
                    if cand.status in ("pending", "running"):
                        cand.status = "skipped"
                        cand.failure_reason = "Job cancelled."
                db.commit()
        except Exception:  # pragma: no cover
            logger.exception("Failed to mark job %s as cancelled", job_id)
    except JobFailed as exc:
        db.rollback()
        try:
            fresh = db.get(TrainingJob, job_id)
            if fresh is not None:
                fresh.status = "failed"
                fresh.outcome = "failed"
                fresh.error_code = exc.code
                fresh.error_message = exc.message
                fresh.completed_at = utcnow()
                fresh.stage = "failed"
                db.commit()
        except Exception:  # pragma: no cover
            logger.exception("Failed to mark job %s as failed", job_id)
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Training job %s crashed", job_id)
        db.rollback()
        try:
            fresh = db.get(TrainingJob, job_id)
            if fresh is not None:
                fresh.status = "failed"
                fresh.outcome = "failed"
                fresh.error_code = "JOB_FAILED"
                fresh.error_message = f"Training failed: {str(exc)[:300]}"
                fresh.completed_at = utcnow()
                fresh.stage = "failed"
                db.commit()
        except Exception:
            logger.exception("Failed to record job failure for %s", job_id)
    finally:
        db.close()
