"""Explainable AI: global and local feature attributions (blueprint section 6.9).

SHAP is used when available for the model family (TreeExplainer for tree
models, LinearExplainer for linear models). The fallbacks are labelled
honestly: permutation importance (global) and KernelExplainer (local).
Explanations describe model associations, never real-world causes.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ..database import utcnow
from .preprocessing import map_transformed_to_original

logger = logging.getLogger("predictiq.explainability")

CAUTION = (
    "Feature attributions describe how this model uses the inputs (association). They do not prove "
    "that a feature causes the outcome. Correlated features share or hide each other's importance."
)


def _family_label(method: str) -> str:
    return {
        "shap_tree": "SHAP TreeExplainer",
        "shap_linear": "SHAP LinearExplainer",
        "shap_kernel": "SHAP KernelExplainer",
        "permutation_importance": "Permutation importance",
        "model_feature_importance": "Model feature importance",
    }.get(method, method)


def _is_linear(model) -> bool:
    from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, RidgeClassifier, SGDClassifier, SGDRegressor

    return isinstance(model, (LogisticRegression, LinearRegression, Ridge, RidgeClassifier, SGDClassifier, SGDRegressor))


def _model_parts(bundle: dict[str, Any]):
    base = bundle["base_pipeline"]
    return base.named_steps["preprocess"], base.named_steps["model"]


def _safe_float(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(f) or np.isinf(f):
        return None
    return f


def _shap_matrix(bundle: dict[str, Any], Z: np.ndarray, background_Z: np.ndarray | None = None):
    """Return (sv, base_value, method) for the transformed matrix Z, or (None, None, None).

    For linear models the explainer needs a background matrix (the reference
distribution). Pass background_Z when Z holds only the rows to explain.
    """
    import shap

    _, model = _model_parts(bundle)
    task_type = bundle["task_type"]
    try:
        if hasattr(model, "feature_importances_") or type(model).__name__ in {
            "XGBClassifier",
            "XGBRegressor",
            "LGBMClassifier",
            "LGBMRegressor",
            "DecisionTreeClassifier",
            "DecisionTreeRegressor",
            "RandomForestClassifier",
            "RandomForestRegressor",
            "ExtraTreesClassifier",
            "ExtraTreesRegressor",
            "HistGradientBoostingClassifier",
            "HistGradientBoostingRegressor",
        }:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(Z)
            base_value = explainer.expected_value
            if base_value is not None and not isinstance(base_value, (int, float)):
                try:
                    base_value = np.asarray(base_value).ravel().tolist()
                except Exception:
                    base_value = None
            return sv, base_value, "shap_tree"
        if _is_linear(model):
            masker_source = background_Z if background_Z is not None else Z
            masker = masker_source if masker_source.shape[0] <= 100 else shap.sample(masker_source, 100, random_state=42)
            explainer = shap.LinearExplainer(model, masker)
            sv = explainer.shap_values(Z)
            return sv, explainer.expected_value, "shap_linear"
    except Exception as exc:  # pragma: no cover - depends on SHAP/model version combinations
        logger.warning("SHAP primary explainer failed: %s", exc)
    return None, None, None


def _global_importance_from_sv(sv: Any) -> np.ndarray | None:
    try:
        if isinstance(sv, list):
            return np.mean([np.abs(np.asarray(a)).mean(axis=0) for a in sv], axis=0)
        arr = np.asarray(sv)
        if arr.ndim == 3:
            # Usually (n_samples, n_features, n_classes). Detect class axis robustly.
            if arr.shape[0] < arr.shape[2] and arr.shape[1] != arr.shape[0]:
                arr = np.moveaxis(arr, 0, -1)
            return np.abs(arr).mean(axis=0).mean(axis=-1)
        if arr.ndim == 2:
            return np.abs(arr).mean(axis=0)
        return None
    except Exception:
        return None


def _permutation_global(bundle: dict[str, Any], X_bg: pd.DataFrame) -> dict[str, float] | None:
    try:
        from sklearn.inspection import permutation_importance

        y_bg = bundle.get("background_y")
        if y_bg is None or len(X_bg) < 10:
            return None
        scoring = "accuracy" if bundle["task_type"] == "classification" else "r2"
        result = permutation_importance(
            bundle["base_pipeline"], X_bg, np.asarray(y_bg), scoring=scoring, n_repeats=3, random_state=int(bundle.get("seed", 42)), n_jobs=1
        )
        return {col: float(result.importances_mean[i]) for i, col in enumerate(X_bg.columns)}
    except Exception as exc:  # pragma: no cover
        logger.warning("Permutation importance failed: %s", exc)
        return None


def compute_global_explanation(bundle: dict[str, Any]) -> dict[str, Any]:
    X_bg: pd.DataFrame = bundle["background"]
    feature_columns: list[str] = list(bundle["feature_columns"])
    display_names: dict[str, str] = bundle.get("display_names", {})
    preprocess, _ = _model_parts(bundle)
    n = int(len(X_bg))
    method: str | None = None
    per_original: dict[str, float] = {}

    try:
        Z = preprocess.transform(X_bg)
        sv, _base, method = _shap_matrix(bundle, Z)
        if sv is not None:
            imp_transformed = _global_importance_from_sv(sv)
            if imp_transformed is not None and len(imp_transformed) == Z.shape[1]:
                names = [str(x) for x in preprocess.get_feature_names_out()]
                mapped = map_transformed_to_original(names, feature_columns)
                for orig, value in zip(mapped, imp_transformed):
                    per_original[orig] = per_original.get(orig, 0.0) + float(value)
    except Exception as exc:  # pragma: no cover
        logger.warning("Global SHAP computation failed: %s", exc)
        method = None

    if not per_original:
        perm = _permutation_global(bundle, X_bg)
        if perm is not None and any(v > 0 for v in perm.values()):
            method = "permutation_importance"
            per_original = perm
        else:
            # Last resort: model-provided feature importance on raw feature names if single-block.
            return {
                "method": "unavailable",
                "method_label": "Unavailable",
                "features": [],
                "sample_size": n,
                "caution": CAUTION,
                "message": "Feature importance could not be computed for this model.",
                "generated_at": utcnow().isoformat() + "Z",
            }

    positive_total = sum(max(0.0, v) for v in per_original.values())
    rows = []
    for feature, value in per_original.items():
        share = (max(0.0, value) / positive_total * 100.0) if positive_total > 0 else 0.0
        rows.append(
            {
                "feature": feature,
                "display_name": display_names.get(feature, feature),
                "importance": round(float(value), 6),
                "share_pct": round(float(share), 2),
            }
        )
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return {
        "method": method,
        "method_label": _family_label(method or ""),
        "features": rows[:25],
        "sample_size": n,
        "caution": CAUTION,
        "generated_at": utcnow().isoformat() + "Z",
    }


def _local_contributions_from_row(bundle: dict[str, Any], raw_row: pd.DataFrame, predicted_class_idx: int | None) -> dict[str, Any]:
    import shap

    preprocess, model = _model_parts(bundle)
    task_type = bundle["task_type"]
    n_classes = len(bundle.get("classes") or [])
    feature_columns: list[str] = list(bundle["feature_columns"])
    display_names: dict[str, str] = bundle.get("display_names", {})
    Z = preprocess.transform(raw_row)
    names = [str(x) for x in preprocess.get_feature_names_out()]
    mapped = map_transformed_to_original(names, feature_columns)
    n_features = Z.shape[1]
    contributions_t = None
    base_value = None
    method = None
    flip_binary_base = False

    # Linear explainers must use the training background as the reference, not the
    # single row being explained (that would give zero contributions).
    background_Z = None
    background = bundle.get("background")
    if background is not None:
        try:
            background_Z = preprocess.transform(background)
        except Exception:
            background_Z = None
    sv, base_value, method = _shap_matrix(bundle, Z, background_Z=background_Z)
    if sv is not None:
        try:
            if isinstance(sv, list):
                if task_type == "classification" and predicted_class_idx is not None:
                    contributions_t = np.asarray(sv[predicted_class_idx], dtype=float).reshape(-1)
                else:
                    contributions_t = np.asarray(sv[0], dtype=float).reshape(-1)
            else:
                arr = np.asarray(sv, dtype=float)
                if arr.ndim == 3:
                    if arr.shape[0] == 1:
                        contributions_t = arr[0, :, predicted_class_idx if predicted_class_idx is not None else 0]
                    elif arr.shape[2] == 1:
                        contributions_t = arr[:, 0, 0]
                    else:
                        # (n_features, n_classes) or similar
                        contributions_t = arr[:, predicted_class_idx if predicted_class_idx is not None else 0]
                elif arr.ndim == 2:
                    if arr.shape[0] == 1:
                        contributions_t = arr[0]
                    else:
                        contributions_t = arr[:, 0]
                else:
                    contributions_t = arr.reshape(-1)
                if task_type == "classification" and n_classes == 2 and predicted_class_idx == 0 and np.ndim(sv) == 2:
                    # 2-D output for binary models refers to the positive class; flip sign for class 0.
                    contributions_t = -contributions_t
                    flip_binary_base = True
        except Exception:
            contributions_t = None
            method = None
    if contributions_t is None or len(contributions_t) != n_features:
        # Model-agnostic KernelExplainer fallback on raw features.
        try:
            bg_raw = bundle["background"].head(12)
            if task_type == "classification":
                idx = int(predicted_class_idx or 0)
                f = lambda data: bundle["base_pipeline"].predict_proba(data)[:, idx]
            else:
                f = lambda data: bundle["base_pipeline"].predict(data).astype(float)
            explainer = shap.KernelExplainer(f, bg_raw)
            sv_k = explainer.shap_values(raw_row, nsamples=60, silent=True)
            contributions_t = np.asarray(sv_k, dtype=float).reshape(-1)
            base_value = explainer.expected_value
            mapped = list(feature_columns)
            method = "shap_kernel"
            if len(contributions_t) != len(feature_columns):
                return _unavailable_local(feature_columns, display_names)
        except Exception as exc:  # pragma: no cover
            logger.warning("Local SHAP failed: %s", exc)
            return _unavailable_local(feature_columns, display_names)

    grouped: dict[str, float] = {}
    for orig, value in zip(mapped, contributions_t):
        grouped[orig] = grouped.get(orig, 0.0) + float(value)
    rows = []
    for feature, value in grouped.items():
        raw_value = raw_row.iloc[0][feature] if feature in raw_row.columns else None
        if isinstance(raw_value, (np.generic,)):
            raw_value = raw_value.item()
        if isinstance(raw_value, float) and np.isnan(raw_value):
            raw_value = None
        rows.append(
            {
                "feature": feature,
                "display_name": display_names.get(feature, feature),
                "value": raw_value if isinstance(raw_value, (int, float, str, bool)) or raw_value is None else str(raw_value),
                "contribution": round(float(value), 6),
                "direction": "positive" if value >= 0 else "negative",
            }
        )
    rows.sort(key=lambda r: abs(r["contribution"]), reverse=True)
    base_out = base_value
    if isinstance(base_value, (list, np.ndarray)):
        try:
            arr = np.asarray(base_value, dtype=float).reshape(-1)
            if task_type == "classification" and predicted_class_idx is not None and len(arr) > int(predicted_class_idx):
                base_out = float(arr[int(predicted_class_idx)])
            else:
                base_out = float(arr.ravel()[0])
        except Exception:
            base_out = None
    if flip_binary_base and _safe_float(base_out) is not None:
        # The base value refers to the positive class too, so flip it with the contributions.
        base_out = -float(base_out)
    return {
        "method": method,
        "method_label": _family_label(method or ""),
        "space": "log_odds" if task_type == "classification" else "target_units",
        "base_value": round(float(base_out), 6) if base_out is not None and _safe_float(base_out) is not None else None,
        "contributions": rows[:30],
        "caution": CAUTION,
    }


def _unavailable_local(feature_columns: list[str], display_names: dict[str, str]) -> dict[str, Any]:
    return {
        "method": "unavailable",
        "method_label": "Unavailable",
        "base_value": None,
        "contributions": [],
        "caution": CAUTION,
        "message": "A local explanation could not be computed for this prediction.",
    }


def explain_local(bundle: dict[str, Any], raw_row: pd.DataFrame, predicted_class_idx: int | None = None) -> dict[str, Any]:
    result = _local_contributions_from_row(bundle, raw_row, predicted_class_idx)
    return result
