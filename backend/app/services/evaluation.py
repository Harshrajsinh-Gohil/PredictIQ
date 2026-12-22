"""Model evaluation metrics, curves and confidence intervals (blueprint 11.2).

All numbers are computed from real predictions. Curves are thinned to a
bounded number of points for storage and display.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

MAX_CURVE_POINTS = 100
MAX_SCATTER_POINTS = 300


def _round(value: Any, digits: int = 6) -> Any:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, digits)


def _thin_curve(x: np.ndarray, y: np.ndarray, extra: np.ndarray | None = None) -> dict[str, list]:
    n = len(x)
    if n > MAX_CURVE_POINTS:
        idx = np.unique(np.linspace(0, n - 1, MAX_CURVE_POINTS).astype(int))
    else:
        idx = np.arange(n)
    result = {"x": [_round(x[i]) for i in idx], "y": [_round(y[i]) for i in idx]}
    if extra is not None:
        result["threshold"] = [_round(extra[i]) for i in idx]
    return result


def primary_metric_for(task_type: str, y: np.ndarray, n_classes: int) -> tuple[str, str]:
    """Documented primary metric choice used for tuning and model selection."""
    if task_type == "classification":
        if len(y) == 0:
            return "accuracy", "Accuracy is used because the dataset is balanced."
        counts = np.bincount(y.astype(int), minlength=n_classes)
        present = counts[counts > 0]
        minority = float(present.min()) / max(1, len(y)) if len(present) else 1.0
        if minority < 0.10 or n_classes > 2:
            return (
                "f1_macro",
                f"F1-macro is used because the dataset is imbalanced or multiclass (smallest class is {minority * 100:.1f}% of rows). Accuracy alone would hide poor minority-class performance.",
            )
        return "accuracy", "Accuracy is used because classes are reasonably balanced (each class is at least 10% of rows)."
    return "r2", "R² is used for model selection; MAE and RMSE are reported alongside it."


def metric_higher_is_better(metric: str) -> bool:
    return metric not in ("rmse", "mae", "mse", "log_loss", "mape", "medae", "brier")


def _roc_pr_curves(y_true: np.ndarray, proba: np.ndarray, n_classes: int) -> tuple[dict, dict]:
    roc_data: dict[str, Any] = {"type": "binary" if n_classes == 2 else "one_vs_rest", "curves": []}
    pr_data: dict[str, Any] = {"type": "binary" if n_classes == 2 else "one_vs_rest", "curves": []}
    try:
        if n_classes == 2:
            p = proba[:, 1]
            fpr, tpr, thr = roc_curve(y_true, p)
            roc_data["curves"].append({**_thin_curve(fpr, tpr, thr), "label": "positive class", "auc": _round(roc_auc_score(y_true, p))})
            prec, rec, th = precision_recall_curve(y_true, p)
            pr_data["curves"].append(
                {**_thin_curve(rec, prec, th if len(th) == len(rec) else None), "label": "positive class", "ap": _round(average_precision_score(y_true, p))}
            )
        else:
            for c in range(n_classes):
                y_bin = (y_true == c).astype(int)
                p = proba[:, c]
                if y_bin.min() == y_bin.max():
                    continue
                fpr, tpr, thr = roc_curve(y_bin, p)
                roc_data["curves"].append(
                    {**_thin_curve(fpr, tpr, thr), "label": f"class {c}", "class_index": c, "auc": _round(roc_auc_score(y_bin, p))}
                )
                prec, rec, th = precision_recall_curve(y_bin, p)
                pr_data["curves"].append(
                    {
                        **_thin_curve(rec, prec, th if len(th) == len(rec) else None),
                        "label": f"class {c}",
                        "class_index": c,
                        "ap": _round(average_precision_score(y_bin, p)),
                    }
                )
    except Exception:
        pass
    return roc_data, pr_data


def _calibration_curve(y_true: np.ndarray, proba: np.ndarray, n_classes: int, n_bins: int = 10) -> dict[str, Any]:
    bins_out: list[dict[str, Any]] = []
    try:
        if n_classes == 2:
            confidence = proba[:, 1]
            outcome = y_true.astype(float)
            kind = "binary"
        else:
            confidence = proba.max(axis=1)
            outcome = (proba.argmax(axis=1) == y_true).astype(float)
            kind = "confidence"
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        for i in range(n_bins):
            lo, hi = edges[i], edges[i + 1]
            mask = (confidence >= lo) & (confidence <= hi if i == n_bins - 1 else confidence < hi)
            count = int(mask.sum())
            if count == 0:
                continue
            bins_out.append(
                {
                    "bin_low": round(float(lo), 2),
                    "bin_high": round(float(hi), 2),
                    "count": count,
                    "mean_predicted": _round(float(confidence[mask].mean())),
                    "fraction_positive": _round(float(outcome[mask].mean())),
                }
            )
    except Exception:
        pass
    return {"type": kind if bins_out else "binary", "bins": bins_out}


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray | None,
    n_classes: int,
    class_labels: list[Any] | None = None,
) -> tuple[dict[str, float | None], dict[str, Any]]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    labels = list(range(n_classes))
    metrics: dict[str, float | None] = {}
    metrics["accuracy"] = _round(accuracy_score(y_true, y_pred))
    metrics["balanced_accuracy"] = _round(balanced_accuracy_score(y_true, y_pred))
    metrics["precision_macro"] = _round(precision_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["precision_weighted"] = _round(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    metrics["recall_macro"] = _round(recall_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["recall_weighted"] = _round(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    metrics["f1_macro"] = _round(f1_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["f1_weighted"] = _round(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    extra: dict[str, Any] = {}
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    extra["confusion_matrix"] = {"labels": [str(c) for c in labels], "matrix": cm.astype(int).tolist()}
    report_rows = []
    prec, rec, f1, support = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0), recall_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    ), f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0), np.bincount(y_true, minlength=n_classes)
    for c in labels:
        report_rows.append(
            {
                "class_index": c,
                "label": str(class_labels[c]) if class_labels and c < len(class_labels) else str(c),
                "precision": _round(prec[c]),
                "recall": _round(rec[c]),
                "f1": _round(f1[c]),
                "support": int(support[c]),
            }
        )
    extra["per_class"] = report_rows

    if proba is not None:
        proba = np.asarray(proba, dtype=float)
        try:
            if n_classes == 2:
                metrics["roc_auc"] = _round(roc_auc_score(y_true, proba[:, 1]))
                metrics["pr_auc"] = _round(average_precision_score(y_true, proba[:, 1]))
                metrics["brier"] = _round(brier_score_loss(y_true, proba[:, 1]))
            else:
                present = np.unique(y_true)
                if len(present) == n_classes:
                    metrics["roc_auc"] = _round(roc_auc_score(y_true, proba, multi_class="ovr", average="weighted"))
                else:
                    metrics["roc_auc"] = None
                aps = []
                weights = []
                for c in range(n_classes):
                    y_bin = (y_true == c).astype(int)
                    if y_bin.min() != y_bin.max():
                        aps.append(average_precision_score(y_bin, proba[:, c]))
                        weights.append(y_bin.sum())
                metrics["pr_auc"] = _round(float(np.average(aps, weights=weights))) if aps else None
                onehot = np.eye(n_classes)[y_true]
                metrics["brier"] = _round(float(np.mean(np.sum((proba - onehot) ** 2, axis=1))))
            try:
                metrics["log_loss"] = _round(log_loss(y_true, np.clip(proba, 1e-15, 1 - 1e-15), labels=labels))
            except Exception:
                metrics["log_loss"] = None
        except Exception:
            metrics["roc_auc"] = metrics.get("roc_auc")
            metrics["pr_auc"] = metrics.get("pr_auc")
        roc_data, pr_data = _roc_pr_curves(y_true, proba, n_classes)
        extra["roc"] = roc_data
        extra["pr"] = pr_data
        extra["calibration"] = _calibration_curve(y_true, proba, n_classes)
    else:
        for key in ("roc_auc", "pr_auc", "log_loss", "brier"):
            metrics.setdefault(key, None)
    return metrics, extra


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[dict[str, float | None], dict[str, Any]]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    metrics: dict[str, float | None] = {}
    metrics["mae"] = _round(mean_absolute_error(y_true, y_pred))
    metrics["mse"] = _round(mean_squared_error(y_true, y_pred))
    metrics["rmse"] = _round(math.sqrt(mean_squared_error(y_true, y_pred)))
    metrics["r2"] = _round(r2_score(y_true, y_pred))
    metrics["medae"] = _round(median_absolute_error(y_true, y_pred))
    if len(y_true) and np.all(y_true != 0):
        metrics["mape"] = _round(mean_absolute_percentage_error(y_true, y_pred))
    else:
        metrics["mape"] = None

    extra: dict[str, Any] = {}
    n = len(y_true)
    if n > 0:
        step = max(1, n // MAX_SCATTER_POINTS)
        idx = np.arange(0, n, step)[:MAX_SCATTER_POINTS]
        extra["actual_vs_predicted"] = {
            "actual": [_round(y_true[i]) for i in idx],
            "predicted": [_round(y_pred[i]) for i in idx],
            "sampled": int(len(idx)),
            "total": int(n),
        }
        residuals = y_true - y_pred
        extra["residuals"] = {
            "predicted": [_round(y_pred[i]) for i in idx],
            "residual": [_round(residuals[i]) for i in idx],
            "mean": _round(float(np.mean(residuals))),
            "std": _round(float(np.std(residuals))),
            "sampled": int(len(idx)),
            "total": int(n),
        }
        # Error by target quartile range.
        try:
            edges = np.quantile(y_true, [0.0, 0.25, 0.5, 0.75, 1.0])
            edges = np.unique(edges)
            rows = []
            for i in range(len(edges) - 1):
                lo, hi = edges[i], edges[i + 1]
                mask = (y_true >= lo) & (y_true <= hi if i == len(edges) - 2 else y_true < hi)
                if mask.sum() == 0:
                    continue
                rows.append(
                    {
                        "range": f"{lo:.4g} to {hi:.4g}",
                        "count": int(mask.sum()),
                        "mae": _round(mean_absolute_error(y_true[mask], y_pred[mask])),
                        "rmse": _round(math.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))),
                    }
                )
            extra["error_by_range"] = rows
        except Exception:
            extra["error_by_range"] = []
    return metrics, extra


def primary_score(metric: str, y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None, n_classes: int) -> float:
    """Compute the primary metric (higher is better, except regression RMSE/MAE)."""
    y_true = np.asarray(y_true)
    if metric == "accuracy":
        return float(accuracy_score(y_true.astype(int), np.asarray(y_pred).astype(int)))
    if metric == "f1_macro":
        return float(f1_score(y_true.astype(int), np.asarray(y_pred).astype(int), average="macro", zero_division=0))
    if metric == "roc_auc":
        if proba is None:
            return float("nan")
        if n_classes == 2:
            return float(roc_auc_score(y_true.astype(int), proba[:, 1]))
        return float(roc_auc_score(y_true.astype(int), proba, multi_class="ovr", average="weighted"))
    if metric == "r2":
        return float(r2_score(y_true.astype(float), np.asarray(y_pred, dtype=float)))
    if metric == "neg_rmse":
        return -float(math.sqrt(mean_squared_error(y_true.astype(float), np.asarray(y_pred, dtype=float))))
    raise ValueError(f"Unknown primary metric: {metric}")


def _resample_metric(
    metric: str,
    task_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray | None,
    n_classes: int,
    idx: np.ndarray,
) -> float | None:
    yt = y_true[idx]
    if len(yt) < 2:
        return None
    if task_type == "classification":
        if len(np.unique(yt)) < 2:
            return None
        if metric == "roc_auc" and (proba is None or len(np.unique(yt)) < n_classes):
            return None
        try:
            return primary_score(metric, yt, np.asarray(y_pred)[idx], proba[idx] if proba is not None else None, n_classes)
        except Exception:
            return None
    try:
        return primary_score(metric, yt, np.asarray(y_pred)[idx], None, n_classes)
    except Exception:
        return None


def bootstrap_metric_ci(
    metric: str,
    task_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray | None,
    n_classes: int,
    *,
    n_boot: int = 300,
    seed: int = 42,
) -> tuple[float | None, float | None]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n < 10:
        return None, None
    rng = np.random.default_rng(seed)
    scores: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        score = _resample_metric(metric, task_type, y_true, y_pred, proba, n_classes, idx)
        if score is not None and not math.isnan(score):
            scores.append(score)
    if len(scores) < 20:
        return None, None
    low, high = np.percentile(scores, [2.5, 97.5])
    return _round(low), _round(high)


def bootstrap_difference_ci(
    metric: str,
    task_type: str,
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    proba_a: np.ndarray | None,
    proba_b: np.ndarray | None,
    n_classes: int,
    *,
    n_boot: int = 400,
    seed: int = 42,
    max_rows: int = 5000,
) -> tuple[float | None, float | None, int]:
    """Paired bootstrap CI for metric(A) - metric(B) on the same rows."""
    y_true = np.asarray(y_true)
    y_pred_a = np.asarray(y_pred_a)
    y_pred_b = np.asarray(y_pred_b)
    n = len(y_true)
    if n > max_rows:
        rng0 = np.random.default_rng(seed + 1)
        keep = np.sort(rng0.choice(n, size=max_rows, replace=False))
        y_true, y_pred_a, y_pred_b = y_true[keep], y_pred_a[keep], y_pred_b[keep]
        if proba_a is not None:
            proba_a = proba_a[keep]
        if proba_b is not None:
            proba_b = proba_b[keep]
        n = max_rows
    if n < 10:
        return None, None, n
    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        sa = _resample_metric(metric, task_type, y_true, y_pred_a, proba_a, n_classes, idx)
        sb = _resample_metric(metric, task_type, y_true, y_pred_b, proba_b, n_classes, idx)
        if sa is None or sb is None or math.isnan(sa) or math.isnan(sb):
            continue
        diffs.append(sa - sb)
    if len(diffs) < 20:
        return None, None, n
    low, high = np.percentile(diffs, [2.5, 97.5])
    return _round(low), _round(high), n
