"""Fairness and bias checks: per-group metrics on the held-out test set (blueprint 11.9)."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score

FAIRNESS_NOTE = (
    "Per-group metrics depend on context and on how groups are defined. A missing disparity flag is not proof of "
    "fairness, and the presence of a disparity flag is not proof of discrimination. High-stakes uses (hiring, credit, "
    "healthcare, education) need human review."
)
HIGH_STAKES_RE = re.compile(r"(hiring|applicant|credit|loan|health|medical|diagnosis|education|admission|grade|recidivism|bail)", re.I)


def _safe(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(f) or np.isinf(f):
        return None
    return round(f, 6)


def compute_fairness(
    test_full_df: pd.DataFrame,
    sensitive_columns: list[str],
    task_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[Any] | None,
    target_column: str,
) -> dict[str, Any]:
    n_classes = len(classes or [])
    columns_out: list[dict[str, Any]] = []
    high_stakes = bool(HIGH_STAKES_RE.search(target_column) or any(HIGH_STAKES_RE.search(c) for c in sensitive_columns))
    for col in sensitive_columns:
        if col not in test_full_df.columns or col == target_column:
            continue
        values = test_full_df[col].reset_index(drop=True)
        labels = values.map(lambda v: "Missing" if pd.isna(v) or str(v).strip() == "" else str(v))
        counts = labels.value_counts()
        groups_out: list[dict[str, Any]] = []
        for group in counts.index[:20]:
            mask = (labels == group).to_numpy()
            n = int(mask.sum())
            if n == 0:
                continue
            yt = np.asarray(y_true)[mask]
            yp = np.asarray(y_pred)[mask]
            entry: dict[str, Any] = {"group": str(group), "count": n, "small_group": n < 10}
            if task_type == "classification":
                entry["accuracy"] = _safe(accuracy_score(yt, yp))
                if n_classes == 2:
                    pos = 1
                    tp = int(((yt == pos) & (yp == pos)).sum())
                    fn = int(((yt == pos) & (yp != pos)).sum())
                    fp = int(((yt != pos) & (yp == pos)).sum())
                    tn = int(((yt != pos) & (yp != pos)).sum())
                    entry["selection_rate"] = _safe((tp + fp) / n)
                    entry["recall"] = _safe(tp / (tp + fn)) if (tp + fn) > 0 else None
                    entry["precision"] = _safe(tp / (tp + fp)) if (tp + fp) > 0 else None
                    entry["false_positive_rate"] = _safe(fp / (fp + tn)) if (fp + tn) > 0 else None
                    entry["true_positive_count"] = tp
                    entry["actual_positive_count"] = tp + fn
                else:
                    recalls = []
                    for c in range(n_classes):
                        actual = (yt == c).sum()
                        if actual > 0:
                            recalls.append(float(((yt == c) & (yp == c)).sum()) / float(actual))
                    entry["macro_recall"] = _safe(np.mean(recalls)) if recalls else None
            else:
                residuals = np.asarray(y_pred, dtype=float)[mask] - np.asarray(y_true, dtype=float)[mask]
                entry["mae"] = _safe(np.mean(np.abs(residuals)))
                entry["rmse"] = _safe(np.sqrt(np.mean(residuals**2)))
                entry["mean_residual"] = _safe(np.mean(residuals))
            groups_out.append(entry)

        disparity: dict[str, Any] = {}
        if task_type == "classification":
            key = "selection_rate" if n_classes == 2 else "accuracy"
            eligible = [g for g in groups_out if g["count"] >= 10 and g.get(key) is not None]
            if len(eligible) >= 2:
                vals = [g[key] for g in eligible]
                disparity[key] = {
                    "min": _safe(min(vals)),
                    "max": _safe(max(vals)),
                    "ratio": _safe(min(vals) / max(vals)) if max(vals) > 0 else None,
                    "difference": _safe(max(vals) - min(vals)),
                }
            if n_classes == 2:
                rec_eligible = [g for g in groups_out if g.get("actual_positive_count", 0) >= 10 and g.get("recall") is not None]
                if len(rec_eligible) >= 2:
                    vals = [g["recall"] for g in rec_eligible]
                    disparity["recall"] = {
                        "min": _safe(min(vals)),
                        "max": _safe(max(vals)),
                        "ratio": _safe(min(vals) / max(vals)) if max(vals) > 0 else None,
                        "difference": _safe(max(vals) - min(vals)),
                    }
        else:
            eligible = [g for g in groups_out if g["count"] >= 10 and g.get("mae") is not None]
            if len(eligible) >= 2:
                vals = [g["mae"] for g in eligible]
                disparity["mae"] = {"min": _safe(min(vals)), "max": _safe(max(vals)), "ratio": _safe(min(vals) / max(vals)) if max(vals) > 0 else None}
        columns_out.append(
            {
                "column": col,
                "groups": groups_out,
                "disparity": disparity,
                "small_groups": [g["group"] for g in groups_out if g["small_group"]],
            }
        )
    return {"columns": columns_out, "note": FAIRNESS_NOTE, "high_stakes_caution": high_stakes}
