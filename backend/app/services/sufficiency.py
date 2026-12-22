"""Data-sufficiency rules: warn or refuse before training (blueprint 11.1)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..config import get_settings
from .profiling import schema_column


def check_sufficiency(
    typed_df: pd.DataFrame,
    schema: dict[str, Any],
    target_column: str,
    task_type: str,
    feature_columns: list[str],
    *,
    acknowledge_imbalance: bool = False,
) -> dict[str, Any]:
    settings = get_settings()
    threshold_row_min = 50
    threshold_warn_rows = 300
    refusals: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []

    target_schema = schema_column(schema, target_column)
    if target_schema is None:
        refusals.append({"code": "TARGET_NOT_FOUND", "message": f"Target column '{target_column}' was not found in the dataset."})
        return {"ok": False, "refusals": refusals, "warnings": warnings, "summary": {}}
    if task_type not in ("classification", "regression"):
        refusals.append(
            {
                "code": "UNSUPPORTED_TASK",
                "message": f"Task type '{task_type}' is not available in v1.0. Supported tasks are classification and regression.",
            }
        )
        return {"ok": False, "refusals": refusals, "warnings": warnings, "summary": {}}
    if target_schema["dtype"] in ("identifier", "empty", "constant", "text", "datetime", "mixed"):
        if target_schema["dtype"] == "constant":
            refusals.append({"code": "TARGET_SINGLE_CLASS", "message": "The target has only one value. A model cannot learn differences."})
        elif target_schema["dtype"] == "text":
            refusals.append({"code": "TARGET_UNSUITABLE", "message": "The target is high-cardinality text. Use a categorical, boolean or numeric column as target."})
        elif target_schema["dtype"] == "datetime":
            refusals.append({"code": "TARGET_UNSUITABLE", "message": "Datetime targets are not supported in v1.0. Time-series forecasting is planned for v2."})
        elif target_schema["dtype"] == "identifier":
            refusals.append({"code": "TARGET_UNSUITABLE", "message": "The target looks like an identifier. Choose a real outcome column."})
        elif target_schema["dtype"] == "empty":
            refusals.append({"code": "TARGET_ALL_MISSING", "message": "The target column has no values."})
        else:
            refusals.append({"code": "TARGET_UNSUITABLE", "message": "The target has mixed types that cannot be used."})

    if target_column not in typed_df.columns:
        refusals.append({"code": "TARGET_NOT_FOUND", "message": "Target column is missing from the dataset."})
        return {"ok": False, "refusals": refusals, "warnings": warnings, "summary": {}}

    total_rows = int(len(typed_df))
    target_series = typed_df[target_column]
    missing_target = int(target_series.isna().sum())
    missing_target_pct = 100.0 * missing_target / max(1, total_rows)
    usable = typed_df[target_series.notna()].copy()
    n = int(len(usable))

    if missing_target_pct > 40:
        refusals.append(
            {
                "code": "TARGET_MISSING",
                "message": f"{missing_target_pct:.1f}% of target values are missing (limit is 40%). Fix the target column before training.",
            }
        )
    elif missing_target_pct > 5:
        warnings.append(
            {
                "code": "TARGET_MISSING",
                "message": f"{missing_target_pct:.1f}% of target values are missing. {missing_target} row(s) will be dropped from training and evaluation.",
            }
        )

    if n < threshold_row_min:
        refusals.append(
            {
                "code": "TOO_FEW_ROWS",
                "message": f"Only {n} usable row(s) after handling missing targets. At least {threshold_row_min} rows are required.",
            }
        )
    elif n < threshold_warn_rows:
        warnings.append(
            {
                "code": "SMALL_DATASET",
                "message": f"Only {n} usable rows. Results may be unstable; cross-validation and the held-out test set are used, but treat metrics with caution.",
            }
        )

    class_info: dict[str, Any] = {}
    if task_type == "classification":
        y = usable[target_column]
        if y.dtype.kind == "f" and np.all(np.abs(y.to_numpy(dtype=float) - np.round(y.to_numpy(dtype=float))) < 1e-9):
            y = y.round().astype(int)
        y_str = y.astype(object).map(lambda v: str(int(v)) if isinstance(v, (float, np.floating)) and float(v).is_integer() else str(v))
        counts = y_str.value_counts()
        n_classes = int(len(counts))
        class_info = {"n_classes": n_classes, "counts": {str(k): int(v) for k, v in counts.items()}}
        if n_classes < 2:
            refusals.append({"code": "TARGET_SINGLE_CLASS", "message": "The target has only one class among usable rows. A classifier cannot learn anything."})
        else:
            if n_classes > 50:
                warnings.append({"code": "MANY_CLASSES", "message": f"The target has {n_classes} classes (more than 50). Results may be weak."})
            minority = int(counts.min())
            minority_pct = 100.0 * minority / max(1, n)
            class_info.update({"minority_count": minority, "minority_pct": round(minority_pct, 3)})
            if minority < 10:
                refusals.append(
                    {
                        "code": "RARE_CLASS",
                        "message": f"The smallest class has only {minority} row(s). At least 10 rows per class are required. Collect more data or merge rare classes in Data Cleaning.",
                    }
                )
            elif minority_pct < 1.0 and not acknowledge_imbalance:
                refusals.append(
                    {
                        "code": "SEVERE_IMBALANCE",
                        "message": f"The smallest class is {minority_pct:.2f}% of rows. Confirm an imbalance-aware strategy (class weights and F1-macro) to continue.",
                    }
                )
            elif minority_pct < 10.0:
                warnings.append(
                    {
                        "code": "CLASS_IMBALANCE",
                        "message": f"The smallest class is {minority_pct:.2f}% of rows. The platform will use F1-macro as the primary metric and class weights where supported.",
                    }
                )
            if n < threshold_warn_rows or minority < 30:
                warnings.append(
                    {
                        "code": "SMALL_CLASSES",
                        "message": f"Dataset has {n} rows with {minority} rows in the smallest class. Consider more data for stable estimates.",
                    }
                )
    else:
        y_num = pd.to_numeric(usable[target_column], errors="coerce")
        if int(y_num.isna().sum()) > 0.4 * max(1, n):
            refusals.append({"code": "TARGET_NOT_NUMERIC", "message": "The regression target has many non-numeric values."})
        else:
            variance = float(np.nanvar(y_num.to_numpy(dtype=float)))
            class_info = {"target_std": round(float(np.sqrt(variance)), 6) if np.isfinite(variance) else None}
            if not np.isfinite(variance) or variance == 0:
                refusals.append({"code": "TARGET_CONSTANT", "message": "The regression target has no variation. There is nothing to predict."})

    usable_features = [f for f in feature_columns if f in usable.columns and f != target_column]
    # Drop features that are entirely missing.
    usable_features = [f for f in usable_features if usable[f].notna().any()]
    n_features = len(usable_features)
    if n_features == 0:
        refusals.append(
            {
                "code": "NO_USABLE_FEATURES",
                "message": "No usable feature columns remain after excluding identifiers, constants, sensitive and empty columns.",
            }
        )
    elif n > 0:
        if n_features > n:
            refusals.append(
                {
                    "code": "TOO_MANY_FEATURES",
                    "message": f"{n_features} features for {n} rows. There are more features than rows; reduce columns before training.",
                }
            )
        elif n_features > n / 10:
            warnings.append(
                {
                    "code": "FEATURE_RATIO",
                    "message": f"{n_features} features for {n} rows (more than 1 feature per 10 rows). Overfitting risk is high.",
                }
            )

    for feature in feature_columns:
        if feature == target_column or feature not in usable.columns:
            continue
        missing_pct = 100.0 * float(usable[feature].isna().mean())
        if missing_pct > 40:
            warnings.append(
                {
                    "code": "FEATURE_MISSING",
                    "column": feature,
                    "message": f"Feature '{feature}' has {missing_pct:.1f}% missing values. Imputation is applied, but consider dropping it in Data Cleaning.",
                }
            )

    if n > 0 and target_column in usable.columns:
        # Rows remaining after also dropping fully empty feature rows.
        pass

    summary = {
        "input_rows": total_rows,
        "usable_rows": n,
        "dropped_target_missing": missing_target,
        "features_used": n_features,
        "features": usable_features,
        "task_type": task_type,
        **class_info,
        "thresholds": {"min_rows": threshold_row_min, "warn_rows": threshold_warn_rows},
        "max_rows": settings.max_rows,
    }
    return {"ok": len(refusals) == 0, "refusals": refusals, "warnings": warnings, "summary": summary, "usable_features": usable_features}
