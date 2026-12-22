"""Target-leakage and data-sanity checks (blueprint section 6.5)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .profiling import POST_OUTCOME_KEYWORDS, schema_column

NEAR_PERFECT_THRESHOLD = 0.98


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _single_feature_strength(df: pd.DataFrame, feature: str, target: pd.Series, task_type: str, classes: np.ndarray | None) -> float | None:
    """Return a single-feature predictive score in [0, 1] (higher = more suspicious)."""
    x = df[feature]
    mask = x.notna() & target.notna()
    if mask.sum() < 20:
        return None
    xv = x[mask]
    yv = target[mask]
    if task_type == "classification":
        if yv.nunique() < 2:
            return None
        majority = float(yv.value_counts(normalize=True).iloc[0])
        if _is_numeric(xv) and xv.nunique() > 20:
            try:
                bins = pd.qcut(xv, q=min(20, max(2, xv.nunique())), duplicates="drop")
            except Exception:
                return None
            grp = pd.DataFrame({"bin": bins, "y": yv}).groupby("bin", observed=True)["y"]
            preds = grp.transform(lambda s: s.value_counts().idxmax())
            purity = float((preds == yv).mean())
        elif xv.nunique() <= max(50, int(len(xv) * 0.5)):
            grp = pd.DataFrame({"x": xv.astype(str), "y": yv}).groupby("x", observed=True)["y"]
            preds = grp.transform(lambda s: s.value_counts().idxmax())
            purity = float((preds == yv).mean())
        else:
            return None
        if purity >= max(NEAR_PERFECT_THRESHOLD, majority + 0.03):
            return round(purity, 4)
        return None
    # Regression
    if _is_numeric(xv):
        if xv.nunique() < 3 or yv.nunique() < 3:
            return None
        corr = float(np.corrcoef(pd.to_numeric(xv, errors="coerce"), pd.to_numeric(yv, errors="coerce"))[0, 1]) if xv.std() > 0 and yv.std() > 0 else 0.0
        if np.isnan(corr):
            return None
        if abs(corr) >= NEAR_PERFECT_THRESHOLD:
            return round(abs(corr), 4)
        return None
    if xv.nunique() <= max(50, int(len(xv) * 0.5)):
        y_num = pd.to_numeric(yv, errors="coerce")
        if y_num.isna().any():
            return None
        frame = pd.DataFrame({"x": xv.astype(str), "y": y_num})
        means = frame.groupby("x", observed=True)["y"].transform("mean")
        sse = float(((frame["y"] - means) ** 2).sum())
        sst = float(((frame["y"] - frame["y"].mean()) ** 2).sum())
        if sst <= 0:
            return None
        r2 = 1.0 - sse / sst
        if r2 >= NEAR_PERFECT_THRESHOLD:
            return round(r2, 4)
    return None


def run_leakage_check(
    typed_df: pd.DataFrame,
    schema: dict[str, Any],
    profile: dict[str, Any],
    target_column: str,
    task_type: str,
    feature_columns: list[str] | None = None,
    *,
    group_column: str | None = None,
) -> dict[str, Any]:
    warnings: list[dict[str, Any]] = []
    target_col_schema = schema_column(schema, target_column)
    if target_col_schema is None or target_column not in typed_df.columns:
        return {"target": target_column, "task_type": task_type, "warnings": [], "checks_run": [], "error": "Target column not found."}

    all_features = [c for c in typed_df.columns if c != target_column]
    features = [f for f in (feature_columns or all_features) if f in typed_df.columns and f != target_column]
    rows = int(len(typed_df))
    checks_run = ["identifier_columns", "post_outcome_names", "single_feature_association", "duplicate_rows", "time_structure", "group_structure"]

    for col_schema in schema["columns"]:
        name = col_schema["name"]
        if name == target_column or name not in features:
            continue
        dtype = col_schema["dtype"]
        if dtype == "identifier" or (col_schema.get("unique_ratio", 0) > 0.98 and rows > 20 and dtype in ("text", "integer", "categorical")):
            warnings.append(
                {
                    "type": "identifier_feature",
                    "severity": "high",
                    "column": name,
                    "message": f"'{col_schema.get('display_name', name)}' looks like an identifier (nearly unique per row). It can memorise rows instead of learning patterns.",
                    "requires_acknowledgement": True,
                }
            )
            continue
        lower = name.lower()
        target_lower = target_column.lower()
        for keyword in POST_OUTCOME_KEYWORDS:
            if keyword in lower and keyword not in target_lower:
                warnings.append(
                    {
                        "type": "post_outcome_name",
                        "severity": "high",
                        "column": name,
                        "message": f"'{col_schema.get('display_name', name)}' has a name that suggests post-outcome information ('{keyword}'). Confirm it is known before the outcome happens.",
                        "requires_acknowledgement": True,
                    }
                )
                break

    # Single-feature association checks.
    target = typed_df[target_column]
    classes = None
    if task_type == "classification":
        target_for_check = target.astype(object).where(target.notna(), np.nan)
        target_for_check = target_for_check.map(lambda v: str(v) if pd.notna(v) else np.nan)
        classes = np.array(sorted(target_for_check.dropna().unique().tolist()))
    else:
        target_for_check = pd.to_numeric(target, errors="coerce")
    for feature in features:
        col_schema = schema_column(schema, feature) or {}
        if col_schema.get("dtype") in ("constant", "empty"):
            continue
        strength = _single_feature_strength(typed_df, feature, target_for_check, task_type, classes)
        if strength is not None:
            label = "accuracy" if task_type == "classification" else ("absolute correlation" if _is_numeric(typed_df[feature]) else "group-mean R²")
            warnings.append(
                {
                    "type": "single_feature_leak",
                    "severity": "high",
                    "column": feature,
                    "message": f"'{col_schema.get('display_name', feature)}' alone predicts the target with {label} {strength:.2%}. This is a strong sign of target leakage or a target derived from this column.",
                    "requires_acknowledgement": True,
                    "score": strength,
                }
            )

    # Duplicate rows.
    dup = int(typed_df.duplicated().sum())
    if dup > 0:
        warnings.append(
            {
                "type": "duplicate_rows",
                "severity": "medium",
                "column": None,
                "message": f"{dup} duplicate row(s) detected. After splitting, identical rows can appear in both training and test sets. Consider removing duplicates in Data Cleaning.",
                "requires_acknowledgement": True,
            }
        )

    # Time structure.
    datetime_cols = [c["name"] for c in schema["columns"] if c["dtype"] == "datetime" and c["name"] != target_column]
    if datetime_cols and task_type in ("classification", "regression"):
        warnings.append(
            {
                "type": "time_structure",
                "severity": "medium",
                "column": datetime_cols[0],
                "message": f"Dataset has datetime column(s) ({', '.join(datetime_cols[:3])}). Random splitting ignores time order. Time-ordered validation is planned for forecasting (v2); acknowledge this limitation or exclude date columns.",
                "requires_acknowledgement": True,
            }
        )

    # Group structure hints.
    group_candidates = profile.get("group_candidates", [])
    if group_candidates and not group_column:
        names = ", ".join(g["display_name"] for g in group_candidates[:4])
        warnings.append(
            {
                "type": "group_structure",
                "severity": "low",
                "column": group_candidates[0]["name"],
                "message": f"Columns such as {names} may identify repeated entities. If rows belong to the same entity, choose a group column in Training Setup so the same entity does not appear in both training and test data.",
                "requires_acknowledgement": False,
            }
        )
    if group_column and schema_column(schema, group_column):
        warnings.append(
            {
                "type": "group_split_enabled",
                "severity": "info",
                "column": group_column,
                "message": f"Group-aware splitting is enabled on '{group_column}'. Groups are kept entirely in one split.",
                "requires_acknowledgement": False,
            }
        )

    return {
        "target": target_column,
        "task_type": task_type,
        "warnings": warnings,
        "checks_run": checks_run,
        "threshold": NEAR_PERFECT_THRESHOLD,
    }
