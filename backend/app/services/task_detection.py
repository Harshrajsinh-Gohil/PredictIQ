"""Task and target suggestions with visible reasons (blueprint section 6.3).

The system only suggests. The user confirms task and target before training.
"""
from __future__ import annotations

from typing import Any

TARGET_HINT_WORDS = ("target", "label", "class", "outcome", "churn", "survived", "species", "quality", "price", "sales", "score", "y")


def supported_task_types() -> list[str]:
    return ["classification", "regression"]


def suggest_tasks(schema: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    rows = int(schema.get("row_count", 0))
    suggestions: list[dict[str, Any]] = []
    datetime_cols = [c["name"] for c in schema["columns"] if c["dtype"] == "datetime"]

    for col in schema["columns"]:
        name = col["name"]
        dtype = col["dtype"]
        distinct = int(col.get("distinct_count", 0))
        ratio = distinct / rows if rows else 0.0
        lower = name.lower()
        hint = any(word == lower or lower.endswith("_" + word) or word in lower.split("_") for word in TARGET_HINT_WORDS)

        # Classification
        if dtype in ("categorical", "boolean"):
            if distinct < 2:
                continue
            if distinct > 50:
                suggestions.append(
                    {
                        "task_type": "classification",
                        "target_column": name,
                        "display_name": col.get("display_name", name),
                        "supported": True,
                        "score": 0.35,
                        "reasons": [f"{distinct} distinct categories is high for classification; consider regrouping categories."],
                        "notes": ["More than 50 classes: the model is likely to be weak or slow."],
                    }
                )
            else:
                score = 0.75 + (0.1 if hint else 0.0) + (0.05 if dtype == "boolean" else 0.0) - (0.2 if distinct > 20 else 0.0)
                reasons = [f"Column is {dtype} with {distinct} distinct values.", "Categorical targets suit classification."]
                if hint:
                    reasons.append("Column name looks like a target.")
                suggestions.append(
                    {
                        "task_type": "classification",
                        "target_column": name,
                        "display_name": col.get("display_name", name),
                        "supported": True,
                        "score": round(min(score, 0.95), 2),
                        "reasons": reasons,
                        "notes": ["Ordinal targets are treated as multiclass."] if distinct > 2 else [],
                    }
                )
        elif dtype == "integer":
            if 2 <= distinct <= 20 and ratio <= 0.2:
                score = 0.6 + (0.12 if hint else 0.0)
                reasons = [f"Integer column with only {distinct} distinct values.", "Integer-coded classes are treated as classification; confirm this is intended."]
                suggestions.append(
                    {
                        "task_type": "classification",
                        "target_column": name,
                        "display_name": col.get("display_name", name),
                        "supported": True,
                        "score": round(min(score, 0.9), 2),
                        "reasons": reasons,
                        "notes": [],
                    }
                )
            elif distinct > 20 and ratio > 0.05 and not col.get("sensitive"):
                score = 0.66 + (0.12 if hint else 0.0)
                suggestions.append(
                    {
                        "task_type": "regression",
                        "target_column": name,
                        "display_name": col.get("display_name", name),
                        "supported": True,
                        "score": round(min(score, 0.9), 2),
                        "reasons": [f"Integer column with {distinct} distinct values and {ratio * 100:.0f}% unique values.", "Continuous-style numeric targets suit regression."],
                        "notes": [],
                    }
                )
        elif dtype == "number":
            if distinct > 1 and not col.get("sensitive"):
                if distinct > 20 and ratio > 0.01:
                    score = 0.72 + (0.12 if hint else 0.0)
                    suggestions.append(
                        {
                            "task_type": "regression",
                            "target_column": name,
                            "display_name": col.get("display_name", name),
                            "supported": True,
                            "score": round(min(score, 0.93), 2),
                            "reasons": [f"Continuous numeric column with {distinct:,} distinct values.", "Regression predicts a numeric value."],
                            "notes": [],
                        }
                    )
                else:
                    suggestions.append(
                        {
                            "task_type": "classification",
                            "target_column": name,
                            "display_name": col.get("display_name", name),
                            "supported": True,
                            "score": 0.45,
                            "reasons": [f"Numeric column with only {distinct} distinct values.", "Could be a regression target or binned classes; confirm the intended task."],
                            "notes": [],
                        }
                    )

    suggestions.sort(key=lambda s: s["score"], reverse=True)

    # Forecasting hint (v2, not supported in v1).
    forecast_hint = None
    numeric_cols = [c for c in schema["columns"] if c["dtype"] in ("integer", "number") and not c.get("sensitive")]
    if datetime_cols and numeric_cols:
        best = next((s for s in suggestions if s["task_type"] == "regression"), None)
        forecast_hint = {
            "task_type": "forecasting",
            "target_column": best["target_column"] if best else numeric_cols[0]["name"],
            "display_name": (best["display_name"] if best else numeric_cols[0].get("display_name", numeric_cols[0]["name"])),
            "supported": False,
            "score": 0.5,
            "reasons": [
                f"Dataset has a datetime column ({', '.join(datetime_cols[:3])}) and numeric columns.",
                "Time-series forecasting is planned for v2. You can still train a classification or regression model on this dataset.",
            ],
            "notes": ["Forecasting is not available in v1.0."],
        }

    # De-duplicate by (task_type, target_column)
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, Any]] = []
    for item in suggestions:
        key = (item["task_type"], item["target_column"])
        if key not in seen:
            seen.add(key)
            unique.append(item)

    return {
        "suggestions": unique[:12],
        "forecast_hint": forecast_hint,
        "datetime_columns": datetime_cols,
        "supported_tasks": supported_task_types(),
        "note": "The system only suggests. Review and confirm the task and target before training.",
    }


def feature_selection(
    schema: dict[str, Any],
    target_column: str,
    *,
    exclude_columns: list[str] | None = None,
    include_sensitive: bool = False,
    include_high_cardinality: bool = False,
    include_identifiers: bool = False,
) -> dict[str, Any]:
    """Return usable feature columns and excluded columns with reasons."""
    exclude_set = set(exclude_columns or [])
    features: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for col in schema["columns"]:
        name = col["name"]
        display = col.get("display_name", name)
        if name == target_column:
            continue
        dtype = col["dtype"]
        reason = None
        if name in exclude_set:
            reason = "Excluded by the user."
        elif dtype in ("identifier", "constant", "empty"):
            if dtype == "identifier" and include_identifiers:
                reason = None
            else:
                reason = {
                    "identifier": "Identifier-like column; excluded automatically to prevent leakage.",
                    "constant": "Constant column; it carries no information.",
                    "empty": "Column has no values.",
                }[dtype]
        elif dtype == "text":
            reason = None if include_high_cardinality else "High-cardinality text; excluded by default. Enable hashed encoding to include it."
        elif col.get("sensitive") and not include_sensitive and dtype != "datetime":
            # Sensitive columns stay out of features unless the user explicitly keeps them.
            reason = f"Potentially sensitive ({'; '.join(col.get('sensitive_reasons', []))}); excluded from training by default."
        elif dtype == "datetime":
            feature_kind = "datetime"
            features.append({"name": name, "display_name": display, "dtype": dtype, "kind": "datetime"})
            continue
        elif dtype in ("integer", "number"):
            feature_kind = "numeric"
        elif dtype in ("categorical", "boolean", "mixed"):
            feature_kind = "categorical"
        else:
            feature_kind = "categorical"

        if reason:
            excluded.append({"name": name, "display_name": display, "reason": reason, "dtype": dtype})
        else:
            features.append({"name": name, "display_name": display, "dtype": dtype, "kind": feature_kind})
    return {"features": features, "excluded": excluded}


def target_warnings(schema: dict[str, Any], target_column: str) -> list[str]:
    col = next((c for c in schema["columns"] if c["name"] == target_column), None)
    if col is None:
        return []
    warnings: list[str] = []
    if col.get("sensitive"):
        warnings.append("The selected target looks sensitive. Make sure you are authorized to use it.")
    if col.get("missing_pct", 0) > 5:
        warnings.append(f"Target has {col['missing_pct']}% missing values. Rows with a missing target are dropped.")
    return warnings
