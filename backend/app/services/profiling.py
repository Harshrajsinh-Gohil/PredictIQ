"""Schema inference, dataset profiling and data-quality scoring (blueprint 6.2).

Every number here is computed from the actual dataset. Nothing is mocked.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

from ..config import get_settings
from .ingestion import scan_formula_cells

_DATETIME_LIKE = re.compile(r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}|\d{1,2}:\d{2}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}")
_DAY_MONTH_RE = re.compile(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})(?:[ T].*)?$")
_LEADING_ZERO_RE = re.compile(r"^0\d+$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
_PHONE_RE = re.compile(r"^\+?[\d\s().-]{10,18}$")

SENSITIVE_NAME_PATTERNS = [
    (r"(^|_)(first_?name|last_?name|full_?name|surname|name)($|_)", "name"),
    (r"(^|_)(e_?mail)($|_)", "email"),
    (r"(^|_)(phone|mobile|telephone|contact_?number)($|_)", "phone"),
    (r"(^|_)(address|street|zip|postal_?code)($|_)", "address"),
    (r"(^|_)(ssn|social_?security|national_?id|aadhaar|passport|pan_?number|tax_?id)($|_)", "national identifier"),
    (r"(^|_)(dob|date_?of_?birth|birth_?date)($|_)", "date of birth"),
    (r"(^|_)(gender|sex|race|ethnicity|religion|marital_?status)($|_)", "protected attribute"),
    (r"(^|_)(health|medical|diagnosis|disease|medication|symptom|patient)($|_)", "health information"),
    (r"(^|_)(salary|income|credit_?card|iban|account_?number|bank)($|_)", "financial information"),
    (r"(^|_)(password|passwd|secret|token)($|_)", "credential"),
    (r"(^|_)(ip_?address)($|_)", "network identifier"),
]

ID_NAME_RE = re.compile(r"(^id$|_id$|^id_|^index$|^unnamed|^row_?id$|^uuid$|serial|^passengerid$)")
GROUP_NAME_RE = re.compile(
    r"(^|_)(group|entity|customer_?id|patient_?id|user_?id|device_?id|store_?id|sku_?id|product_?id|account_?id|household_?id|subject_?id|player_?id|team_?id|match_?id|session_?id)($|_)"
)

POST_OUTCOME_KEYWORDS = [
    "refund",
    "refunded",
    "outcome",
    "resolved",
    "approved",
    "rejected",
    "post_",
    "after_",
    "final_",
    "exit_",
    "closure",
    "closed_",
    "terminated",
    "churned_after",
    "repurchased",
    "readmitted",
    "fraud_flagged",
    "late_",
    "days_late",
    "paid_",
    "collection",
    "diagnosis",
    "converted",
    "clicked",
    "purchased",
    "returned",
    "defaulted",
    "survived",
    "survival",
    "deceased",
]


def _name_suggests_id(name: str) -> bool:
    return bool(ID_NAME_RE.search(name.lower()))


def _parse_numeric(non_missing: list[str]) -> tuple[float, np.ndarray]:
    series = pd.to_numeric(pd.Series(non_missing, dtype=object), errors="coerce")
    arr = series.to_numpy(dtype=float, na_value=np.nan)
    frac = float(np.mean(~np.isnan(arr))) if len(arr) else 0.0
    return frac, arr


def _is_sequential(non_missing: list[str]) -> bool:
    try:
        vals = [float(v) for v in non_missing[:2000]]
    except ValueError:
        return False
    if len(vals) < 20:
        return False
    diffs = np.diff(vals)
    return bool(np.mean(np.abs(diffs - 1.0) < 1e-9) >= 0.9 or np.mean(np.abs(diffs + 1.0) < 1e-9) >= 0.9)


def _infer_column(name: str, display_name: str, values: list[str], n_rows: int) -> dict[str, Any]:
    non_missing = [v for v in values if v != ""]
    missing = n_rows - len(non_missing)
    distinct_values = list(dict.fromkeys(non_missing))
    distinct = len(distinct_values)
    missing_pct = round(100.0 * missing / n_rows, 2) if n_rows else 0.0
    ratio = distinct / n_rows if n_rows else 0.0
    entry: dict[str, Any] = {
        "name": name,
        "display_name": display_name,
        "original_name": display_name,
        "dtype": "text",
        "kind": "text",
        "nullable": missing > 0,
        "missing_count": missing,
        "missing_pct": missing_pct,
        "distinct_count": distinct,
        "unique_ratio": round(ratio, 4),
        "examples": distinct_values[:5],
        "sensitive": False,
        "sensitive_reasons": [],
        "warnings": [],
        "min": None,
        "max": None,
        "mean": None,
        "categories": None,
        "dayfirst": False,
        "datetime_ambiguous": False,
    }

    if not non_missing:
        entry.update({"dtype": "empty", "kind": "empty"})
        entry["warnings"].append("Column has no values.")
    elif distinct == 1:
        entry.update({"dtype": "constant", "kind": "constant"})
        entry["warnings"].append("Column is constant (one unique value).")
    else:
        lower_vals = [str(v).strip().lower() for v in non_missing[:5000]]
        is_bool = all(v in {"true", "false", "yes", "no"} for v in lower_vals)
        frac, arr = _parse_numeric(non_missing)
        has_leading_zero = any(_LEADING_ZERO_RE.match(str(v).strip()) for v in non_missing[:5000])
        looks_datetime = any(_DATETIME_LIKE.search(str(v)) for v in distinct_values[:200])
        all_integral = False
        parsed_dt = None
        if frac == 1.0 and not has_leading_zero:
            valid = arr[~np.isnan(arr)]
            all_integral = bool(np.all(np.abs(valid - np.round(valid)) < 1e-9))
        if is_bool:
            entry.update({"dtype": "boolean", "kind": "categorical"})
            cats = sorted(set(lower_vals))
            entry["categories"] = cats[:50]
        elif looks_datetime and frac < 0.5:
            sample = pd.Series(distinct_values[:500], dtype=object)
            dayfirst = False
            ambiguous = False
            dm_flags: list[tuple[int, int]] = []
            for v in distinct_values[:500]:
                m = _DAY_MONTH_RE.match(str(v).strip())
                if m:
                    dm_flags.append((int(m.group(1)), int(m.group(2))))
            if dm_flags:
                if any(a > 12 for a, b in dm_flags) and not any(b > 12 for a, b in dm_flags):
                    dayfirst = True
                elif any(b > 12 for a, b in dm_flags) and not any(a > 12 for a, b in dm_flags):
                    dayfirst = False
                elif all(a <= 12 and b <= 12 for a, b in dm_flags):
                    ambiguous = True
            try:
                parsed = pd.to_datetime(sample, errors="coerce", format="mixed", dayfirst=dayfirst)
                ok_frac = float(parsed.notna().mean())
            except Exception:
                ok_frac = 0.0
            if ok_frac >= 0.95:
                entry.update({"dtype": "datetime", "kind": "datetime", "dayfirst": dayfirst, "datetime_ambiguous": ambiguous})
                if ambiguous:
                    entry["warnings"].append("Date format is ambiguous (day-first vs month-first); assumed month-first.")
                try:
                    full = pd.to_datetime(pd.Series(non_missing, dtype=object), errors="coerce", format="mixed", dayfirst=dayfirst)
                    entry["min"] = full.min().isoformat(sep=" ") if pd.notna(full.min()) else None
                    entry["max"] = full.max().isoformat(sep=" ") if pd.notna(full.max()) else None
                except Exception:
                    pass
            else:
                entry["warnings"].append("Some date-like values could not be parsed.")
        if entry["dtype"] == "text":
            if frac == 1.0 and not has_leading_zero:
                if _name_suggests_id(name) and ratio > 0.8:
                    entry.update({"dtype": "identifier", "kind": "text"})
                    entry["warnings"].append("Identifier-like column (unique per row).")
                elif all_integral and _is_sequential(non_missing) and ratio > 0.95:
                    entry.update({"dtype": "identifier", "kind": "text"})
                    entry["warnings"].append("Sequential identifier-like column.")
                elif all_integral:
                    entry.update({"dtype": "integer", "kind": "numeric"})
                else:
                    entry.update({"dtype": "number", "kind": "numeric"})
            elif 0.8 <= frac < 1.0:
                entry.update({"dtype": "mixed", "kind": "mixed"})
                entry["warnings"].append("Mixed types: most values are numeric but some are not.")
            elif _name_suggests_id(name) and ratio > 0.9:
                entry.update({"dtype": "identifier", "kind": "text"})
                entry["warnings"].append("Identifier-like column (unique per row).")
            elif distinct <= 2 or distinct <= 20 or (ratio <= 0.05 and distinct <= 100):
                entry.update({"dtype": "categorical", "kind": "categorical"})
                counts = pd.Series(non_missing, dtype=object).value_counts()
                entry["categories"] = [str(k) for k in counts.index[:50]]
            else:
                entry.update({"dtype": "text", "kind": "text"})
                entry["warnings"].append("High-cardinality text column.")
        if entry["dtype"] in ("integer", "number"):
            valid = arr[~np.isnan(arr)]
            entry["min"] = float(np.min(valid)) if len(valid) else None
            entry["max"] = float(np.max(valid)) if len(valid) else None
            entry["mean"] = round(float(np.mean(valid)), 6) if len(valid) else None
            if entry["dtype"] == "integer":
                entry["min"] = int(entry["min"]) if entry["min"] is not None and float(entry["min"]).is_integer() else entry["min"]
                entry["max"] = int(entry["max"]) if entry["max"] is not None and float(entry["max"]).is_integer() else entry["max"]

    # Sensitive-column hints (name based, plus content based for text columns).
    reasons: list[str] = []
    lower_name = name.lower()
    for pattern, label in SENSITIVE_NAME_PATTERNS:
        if re.search(pattern, lower_name):
            reasons.append(f"name suggests {label}")
            break
    sample = non_missing[:200]
    if sample and entry["dtype"] in ("text", "categorical", "identifier", "mixed"):
        email_hits = sum(1 for v in sample if _EMAIL_RE.match(str(v).strip()))
        if email_hits / len(sample) >= 0.5:
            reasons.append("values look like email addresses")
        phone_hits = sum(
            1
            for v in sample
            if _PHONE_RE.match(str(v).strip()) and sum(ch.isdigit() for ch in str(v)) >= 10 and not _DATETIME_LIKE.search(str(v))
        )
        if phone_hits / len(sample) >= 0.5 and entry["dtype"] != "categorical":
            reasons.append("values look like phone numbers")
    if reasons:
        entry["sensitive"] = True
        entry["sensitive_reasons"] = reasons
    return entry


def infer_schema(df: pd.DataFrame, display_names: dict[str, str] | None = None) -> dict[str, Any]:
    """Infer per-column types and summary metadata from a string DataFrame."""
    n_rows = int(len(df))
    columns: list[dict[str, Any]] = []
    for name in df.columns:
        display = (display_names or {}).get(name, str(name))
        columns.append(_infer_column(str(name), display, df[name].tolist(), n_rows))
    return {"row_count": n_rows, "column_count": len(columns), "columns": columns}


def schema_column(schema: dict[str, Any], name: str) -> dict[str, Any] | None:
    for col in schema.get("columns", []):
        if col["name"] == name:
            return col
    return None


def _safe_float(value: float) -> float | None:
    try:
        if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def build_quality(profile: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    score = 100.0
    settings = get_settings()

    def add(check: str, status: str, detail: str, deduction: float) -> None:
        nonlocal score
        score -= deduction
        items.append({"check": check, "status": status, "detail": detail, "deduction": round(deduction, 1)})

    rows = profile["overview"]["rows"]
    cols = profile["overview"]["columns"]
    total_cells = max(1, rows * cols)
    missing_cells = profile["overview"]["missing_cells"]
    missing_pct = 100.0 * missing_cells / total_cells
    if missing_pct > 20:
        add("Missing values", "bad", f"{missing_pct:.1f}% of all cells are missing.", 15)
    elif missing_pct > 5:
        add("Missing values", "warn", f"{missing_pct:.1f}% of all cells are missing.", 8)
    elif missing_pct > 0:
        add("Missing values", "info", f"{missing_pct:.1f}% of all cells are missing; imputation will be applied inside the pipeline.", 2)
    else:
        add("Missing values", "good", "No missing cells were found.", 0)

    heavy_missing = [c for c in profile["columns"] if c["missing_pct"] > 40]
    if heavy_missing:
        names = ", ".join(c["display_name"] for c in heavy_missing[:5])
        add("Heavily missing columns", "warn", f"{len(heavy_missing)} column(s) have over 40% missing values: {names}.", min(15, 5 * len(heavy_missing)))

    if rows < 50:
        add("Dataset size", "bad", f"Only {rows} rows. Models cannot be trained reliably on fewer than 50 rows.", 20)
    elif rows < 300:
        add("Dataset size", "warn", f"{rows} rows. Results may be unstable on small datasets; use cross-validation and treat metrics with caution.", 8)
    else:
        add("Dataset size", "good", f"{rows:,} rows available.", 0)

    dup = profile["overview"]["duplicate_rows"]
    if dup > 0:
        ratio = dup / rows if rows else 0
        add("Duplicate rows", "warn", f"{dup} duplicate row(s) ({ratio * 100:.1f}%). Review before training.", min(10, 3 + ratio * 30))
    else:
        add("Duplicate rows", "good", "No duplicate rows were found.", 0)

    constants = [c for c in profile["columns"] if c["dtype"] == "constant"]
    if constants:
        add("Constant columns", "warn", f"{len(constants)} constant column(s): {', '.join(c['display_name'] for c in constants[:5])}.", min(9, 3 * len(constants)))
    empty = [c for c in profile["columns"] if c["dtype"] == "empty"]
    if empty:
        add("Empty columns", "warn", f"{len(empty)} column(s) have no values.", min(10, 5 * len(empty)))
    mixed = [c for c in profile["columns"] if c["dtype"] == "mixed"]
    if mixed:
        add("Mixed types", "warn", f"{len(mixed)} column(s) mix numbers and text: {', '.join(c['display_name'] for c in mixed[:5])}.", min(16, 8 * len(mixed)))
    high_card = [c for c in profile["columns"] if c["dtype"] == "text"]
    if high_card:
        add("High-cardinality text", "info", f"{len(high_card)} high-cardinality text column(s) are excluded from training by default.", min(8, 2 * len(high_card)))

    outlier_cols = [c for c in profile["columns"] if c.get("outliers_iqr_count", 0) > 0 and rows and c["outliers_iqr_count"] / rows > 0.05]
    if outlier_cols:
        add("Outliers", "warn", f"{len(outlier_cols)} numeric column(s) have more than 5% outliers by the IQR rule.", min(6, 3 * len(outlier_cols)))

    sensitive = [c for c in profile["columns"] if c.get("sensitive")]
    if sensitive:
        add("Potentially sensitive columns", "warn", f"{len(sensitive)} column(s) look sensitive: {', '.join(c['display_name'] for c in sensitive[:5])}. Excluded from training by default.", 3)

    if profile["overview"].get("formula_cells", 0) > 0:
        add("Spreadsheet formula characters", "warn", f"{profile['overview']['formula_cells']} cell(s) start with formula characters (=, +, -, @). They are treated as text and neutralized on export.", 5)

    imbalanced = []
    for target_name, balance in profile.get("class_balance", {}).items():
        if balance.get("minority_pct", 100) < 10:
            imbalanced.append(target_name)
    if imbalanced:
        add("Class imbalance", "info", f"Possible classification targets with a minority class under 10%: {', '.join(imbalanced[:5])}. Imbalance-aware metrics and class weights will be used.", 3)

    ambiguous_dates = [c for c in profile["columns"] if c.get("datetime_ambiguous")]
    if ambiguous_dates:
        add("Ambiguous dates", "info", f"{len(ambiguous_dates)} date column(s) could be day-first or month-first; month-first was assumed. You can confirm in cleaning.", 2)

    score = max(0.0, min(100.0, score))
    if score >= 85:
        grade = "A"
    elif score >= 70:
        grade = "B"
    elif score >= 50:
        grade = "C"
    else:
        grade = "D"
    return {"score": round(score, 1), "grade": grade, "items": items}


def profile_dataframe(
    df: pd.DataFrame,
    schema: dict[str, Any],
    *,
    file_size_bytes: int,
    content_sha256: str,
    encoding: str | None = None,
    delimiter: str | None = None,
    sheet_name: str | None = None,
    sheet_names: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = int(len(df))
    cols = int(len(df.columns))
    columns: list[dict[str, Any]] = []
    numeric_frames: dict[str, pd.Series] = {}
    class_balance: dict[str, Any] = {}

    for col_schema in schema["columns"]:
        name = col_schema["name"]
        values = df[name].tolist()
        non_missing = [v for v in values if v != ""]
        entry = dict(col_schema)
        dtype = col_schema["dtype"]
        if dtype in ("integer", "number"):
            arr = pd.to_numeric(pd.Series(non_missing, dtype=object), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            arr = arr[~np.isnan(arr)]
            if len(arr):
                series = pd.Series(arr)
                q1, q3 = np.percentile(arr, [25, 75])
                iqr = q3 - q1
                outliers_iqr = int(np.sum((arr < q1 - 1.5 * iqr) | (arr > q3 + 1.5 * iqr))) if iqr > 0 else 0
                median = float(np.median(arr))
                mad = float(np.median(np.abs(arr - median)))
                robust_outliers = int(np.sum(np.abs(0.6745 * (arr - median) / mad) > 3.5)) if mad > 0 else 0
                entry["stats"] = {
                    "mean": round(float(np.mean(arr)), 6),
                    "median": round(median, 6),
                    "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 6),
                    "min": _safe_float(float(np.min(arr))),
                    "max": _safe_float(float(np.max(arr))),
                    "q25": round(float(q1), 6),
                    "q75": round(float(q3), 6),
                    "skew": round(float(pd.Series(arr).skew()), 6) if len(arr) > 2 and np.std(arr) > 0 else 0.0,
                }
                entry["outliers_iqr_count"] = outliers_iqr
                entry["outliers_robust_count"] = robust_outliers
                clean = pd.Series(values, dtype=object).replace("", np.nan)
                numeric_frames[name] = pd.to_numeric(clean, errors="coerce").astype(float)
        elif dtype in ("categorical", "boolean"):
            counts = pd.Series(non_missing, dtype=object).value_counts()
            top = [{"value": str(k), "count": int(v), "pct": round(100.0 * int(v) / max(1, rows), 2)} for k, v in counts.head(25).items()]
            entry["top_values"] = top
            entry["categories"] = [str(k) for k in counts.index[:50]]
            if 2 <= len(counts) <= 50:
                minority = int(counts.min())
                majority = int(counts.max())
                class_balance[name] = {
                    "n_classes": int(len(counts)),
                    "minority_count": minority,
                    "minority_pct": round(100.0 * minority / max(1, rows), 2),
                    "majority_count": majority,
                    "counts": top,
                    "imbalanced": (minority / max(1, rows)) < 0.10,
                }
        elif dtype == "datetime":
            parsed = pd.to_datetime(
                pd.Series(non_missing, dtype=object), errors="coerce", format="mixed", dayfirst=bool(col_schema.get("dayfirst", False))
            )
            entry["valid_dates"] = int(parsed.notna().sum())
            entry["invalid_dates"] = int(parsed.isna().sum())
            entry["min"] = parsed.min().isoformat(sep=" ") if parsed.notna().any() else None
            entry["max"] = parsed.max().isoformat(sep=" ") if parsed.notna().any() else None
        elif dtype == "constant":
            entry["top_values"] = [{"value": str(non_missing[0]) if non_missing else "", "count": len(non_missing), "pct": 100.0}]
        elif dtype in ("identifier", "text"):
            if 2 <= len(non_missing) and rows > 0 and len(set(non_missing)) / max(1, len(non_missing)) > 0.95:
                entry["warnings"] = list(dict.fromkeys(entry.get("warnings", []) + ["Nearly every value is unique."]))
        columns.append(entry)

    # Integer columns with few distinct values can also be classification targets.
    for col_schema in schema["columns"]:
        name = col_schema["name"]
        if col_schema["dtype"] == "integer" and 2 <= col_schema["distinct_count"] <= 20 and name not in class_balance:
            counts = pd.Series([v for v in df[name].tolist() if v != ""], dtype=object).value_counts()
            if 2 <= len(counts) <= 50:
                minority = int(counts.min())
                class_balance[name] = {
                    "n_classes": int(len(counts)),
                    "minority_count": minority,
                    "minority_pct": round(100.0 * minority / max(1, rows), 2),
                    "majority_count": int(counts.max()),
                    "counts": [{"value": str(k), "count": int(v), "pct": round(100.0 * int(v) / max(1, rows), 2)} for k, v in counts.head(25).items()],
                    "imbalanced": (minority / max(1, rows)) < 0.10,
                }

    # Correlation matrix (Pearson) across numeric columns.
    correlations: dict[str, Any] = {"method": "pearson", "columns": [], "matrix": []}
    if len(numeric_frames) >= 2:
        num_df = pd.DataFrame(numeric_frames)
        corr = num_df.corr(method="pearson")
        names = list(corr.columns)
        matrix = []
        for i in range(len(names)):
            row = []
            for j in range(len(names)):
                val = corr.iloc[i, j]
                row.append(round(float(val), 4) if pd.notna(val) else None)
            matrix.append(row)
        correlations = {"method": "pearson", "columns": names, "matrix": matrix}

    dup_rows = int(df.duplicated().sum())
    formula_flags = scan_formula_cells(df)
    duplicate_columns = []
    seen_cols: dict[tuple, list[str]] = {}
    for col in df.columns:
        key = tuple(df[col].tolist()[:5000])
        seen_cols.setdefault(key, []).append(col)
    for key, names in seen_cols.items():
        if len(names) > 1 and len(key) > 0:
            duplicate_columns.extend(names[1:])

    missing_cells = sum(c["missing_count"] for c in columns)
    profile: dict[str, Any] = {
        "overview": {
            "rows": rows,
            "columns": cols,
            "memory_bytes": int(df.memory_usage(deep=True).sum()),
            "size_bytes": file_size_bytes,
            "content_sha256": content_sha256,
            "encoding": encoding,
            "delimiter": delimiter,
            "sheet_name": sheet_name,
            "sheet_names": sheet_names or [],
            "duplicate_rows": dup_rows,
            "duplicate_columns": duplicate_columns,
            "missing_cells": missing_cells,
            "missing_pct": round(100.0 * missing_cells / max(1, rows * cols), 2),
            "formula_cells": formula_flags["count"],
            "formula_columns": formula_flags["columns"],
            "numeric_columns": len(numeric_frames),
            "categorical_columns": sum(1 for c in columns if c["dtype"] in ("categorical", "boolean")),
            "datetime_columns": sum(1 for c in columns if c["dtype"] == "datetime"),
        },
        "columns": columns,
        "correlations": correlations,
        "class_balance": class_balance,
        "sensitive_columns": [
            {"name": c["name"], "display_name": c["display_name"], "reasons": c["sensitive_reasons"]} for c in columns if c.get("sensitive")
        ],
        "group_candidates": [
            {"name": c["name"], "display_name": c["display_name"]}
            for c in columns
            if GROUP_NAME_RE.search(c["name"].lower()) and c["kind"] in ("categorical", "text", "numeric")
        ],
        "max_rows": get_settings().max_rows,
        "max_cols": get_settings().max_cols,
    }
    quality = build_quality(profile, schema)
    profile["quality"] = quality
    return profile, quality
