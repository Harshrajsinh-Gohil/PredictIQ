"""User-controlled data cleaning actions (blueprint section 6.2).

Every action produces a new dataset version; the original version is never
overwritten. Actions are recorded in the transform log.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..core.errors import AppError
from ..database import utcnow
from .ingestion import clean_headers

ALLOWED_ACTIONS = {
    "drop_duplicates",
    "drop_columns",
    "rename_column",
    "change_type",
    "parse_date",
    "trim_whitespace",
    "standardize_categories",
    "impute_missing",
    "cap_outliers",
}


def _to_str_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        out[col] = df[col].map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v) else str(v)).astype(object)
    return out


def _format_number(value: float) -> str:
    if np.isnan(value):
        return ""
    if float(value).is_integer():
        return str(int(value))
    return repr(float(value))


def _require_column(work: pd.DataFrame, name: Any, action: str) -> str:
    if not isinstance(name, str) or name not in work.columns:
        raise AppError("VALIDATION_ERROR", f"Action '{action}': column '{name}' does not exist.", 422)
    return name


def _require_columns_list(work: pd.DataFrame, columns: Any, action: str) -> list[str]:
    if not isinstance(columns, list) or not columns:
        raise AppError("VALIDATION_ERROR", f"Action '{action}': 'columns' must be a non-empty list.", 422)
    for column in columns:
        if not isinstance(column, str) or column not in work.columns:
            raise AppError("VALIDATION_ERROR", f"Action '{action}': column '{column}' does not exist.", 422)
    return columns


def apply_cleaning(
    raw_df: pd.DataFrame,
    schema: dict[str, Any],
    actions: list[dict[str, Any]],
    *,
    actor_id: str,
) -> tuple[pd.DataFrame, dict[str, str], list[dict[str, Any]], list[str]]:
    if not isinstance(actions, list) or not actions:
        raise AppError("VALIDATION_ERROR", "Provide at least one cleaning action.", 422)
    if len(actions) > 50:
        raise AppError("VALIDATION_ERROR", "At most 50 cleaning actions can be applied at once.", 422)
    work = _to_str_frame(raw_df)
    display_names = {c["name"]: c.get("display_name", c["name"]) for c in schema.get("columns", [])}
    display_names = {col: display_names.get(col, col) for col in work.columns}
    log: list[dict[str, Any]] = []
    warnings: list[str] = []

    for index, item in enumerate(actions):
        if not isinstance(item, dict):
            raise AppError("VALIDATION_ERROR", f"Action {index + 1} must be an object.", 422)
        action = item.get("action")
        if action not in ALLOWED_ACTIONS:
            raise AppError("VALIDATION_ERROR", f"Unknown cleaning action '{action}'.", 422)
        params = dict(item)
        params.pop("action", None)
        note = ""
        try:
            if action == "drop_duplicates":
                before = len(work)
                work = work.drop_duplicates(keep=params.get("keep", "first")).reset_index(drop=True)
                note = f"Removed {before - len(work)} duplicate row(s)."
            elif action == "drop_columns":
                columns = _require_columns_list(work, params.get("columns"), action)
                if len(columns) >= len(work.columns):
                    raise AppError("VALIDATION_ERROR", "Action 'drop_columns': at least one column must remain.", 422)
                work = work.drop(columns=columns)
                for c in columns:
                    display_names.pop(c, None)
                note = f"Dropped {len(columns)} column(s): {', '.join(columns)}."
            elif action == "rename_column":
                column = _require_column(work, params.get("column"), action)
                new_name = params.get("new_name")
                if not isinstance(new_name, str) or not new_name.strip():
                    raise AppError("VALIDATION_ERROR", "Action 'rename_column': 'new_name' is required.", 422)
                canonical, display = clean_headers([new_name], 1)
                canonical, display = canonical[0], display[0]
                if canonical in work.columns and canonical != column:
                    raise AppError("VALIDATION_ERROR", f"Action 'rename_column': a column named '{canonical}' already exists.", 422)
                work = work.rename(columns={column: canonical})
                display_names.pop(column, None)
                display_names[canonical] = display
                note = f"Renamed '{column}' to '{canonical}'."
            elif action == "change_type":
                column = _require_column(work, params.get("column"), action)
                target = params.get("to")
                if target not in ("number", "integer", "text", "categorical"):
                    raise AppError("VALIDATION_ERROR", "Action 'change_type': 'to' must be number, integer, text or categorical.", 422)
                if target in ("number", "integer"):
                    numeric = pd.to_numeric(work[column].replace("", np.nan), errors="coerce")
                    bad = int(((work[column] != "") & numeric.isna()).sum())
                    if target == "integer":
                        non_integral = int((numeric.notna() & (numeric % 1 != 0)).sum())
                        if non_integral:
                            warnings.append(f"{non_integral} non-integer value(s) in '{column}' were cleared when converting to integer.")
                        numeric = numeric.where(numeric % 1 == 0)
                        work[column] = numeric.map(lambda v: "" if pd.isna(v) else str(int(v)))
                    else:
                        work[column] = numeric.map(lambda v: _format_number(float(v)) if pd.notna(v) else "")
                    if bad:
                        warnings.append(f"{bad} value(s) in '{column}' could not be converted to {target} and were cleared.")
                    note = f"Converted '{column}' to {target} ({bad} value(s) cleared)."
                else:
                    note = f"Declared '{column}' as {target}; the inferred type is recalculated."
            elif action == "parse_date":
                column = _require_column(work, params.get("column"), action)
                dayfirst = bool(params.get("dayfirst", False))
                parsed = pd.to_datetime(work[column].replace("", np.nan), errors="coerce", format="mixed", dayfirst=dayfirst)
                bad = int(((work[column] != "") & parsed.isna()).sum())
                has_time = bool(parsed.notna().any() and (parsed.dropna().dt.hour != 0).any())
                if has_time:
                    work[column] = parsed.map(lambda v: "" if pd.isna(v) else v.strftime("%Y-%m-%d %H:%M:%S"))
                else:
                    work[column] = parsed.map(lambda v: "" if pd.isna(v) else v.strftime("%Y-%m-%d"))
                if bad:
                    warnings.append(f"{bad} value(s) in '{column}' could not be parsed as dates and were cleared.")
                note = f"Parsed dates in '{column}' (dayfirst={dayfirst}, {bad} unparseable)."
            elif action == "trim_whitespace":
                columns = params.get("columns") or list(work.columns)
                columns = _require_columns_list(work, columns, action)
                for c in columns:
                    work[c] = work[c].str.strip()
                note = f"Trimmed whitespace in {len(columns)} column(s)."
            elif action == "standardize_categories":
                column = _require_column(work, params.get("column"), action)
                case = params.get("case")
                mapping = params.get("mapping") or {}
                if case not in (None, "lower", "upper", "title"):
                    raise AppError("VALIDATION_ERROR", "Action 'standardize_categories': 'case' must be lower, upper or title.", 422)
                if not isinstance(mapping, dict):
                    raise AppError("VALIDATION_ERROR", "Action 'standardize_categories': 'mapping' must be an object.", 422)
                series = work[column]
                if case == "lower":
                    series = series.str.lower()
                elif case == "upper":
                    series = series.str.upper()
                elif case == "title":
                    series = series.str.title()
                if mapping:
                    series = series.map(lambda v: str(mapping.get(v, v)) if v != "" else "")
                work[column] = series
                note = f"Standardized categories in '{column}' ({len(mapping)} mapping(s))."
            elif action == "impute_missing":
                column = _require_column(work, params.get("column"), action)
                strategy = params.get("strategy")
                if strategy not in ("mean", "median", "mode", "constant"):
                    raise AppError("VALIDATION_ERROR", "Action 'impute_missing': 'strategy' must be mean, median, mode or constant.", 422)
                missing_mask = work[column] == ""
                n_missing = int(missing_mask.sum())
                if strategy in ("mean", "median"):
                    numeric = pd.to_numeric(work[column].replace("", np.nan), errors="coerce")
                    if numeric.notna().sum() == 0:
                        raise AppError("VALIDATION_ERROR", f"Action 'impute_missing': '{column}' has no numeric values for {strategy} imputation.", 422)
                    fill = float(numeric.mean() if strategy == "mean" else numeric.median())
                    fill_text = _format_number(fill)
                elif strategy == "mode":
                    values = work.loc[~missing_mask, column]
                    if len(values) == 0:
                        raise AppError("VALIDATION_ERROR", f"Action 'impute_missing': '{column}' has no values to compute a mode.", 422)
                    fill_text = str(values.value_counts().idxmax())
                else:
                    if "value" not in params or params.get("value") is None:
                        raise AppError("VALIDATION_ERROR", "Action 'impute_missing': 'value' is required for constant imputation.", 422)
                    fill_text = str(params.get("value"))
                work.loc[missing_mask, column] = fill_text
                note = f"Imputed {n_missing} missing value(s) in '{column}' with {fill_text} ({strategy})."
            elif action == "cap_outliers":
                column = _require_column(work, params.get("column"), action)
                lower_q = float(params.get("lower_quantile", 0.01))
                upper_q = float(params.get("upper_quantile", 0.99))
                if not (0.0 <= lower_q < upper_q <= 1.0):
                    raise AppError("VALIDATION_ERROR", "Action 'cap_outliers': quantiles must satisfy 0 <= lower < upper <= 1.", 422)
                numeric = pd.to_numeric(work[column].replace("", np.nan), errors="coerce")
                valid = numeric.dropna()
                if len(valid) == 0:
                    raise AppError("VALIDATION_ERROR", f"Action 'cap_outliers': '{column}' has no numeric values.", 422)
                lo, hi = np.quantile(valid.to_numpy(dtype=float), [lower_q, upper_q])
                capped = numeric.clip(lower=lo, upper=hi)
                n_capped = int(((numeric < lo) | (numeric > hi)).sum())
                work[column] = capped.map(lambda v: "" if pd.isna(v) else _format_number(float(v)))
                note = f"Capped {n_capped} outlier(s) in '{column}' to [{lo:.6g}, {hi:.6g}]."
        except AppError:
            raise
        except Exception as exc:
            raise AppError("VALIDATION_ERROR", f"Action '{action}' failed: {str(exc)[:200]}", 422)
        log.append(
            {
                "action": action,
                "params": params,
                "by": actor_id,
                "at": utcnow().isoformat() + "Z",
                "note": note,
            }
        )

    if len(work.columns) == 0:
        raise AppError("VALIDATION_ERROR", "No columns remain after cleaning.", 422)
    display_names = {col: display_names.get(col, col) for col in work.columns}
    return work, display_names, log, warnings
