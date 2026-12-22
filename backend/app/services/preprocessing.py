"""Preprocessing pipelines and input schemas (blueprint section 6.4).

All preprocessing lives inside a fitted scikit-learn pipeline, so it is applied
identically at prediction time and is never fitted on validation or test data.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)

from .profiling import schema_column

DEFAULT_PREPROCESSING_CONFIG: dict[str, Any] = {
    "numeric_imputer": "median",  # median | mean | constant | knn
    "categorical_imputer": "most_frequent",  # most_frequent | constant
    "scaling": "auto",  # auto | standard | minmax | robust | none
    "datetime_features": True,
    "winsorize_outliers": False,
    "include_high_cardinality": False,
    "include_sensitive": False,
    "include_identifiers": False,
    "missing_indicator_threshold": 0.05,
    "rare_category_min_frequency": 0.01,
    "ordinal_columns": [],
    "frequency_encoding_columns": [],
    "target_encoding_columns": [],
}


class DateTimeFeatures(BaseEstimator, TransformerMixin):
    """Extract year, month, day-of-week and hour from datetime columns."""

    def __init__(self, columns: list[str] | None = None, include_hour: bool = True) -> None:
        self.columns = columns or []
        self.include_hour = include_hour

    def fit(self, X, y=None):
        return self

    def _parse(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.apply(lambda s: pd.to_datetime(s, errors="coerce"))

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.columns)
        parsed = self._parse(X)
        parts: list[np.ndarray] = []
        for col in self.columns:
            dt = parsed[col]
            parts.append(dt.dt.year.to_numpy(dtype=float))
            parts.append(dt.dt.month.to_numpy(dtype=float))
            parts.append(dt.dt.dayofweek.to_numpy(dtype=float))
            if self.include_hour:
                parts.append(dt.dt.hour.to_numpy(dtype=float))
        if not parts:
            return np.zeros((len(X), 0))
        return np.column_stack(parts)

    def get_feature_names_out(self, input_features=None):
        names: list[str] = []
        for col in self.columns:
            names += [f"{col}_year", f"{col}_month", f"{col}_dayofweek"]
            if self.include_hour:
                names.append(f"{col}_hour")
        return np.array(names, dtype=object)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace categories with their training frequency (unseen -> 0)."""

    def __init__(self, columns: list[str] | None = None) -> None:
        self.columns = columns or []

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.columns)
        self.maps_: dict[str, dict[str, float]] = {}
        for col in self.columns:
            series = X[col].dropna().astype(str)
            self.maps_[col] = series.value_counts(normalize=True).to_dict()
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.columns)
        cols = []
        for col in self.columns:
            mapping = self.maps_.get(col, {})
            cols.append(X[col].map(lambda v: mapping.get(str(v), 0.0) if pd.notna(v) else 0.0).to_numpy(dtype=float))
        if not cols:
            return np.zeros((len(X), 0))
        return np.column_stack(cols)

    def get_feature_names_out(self, input_features=None):
        return np.array(list(self.columns), dtype=object)


class HashTextEncoder(BaseEstimator, TransformerMixin):
    """Hashed one-hot encoding for high-cardinality text columns."""

    def __init__(self, columns: list[str] | None = None, n_features: int = 16) -> None:
        self.columns = columns or []
        self.n_features = n_features

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.columns)
        blocks = []
        for col in self.columns:
            block = np.zeros((len(X), self.n_features), dtype=float)
            for i, value in enumerate(X[col].tolist()):
                if value is None or (isinstance(value, float) and np.isnan(value)) or value == "":
                    continue
                digest = hashlib.md5(str(value).encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "big") % self.n_features
                block[i, bucket] = 1.0
            blocks.append(block)
        if not blocks:
            return np.zeros((len(X), 0))
        return np.hstack(blocks)

    def get_feature_names_out(self, input_features=None):
        names = []
        for col in self.columns:
            names += [f"{col}_hash_{i}" for i in range(self.n_features)]
        return np.array(names, dtype=object)


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Winsorize numeric features using training quantiles (optional override)."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99) -> None:
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        with np.errstate(all="ignore"):
            self.lo_ = np.nanquantile(arr, self.lower, axis=0)
            self.hi_ = np.nanquantile(arr, self.upper, axis=0)
        return self

    def transform(self, X):
        arr = np.array(X, dtype=float, copy=True)
        return np.clip(arr, self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.array([f"x{i}" for i in range(len(self.lo_))], dtype=object)
        return np.asarray(input_features, dtype=object)


def merged_config(config: dict[str, Any] | None) -> dict[str, Any]:
    merged = dict(DEFAULT_PREPROCESSING_CONFIG)
    if config:
        for key, value in config.items():
            if value is not None:
                merged[key] = value
        for key in ("ordinal_columns", "frequency_encoding_columns", "target_encoding_columns"):
            merged[key] = list(config.get(key) or [])
    return merged


def uses_scaling(model_kind: str, config: dict[str, Any] | None) -> str:
    config = merged_config(config)
    scaling = config.get("scaling", "auto")
    if scaling and scaling != "auto":
        return scaling if scaling in ("standard", "minmax", "robust") else "none"
    return "standard" if model_kind in ("linear", "svm", "knn") else "none"


def _scaler(name: str):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    if name == "robust":
        return RobustScaler()
    return None


def build_preprocessing(
    schema: dict[str, Any],
    feature_columns: list[str],
    *,
    task_type: str,
    model_kind: str,
    config: dict[str, Any] | None = None,
    n_classes: int | None = None,
    seed: int = 42,
) -> ColumnTransformer:
    cfg = merged_config(config)
    schema_cols = {c["name"]: c for c in schema["columns"]}
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    datetime_cols: list[str] = []
    hashed_cols: list[str] = []
    for name in feature_columns:
        col = schema_cols.get(name)
        if col is None:
            continue
        dtype = col["dtype"]
        if dtype in ("integer", "number"):
            numeric_cols.append(name)
        elif dtype == "datetime":
            if cfg.get("datetime_features", True):
                datetime_cols.append(name)
            else:
                continue
        elif dtype == "text":
            hashed_cols.append(name)
        else:
            categorical_cols.append(name)

    scaling = uses_scaling(model_kind, cfg)
    transformers: list[tuple[str, Any, list[str]]] = []

    # Numeric
    if numeric_cols:
        steps: list[tuple[str, Any]] = []
        if cfg.get("winsorize_outliers"):
            steps.append(("winsor", QuantileClipper()))
        imputer_kind = cfg.get("numeric_imputer", "median")
        if imputer_kind == "knn":
            steps.append(("impute", KNNImputer(n_neighbors=5, keep_empty_features=True)))
        else:
            strategy = {"median": "median", "mean": "mean", "constant": "constant"}.get(imputer_kind, "median")
            use_indicator = bool(cfg.get("numeric_missing_indicator", True))
            steps.append(
                (
                    "impute",
                    SimpleImputer(strategy=strategy, fill_value=0 if strategy == "constant" else None, add_indicator=use_indicator, keep_empty_features=True),
                )
            )
        scaler = _scaler(scaling)
        if scaler is not None:
            steps.append(("scale", scaler))
        transformers.append(("num", Pipeline(steps), numeric_cols))

    # Categorical (with advanced encoding overrides)
    ordinal = [c for c in cfg.get("ordinal_columns", []) if c in categorical_cols]
    freq_cols = [c for c in cfg.get("frequency_encoding_columns", []) if c in categorical_cols and c not in ordinal]
    target_cols = [c for c in cfg.get("target_encoding_columns", []) if c in categorical_cols and c not in ordinal and c not in freq_cols]
    ohe_cols = [c for c in categorical_cols if c not in ordinal and c not in freq_cols and c not in target_cols]
    cat_fill = "Missing" if cfg.get("categorical_imputer", "most_frequent") == "constant" else "most_frequent"

    if ohe_cols:
        min_freq = cfg.get("rare_category_min_frequency")
        steps = [
            ("impute", SimpleImputer(strategy="most_frequent" if cat_fill != "Missing" else "constant", fill_value="Missing", keep_empty_features=True)),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    min_frequency=min_freq if isinstance(min_freq, (int, float)) and min_freq > 0 else None,
                    max_categories=100 if min_freq in (None, 0) else None,
                ),
            ),
        ]
        transformers.append(("cat", Pipeline(steps), ohe_cols))
    if ordinal:
        steps = [
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing", keep_empty_features=True)),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)),
        ]
        transformers.append(("ord", Pipeline(steps), ordinal))
    if freq_cols:
        steps = [
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing", keep_empty_features=True)),
            ("freq", FrequencyEncoder(columns=freq_cols)),
        ]
        transformers.append(("freq", Pipeline(steps), freq_cols))
    if target_cols:
        if task_type == "classification":
            target_type = "binary" if n_classes == 2 else "multiclass"
        else:
            target_type = "continuous"
        steps = [
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing", keep_empty_features=True)),
            ("target", TargetEncoder(target_type=target_type, smooth="auto", random_state=seed)),
        ]
        transformers.append(("tgt", Pipeline(steps), target_cols))

    # Datetime
    if datetime_cols:
        steps = [
            ("dt", DateTimeFeatures(columns=datetime_cols)),
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ]
        scaler = _scaler(scaling)
        if scaler is not None:
            steps.append(("scale", scaler))
        transformers.append(("dt", Pipeline(steps), datetime_cols))

    # High-cardinality text (hashed), only when explicitly enabled
    if hashed_cols and cfg.get("include_high_cardinality"):
        steps = [
            ("impute", SimpleImputer(strategy="constant", fill_value="__missing__", keep_empty_features=True)),
            ("hash", HashTextEncoder(columns=hashed_cols, n_features=16)),
        ]
        transformers.append(("txt", Pipeline(steps), hashed_cols))

    if not transformers:
        raise ValueError("No usable features remain for preprocessing.")
    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0, verbose_feature_names_out=True)


def map_transformed_to_original(transformed_names: list[str], original_cols: list[str]) -> list[str]:
    """Map transformed feature names (e.g. cat__sex_male) to source column names."""
    ordered = sorted(original_cols, key=len, reverse=True)
    mapping: list[str] = []
    for raw_name in transformed_names:
        base = raw_name.split("__", 1)[-1] if "__" in raw_name else raw_name
        mapped = None
        if base.startswith("missingindicator_") and base[len("missingindicator_") :] in original_cols:
            mapped = base[len("missingindicator_") :]
        if mapped is None:
            for col in ordered:
                if base == col or base.startswith(col + "_"):
                    mapped = col
                    break
        mapping.append(mapped or base)
    return mapping


def _native_categories(series: pd.Series) -> list[Any]:
    values = [v for v in series.dropna().tolist()]
    try:
        unique = sorted(set(values))
    except TypeError:
        unique = list(dict.fromkeys(values))
    out: list[Any] = []
    for v in unique[:200]:
        if isinstance(v, (np.integer,)):
            out.append(int(v))
        elif isinstance(v, (np.floating,)):
            out.append(float(v))
        elif isinstance(v, (np.bool_, bool)):
            out.append(bool(v))
        else:
            out.append(str(v))
    return out


def build_input_schema(
    typed_train_df: pd.DataFrame,
    schema: dict[str, Any],
    feature_columns: list[str],
    target_column: str,
    task_type: str,
    *,
    classes: list[Any] | None = None,
) -> dict[str, Any]:
    features: list[dict[str, Any]] = []
    for name in feature_columns:
        col = schema_column(schema, name) or {}
        dtype = col.get("dtype", "text")
        display = col.get("display_name", name)
        series = typed_train_df[name]
        entry: dict[str, Any] = {
            "name": name,
            "display_name": display,
            "dtype": dtype,
            "required": not bool(col.get("nullable", False)),
            "missing_pct": col.get("missing_pct", 0.0),
        }
        if dtype in ("integer", "number"):
            entry["input_type"] = "integer" if dtype == "integer" else "number"
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            if len(numeric):
                entry["min"] = float(numeric.min())
                entry["max"] = float(numeric.max())
                entry["mean"] = round(float(numeric.mean()), 6)
        elif dtype == "boolean":
            entry["input_type"] = "boolean"
            entry["allowed_values"] = [bool(v) for v in pd.Series(series.dropna().tolist()).unique().tolist()][:10]
            entry["categories"] = [str(v) for v in entry["allowed_values"]]
        elif dtype == "datetime":
            entry["input_type"] = "datetime"
            parsed = pd.to_datetime(series, errors="coerce")
            if parsed.notna().any():
                entry["min"] = parsed.min().isoformat(sep=" ")
                entry["max"] = parsed.max().isoformat(sep=" ")
        elif dtype == "text":
            entry["input_type"] = "text"
        else:
            entry["input_type"] = "category"
            entry["categories"] = [str(v) for v in _native_categories(series)]
        features.append(entry)
    target_entry: dict[str, Any] = {"name": target_column, "task_type": task_type}
    if task_type == "classification":
        target_entry["classes"] = classes or []
    return {
        "features": features,
        "target": target_entry,
        "task_type": task_type,
        "feature_columns": list(feature_columns),
        "column_count": len(features),
    }
