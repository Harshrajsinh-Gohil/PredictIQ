"""Data drift checks for batch prediction and reference distributions (blueprint 11.8)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .profiling import schema_column


def build_reference_distribution(df: pd.DataFrame, schema: dict[str, Any], feature_columns: list[str]) -> dict[str, Any]:
    ref: dict[str, Any] = {}
    for name in feature_columns:
        col = schema_column(schema, name) or {}
        dtype = col.get("dtype", "text")
        s = df[name]
        if dtype in ("integer", "number"):
            numeric = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=float)
            if len(numeric) == 0:
                continue
            edges = np.unique(np.quantile(numeric, np.linspace(0.0, 1.0, 11)))
            if len(edges) < 2:
                continue
            counts, _ = np.histogram(numeric, bins=edges)
            props = (counts / max(1, counts.sum())).tolist()
            ref[name] = {"type": "numeric", "bin_edges": [float(e) for e in edges], "proportions": [float(p) for p in props]}
        elif dtype == "datetime":
            parsed = pd.to_datetime(s, errors="coerce").dropna()
            if len(parsed) == 0:
                continue
            years = parsed.dt.year.astype(str)
            counts = years.value_counts(normalize=True).head(20)
            ref[name] = {"type": "category", "categories": [str(k) for k in counts.index], "proportions": [float(v) for v in counts.values]}
        else:
            clean = s.dropna().astype(str)
            if len(clean) == 0:
                continue
            counts = clean.value_counts(normalize=True)
            top = counts.head(20)
            ref[name] = {
                "type": "category",
                "categories": [str(k) for k in top.index],
                "proportions": [float(v) for v in top.values],
                "other_proportion": float(max(0.0, 1.0 - top.sum())),
            }
    return ref


def _psi(ref_props: np.ndarray, new_props: np.ndarray) -> float:
    eps = 1e-6
    r = np.clip(ref_props, eps, None)
    n = np.clip(new_props, eps, None)
    return float(np.sum((n - r) * np.log(n / r)))


def compute_drift(bundle: dict[str, Any], new_df: pd.DataFrame) -> dict[str, Any]:
    reference: dict[str, Any] = bundle.get("reference_distribution") or {}
    background: pd.DataFrame = bundle.get("background")
    features: list[dict[str, Any]] = []
    drifted = 0
    max_psi = 0.0
    for name, ref in reference.items():
        if name not in new_df.columns:
            continue
        series = new_df[name]
        psi: float | None = None
        ks_stat = None
        ks_p = None
        if ref["type"] == "numeric":
            numeric = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
            if len(numeric) == 0:
                continue
            edges = np.asarray(ref["bin_edges"], dtype=float)
            clipped = np.clip(numeric, edges[0], edges[-1])
            counts, _ = np.histogram(clipped, bins=edges)
            new_props = counts / max(1, counts.sum())
            psi = _psi(np.asarray(ref["proportions"], dtype=float), new_props)
            try:
                if background is not None and name in background.columns:
                    bg_vals = pd.to_numeric(background[name], errors="coerce").dropna().to_numpy(dtype=float)
                    if len(bg_vals) >= 5 and len(numeric) >= 5:
                        ks = stats.ks_2samp(bg_vals, numeric)
                        ks_stat, ks_p = round(float(ks.statistic), 6), float(ks.pvalue)
            except Exception:
                pass
        else:
            clean = series.dropna().astype(str)
            if len(clean) == 0:
                continue
            cats = list(ref["categories"])
            counts = clean.value_counts(normalize=True)
            new_props = np.array([float(counts.get(c, 0.0)) for c in cats] + [float(1.0 - sum(counts.get(c, 0.0) for c in cats))])
            new_props = np.clip(new_props, 0.0, None)
            new_props = new_props / max(1e-9, new_props.sum())
            ref_props = np.array(list(ref["proportions"]) + [float(ref.get("other_proportion", 0.0))])
            psi = _psi(ref_props, new_props)
            if ref["type"] == "category" and ref_props.size > 1 and np.allclose(ref_props.sum(), 1.0, atol=0.05):
                pass
        if psi is None:
            continue
        level = "significant" if psi > 0.2 else ("moderate" if psi > 0.1 else "none")
        flag = psi > 0.2
        if flag:
            drifted += 1
        max_psi = max(max_psi, psi)
        features.append(
            {
                "feature": name,
                "type": ref["type"],
                "psi": round(float(psi), 6),
                "level": level,
                "flag": flag,
                "ks_stat": ks_stat,
                "ks_p_value": ks_p,
            }
        )
    features.sort(key=lambda f: f["psi"], reverse=True)
    return {
        "features": features,
        "drifted_count": drifted,
        "features_checked": len(features),
        "max_psi": round(float(max_psi), 6),
        "overall_flag": drifted > 0,
        "note": (
            "PSI compares the batch distribution with the training distribution (PSI < 0.1: little shift, "
            "0.1-0.2: moderate, > 0.2: significant). KS is computed against a stored training sample. "
            "Distribution shift does not prove that predictions are wrong, but review flagged features."
        ),
    }
