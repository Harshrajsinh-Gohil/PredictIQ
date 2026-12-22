"""Model artifact registry: signed, hash-verified, version-guarded loading
(blueprint sections 6.8 and 14.2).
"""
from __future__ import annotations

import io
import platform
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from ..core.errors import AppError
from ..core.security import sha256_hex, sign_artifact, verify_artifact_signature
from ..models.orm import TrainedModel
from .storage import LocalStorage, get_storage


def get_library_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    try:
        import xgboost

        versions["xgboost"] = xgboost.__version__
    except Exception:  # pragma: no cover
        pass
    try:
        import lightgbm

        versions["lightgbm"] = lightgbm.__version__
    except Exception:  # pragma: no cover
        pass
    try:
        import shap

        versions["shap"] = shap.__version__
    except Exception:  # pragma: no cover
        pass
    return versions


def save_artifact(user_id: str, bundle: dict[str, Any], storage: LocalStorage | None = None) -> dict[str, Any]:
    storage = storage or get_storage()
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer, compress=3)
    data = buffer.getvalue()
    key = storage.new_key(f"artifacts/{user_id}", ".joblib")
    storage.save_bytes(key, data)
    digest = sha256_hex(data)
    return {"key": key, "sha256": digest, "signature": sign_artifact(digest), "size_bytes": len(data)}


def _major_minor(version: str) -> str:
    parts = str(version).split(".")
    return ".".join(parts[:2])


def check_compatibility(stored: dict[str, str]) -> None:
    current = get_library_versions()
    problems: list[str] = []
    if stored.get("python") and _major_minor(stored["python"]) != _major_minor(current["python"]):
        problems.append(f"Python {stored['python']} (trained) vs {current['python']} (current)")
    if stored.get("scikit-learn") != current.get("scikit-learn"):
        problems.append(f"scikit-learn {stored.get('scikit-learn')} (trained) vs {current.get('scikit-learn')} (current)")
    if stored.get("numpy") and stored["numpy"].split(".")[0] != current["numpy"].split(".")[0]:
        problems.append(f"NumPy {stored['numpy']} (trained) vs {current['numpy']} (current)")
    for lib in ("xgboost", "lightgbm"):
        if stored.get(lib) and current.get(lib):
            if stored[lib].split(".")[0] != current[lib].split(".")[0]:
                problems.append(f"{lib} {stored[lib]} (trained) vs {current[lib]} (current)")
    if problems:
        raise AppError(
            "MODEL_INCOMPATIBLE",
            "This model was trained with different library versions and cannot be loaded safely. Retrain the model or use the pinned environment.",
            409,
            details={"problems": problems},
        )


def load_artifact_bytes(model: TrainedModel, storage: LocalStorage | None = None) -> bytes:
    storage = storage or get_storage()
    if not storage.exists(model.artifact_storage_key):
        raise AppError("MODEL_INCOMPATIBLE", "The model artifact file is missing from storage.", 409)
    data = storage.read_bytes(model.artifact_storage_key)
    digest = sha256_hex(data)
    if digest != model.artifact_sha256:
        raise AppError("MODEL_INCOMPATIBLE", "Model artifact integrity check failed (hash mismatch). Loading is blocked.", 409)
    if not verify_artifact_signature(model.artifact_sha256, model.signature):
        raise AppError("MODEL_INCOMPATIBLE", "Model artifact signature verification failed. Loading is blocked.", 409)
    check_compatibility(model.library_versions_json or {})
    return data


def load_model_bundle(model: TrainedModel, storage: LocalStorage | None = None) -> dict[str, Any]:
    data = load_artifact_bytes(model, storage)
    try:
        bundle = joblib.load(io.BytesIO(data))
    except Exception:
        raise AppError("MODEL_INCOMPATIBLE", "The model artifact could not be deserialized.", 409)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise AppError("MODEL_INCOMPATIBLE", "The model artifact is not a PredictIQ bundle.", 409)
    return bundle
