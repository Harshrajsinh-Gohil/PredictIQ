"""Pydantic request schemas with strict types and bounds (blueprint 14.1)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=120)
    email: EmailStr
    password: str = Field(min_length=1, max_length=256)
    accept_terms: bool = True
    accept_privacy: bool = True


class VerifyEmailRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token: str = Field(min_length=10, max_length=256)


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: EmailStr
    password: str = Field(min_length=1, max_length=256)


class ForgotPasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: EmailStr


class ResetPasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token: str = Field(min_length=10, max_length=256)
    new_password: str = Field(min_length=1, max_length=256)


class ChangePasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=1, max_length=256)


class UserUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(default=None, min_length=1, max_length=120)
    settings: dict[str, Any] | None = None

    @field_validator("settings")
    @classmethod
    def _validate_settings(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        allowed = {"theme", "llm_assisted", "disable_ai_summaries", "ood_policy", "default_preset"}
        unknown = set(value.keys()) - allowed
        if unknown:
            raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
        out: dict[str, Any] = {}
        if "theme" in value:
            if value["theme"] not in ("light", "dark", "system"):
                raise ValueError("theme must be light, dark or system")
            out["theme"] = value["theme"]
        if "llm_assisted" in value:
            if not isinstance(value["llm_assisted"], bool):
                raise ValueError("llm_assisted must be true or false")
            out["llm_assisted"] = value["llm_assisted"]
        if "disable_ai_summaries" in value:
            if not isinstance(value["disable_ai_summaries"], bool):
                raise ValueError("disable_ai_summaries must be true or false")
            out["disable_ai_summaries"] = value["disable_ai_summaries"]
        if "ood_policy" in value:
            if value["ood_policy"] not in ("warn", "block"):
                raise ValueError("ood_policy must be warn or block")
            out["ood_policy"] = value["ood_policy"]
        if "default_preset" in value:
            if value["default_preset"] not in ("quick", "balanced", "thorough"):
                raise ValueError("default_preset must be quick, balanced or thorough")
            out["default_preset"] = value["default_preset"]
        return out


class AccountDeleteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    password: str = Field(min_length=1, max_length=256)


class DatasetUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(default=None, min_length=1, max_length=200)
    license_note: str | None = Field(default=None, max_length=500)


class TransformRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actions: list[dict[str, Any]] = Field(min_length=1, max_length=50)


class TrainingJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: str | None = Field(default=None, max_length=36)
    dataset_version_id: str | None = Field(default=None, max_length=36)
    task_type: Literal["classification", "regression"]
    target_column: str = Field(min_length=1, max_length=300)
    preset: Literal["quick", "balanced", "thorough"] = "balanced"
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    exclude_columns: list[str] = Field(default_factory=list, max_length=500)
    features: list[str] | None = Field(default=None, max_length=500)
    include_sensitive: bool = False
    include_high_cardinality: bool = False
    acknowledge_imbalance: bool = False
    acknowledge_warnings: bool = False
    group_column: str | None = Field(default=None, max_length=300)
    sensitive_columns: list[str] = Field(default_factory=list, max_length=20)
    ordinal_columns: list[str] = Field(default_factory=list, max_length=100)
    frequency_encoding_columns: list[str] = Field(default_factory=list, max_length=100)
    target_encoding_columns: list[str] = Field(default_factory=list, max_length=100)
    numeric_imputer: Literal["median", "mean", "constant", "knn"] | None = None
    categorical_imputer: Literal["most_frequent", "constant"] | None = None
    scaling: Literal["auto", "standard", "minmax", "robust", "none"] | None = None
    winsorize_outliers: bool | None = None
    datetime_features: bool | None = None
    rare_category_min_frequency: float | None = Field(default=None, ge=0.0, le=0.5)


class ModelUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(default=None, min_length=1, max_length=200)
    notes: str | None = Field(default=None, max_length=4000)


class LocalExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input: dict[str, Any]


class SinglePredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(max_length=36)
    input: dict[str, Any]


class ReportCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(max_length=36)
    format: Literal["pdf", "xlsx", "csv"]
    narrative_mode: Literal["template", "llm"] = "template"
    include_predictions: bool = True


class AssistantChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=2000)
    model_id: str | None = Field(default=None, max_length=36)
    dataset_id: str | None = Field(default=None, max_length=36)


class AdminQuotaRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    quota_override: dict[str, int | None]

    @field_validator("quota_override")
    @classmethod
    def _validate_quota(cls, value: dict[str, int | None]) -> dict[str, int | None]:
        allowed = {"storage_bytes", "max_datasets", "training_jobs_per_day", "concurrent_jobs_per_user", "batch_max_rows", "max_upload_mb"}
        unknown = set(value.keys()) - allowed
        if unknown:
            raise ValueError(f"Unknown quota keys: {', '.join(sorted(unknown))}")
        out: dict[str, int | None] = {}
        for key, val in value.items():
            if val is not None:
                if not isinstance(val, int) or val < 0 or val > 10_000_000_000:
                    raise ValueError(f"Quota '{key}' must be a non-negative integer")
            out[key] = val
        return out


class AdminStatusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["active", "disabled"]
    reason: str | None = Field(default=None, max_length=300)


class FeatureFlagRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool
