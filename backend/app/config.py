"""Application configuration, loaded from environment variables.

All settings are read from ``PREDICTIQ_*`` environment variables so that the
same code runs in development, testing and production without edits.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]

TERMS_VERSION = "1.0"
PRIVACY_VERSION = "1.0"
REPORT_TEMPLATE_VERSION = "1.0"
PROFILER_VERSION = "1.0"
APP_VERSION = "1.0.0"


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or value == "" else value


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, "true" if default else "false").strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    """Runtime settings with configurable defaults (blueprint section 3.3)."""

    def __init__(self) -> None:
        self.env = _env("PREDICTIQ_ENV", "development").lower()
        self.app_name = "PredictIQ"
        self.app_version = APP_VERSION
        self.app_url = _env("PREDICTIQ_APP_URL", "http://127.0.0.1:5173")
        self.api_base = "/api/v1"

        # Secrets (set real values in production).
        self.secret_key = _env("PREDICTIQ_SECRET_KEY", "dev-insecure-secret-key-change-me")
        self.jwt_secret = _env("PREDICTIQ_JWT_SECRET", self.secret_key)
        self.artifact_hmac_key = _env("PREDICTIQ_ARTIFACT_HMAC_KEY", self.secret_key + ":artifacts")
        self.ip_hash_key = _env("PREDICTIQ_IP_HASH_KEY", self.secret_key + ":ip")
        self.access_token_minutes = _env_int("PREDICTIQ_ACCESS_TOKEN_MINUTES", 15)
        self.refresh_token_days = _env_int("PREDICTIQ_REFRESH_TOKEN_DAYS", 7)
        self.download_token_seconds = _env_int("PREDICTIQ_DOWNLOAD_TOKEN_SECONDS", 300)
        self.bcrypt_time_cost = _env_int("PREDICTIQ_ARGON2_TIME_COST", 2)
        self.bcrypt_memory_cost = _env_int("PREDICTIQ_ARGON2_MEMORY_KB", 65536)
        self.argon2_parallelism = _env_int("PREDICTIQ_ARGON2_PARALLELISM", 2)
        self.hibp_check = _env_bool("PREDICTIQ_HIBP_CHECK", False)

        # Database and storage.
        default_db = (BACKEND_DIR / "predictiq.db").as_posix()
        self.database_url = _env("PREDICTIQ_DATABASE_URL", f"sqlite:///{default_db}")
        self.storage_dir = Path(_env("PREDICTIQ_STORAGE_DIR", str(BACKEND_DIR / "storage"))).resolve()

        # CORS.
        self.cors_origins = [
            o.strip()
            for o in _env(
                "PREDICTIQ_CORS_ORIGINS",
                "http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:4173",
            ).split(",")
            if o.strip()
        ]

        # Quotas and limits.
        self.max_upload_mb = _env_int("PREDICTIQ_MAX_UPLOAD_MB", 50)
        self.max_rows = _env_int("PREDICTIQ_MAX_ROWS", 1_000_000)
        self.max_cols = _env_int("PREDICTIQ_MAX_COLS", 500)
        self.max_xlsx_uncompressed_mb = _env_int("PREDICTIQ_MAX_XLSX_UNCOMPRESSED_MB", 200)
        self.xlsx_max_ratio = _env_int("PREDICTIQ_XLSX_MAX_RATIO", 100)
        self.storage_per_user_mb = _env_int("PREDICTIQ_STORAGE_PER_USER_MB", 1024)
        self.max_datasets_per_user = _env_int("PREDICTIQ_MAX_DATASETS_PER_USER", 50)
        self.training_jobs_per_day = _env_int("PREDICTIQ_TRAINING_JOBS_PER_DAY", 20)
        self.concurrent_jobs_per_user = _env_int("PREDICTIQ_CONCURRENT_JOBS_PER_USER", 1)
        self.concurrent_jobs_system = _env_int("PREDICTIQ_CONCURRENT_JOBS_SYSTEM", 4)
        self.batch_max_rows = _env_int("PREDICTIQ_BATCH_MAX_ROWS", 100_000)
        self.batch_async_threshold = _env_int("PREDICTIQ_BATCH_ASYNC_THRESHOLD", 1000)
        self.email_verified_upload_mb_threshold = _env_int("PREDICTIQ_VERIFY_UPLOAD_MB", 5)

        # Rate limits.
        self.rate_limit_per_minute = _env_int("PREDICTIQ_RATE_LIMIT_PER_MINUTE", 100)
        self.uploads_per_hour = _env_int("PREDICTIQ_UPLOADS_PER_HOUR", 10)
        self.login_attempts = _env_int("PREDICTIQ_LOGIN_ATTEMPTS", 5)
        self.login_window_minutes = _env_int("PREDICTIQ_LOGIN_WINDOW_MINUTES", 15)

        # Optional generative AI (provider-independent, OpenAI-compatible).
        self.llm_api_key = _env("PREDICTIQ_LLM_API_KEY", "")
        self.llm_base_url = _env("PREDICTIQ_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.llm_model = _env("PREDICTIQ_LLM_MODEL", "gpt-4o-mini")
        self.llm_timeout_seconds = _env_int("PREDICTIQ_LLM_TIMEOUT_SECONDS", 30)

        # Bootstrap admin (optional, for local demos).
        self.bootstrap_admin_email = _env("PREDICTIQ_BOOTSTRAP_ADMIN_EMAIL", "").strip().lower()
        self.bootstrap_admin_password = _env("PREDICTIQ_BOOTSTRAP_ADMIN_PASSWORD", "")

        # OpenAPI docs are hidden in production unless explicitly enabled.
        self.docs_enabled = _env_bool("PREDICTIQ_DOCS_ENABLED", self.env != "production")

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def storage_per_user_bytes(self) -> int:
        return self.storage_per_user_mb * 1024 * 1024

    @property
    def is_production(self) -> bool:
        return self.env == "production"

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key and self.llm_model)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
