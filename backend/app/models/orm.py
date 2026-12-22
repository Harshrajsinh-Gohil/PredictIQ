"""SQLAlchemy ORM models (blueprint section 9.2)."""
from __future__ import annotations

import uuid

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from ..database import Base, utcnow


def new_id() -> str:
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id = Column(String(36), primary_key=True, default=new_id)
    name = Column(String(120), nullable=False)
    email = Column(String(320), nullable=False, unique=True, index=True)
    email_verified_at = Column(DateTime, nullable=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(20), nullable=False, default="user")  # user | admin
    status = Column(String(20), nullable=False, default="active")  # active | disabled
    quota_override = Column(JSON, nullable=True)
    settings_json = Column(JSON, nullable=False, default=dict)
    terms_version_accepted = Column(String(20), nullable=True)
    privacy_version_accepted = Column(String(20), nullable=True)
    last_login_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)
    updated_at = Column(DateTime, nullable=False, default=utcnow, onupdate=utcnow)
    deleted_at = Column(DateTime, nullable=True)

    sessions = relationship("AuthSession", back_populates="user", cascade="all, delete-orphan")


class AuthSession(Base):
    __tablename__ = "auth_sessions"

    id = Column(String(36), primary_key=True, default=new_id)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    refresh_token_hash = Column(String(64), nullable=False, index=True)
    family_id = Column(String(36), nullable=False, index=True)
    user_agent = Column(String(300), nullable=True)
    ip_hash = Column(String(64), nullable=True)
    issued_at = Column(DateTime, nullable=False, default=utcnow)
    expires_at = Column(DateTime, nullable=False)
    revoked_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)

    user = relationship("User", back_populates="sessions")


class EmailToken(Base):
    __tablename__ = "email_tokens"

    id = Column(String(36), primary_key=True, default=new_id)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    purpose = Column(String(30), nullable=False)  # verify_email | reset_password
    token_hash = Column(String(64), nullable=False, index=True)
    expires_at = Column(DateTime, nullable=False)
    used_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(String(36), primary_key=True, default=new_id)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String(200), nullable=False)
    original_filename = Column(String(255), nullable=False)
    status = Column(String(30), nullable=False, default="ready")
    current_version_id = Column(String(36), nullable=True)
    source_type = Column(String(20), nullable=False, default="upload")
    license_note = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)
    updated_at = Column(DateTime, nullable=False, default=utcnow, onupdate=utcnow)
    deleted_at = Column(DateTime, nullable=True)

    versions = relationship(
        "DatasetVersion", back_populates="dataset", cascade="all, delete-orphan", order_by="DatasetVersion.version_no"
    )


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"
    __table_args__ = (UniqueConstraint("dataset_id", "version_no", name="uq_dataset_version"),)

    id = Column(String(36), primary_key=True, default=new_id)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    version_no = Column(Integer, nullable=False)
    storage_key = Column(String(300), nullable=False)
    content_sha256 = Column(String(64), nullable=False)
    rows = Column(Integer, nullable=False, default=0)
    columns = Column(Integer, nullable=False, default=0)
    encoding = Column(String(40), nullable=True)
    delimiter = Column(String(10), nullable=True)
    schema_json = Column(JSON, nullable=False, default=dict)
    parent_version_id = Column(String(36), nullable=True)
    transform_log_json = Column(JSON, nullable=False, default=list)
    size_bytes = Column(Integer, nullable=False, default=0)
    sheet_name = Column(String(255), nullable=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)

    dataset = relationship("Dataset", back_populates="versions")
    profile = relationship("DatasetProfile", back_populates="version", uselist=False, cascade="all, delete-orphan")


class DatasetProfile(Base):
    __tablename__ = "dataset_profiles"

    id = Column(String(36), primary_key=True, default=new_id)
    dataset_version_id = Column(
        String(36), ForeignKey("dataset_versions.id", ondelete="CASCADE"), nullable=False, unique=True, index=True
    )
    profile_json = Column(JSON, nullable=False, default=dict)
    quality_json = Column(JSON, nullable=False, default=dict)
    generated_at = Column(DateTime, nullable=False, default=utcnow)
    profiler_version = Column(String(20), nullable=False, default="1.0")

    version = relationship("DatasetVersion", back_populates="profile")


class TrainingJob(Base):
    __tablename__ = "training_jobs"
    __table_args__ = (
        UniqueConstraint("user_id", "idempotency_key", name="uq_training_user_idempotency"),
        Index("ix_training_user_created", "user_id", "created_at"),
    )

    id = Column(String(36), primary_key=True, default=new_id)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    dataset_version_id = Column(
        String(36), ForeignKey("dataset_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    task_type = Column(String(30), nullable=False)  # classification | regression
    target_column = Column(String(300), nullable=False)
    preset = Column(String(20), nullable=False, default="balanced")
    config_json = Column(JSON, nullable=False, default=dict)
    seed = Column(Integer, nullable=False, default=42)
    split_spec_json = Column(JSON, nullable=False, default=dict)
    status = Column(String(30), nullable=False, default="queued", index=True)
    progress = Column(Integer, nullable=False, default=0)
    stage = Column(String(40), nullable=True)
    error_code = Column(String(40), nullable=True)
    error_message = Column(Text, nullable=True)
    outcome = Column(String(40), nullable=True)  # model_created | no_reliable_model | cancelled | failed
    result_json = Column(JSON, nullable=True)
    warnings_json = Column(JSON, nullable=False, default=list)
    principal_metric = Column(String(40), nullable=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)
    queued_at = Column(DateTime, nullable=False, default=utcnow)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    cancelled_at = Column(DateTime, nullable=True)
    cancel_requested = Column(Boolean, nullable=False, default=False)
    idempotency_key = Column(String(100), nullable=True)
    worker_id = Column(String(80), nullable=True)

    candidates = relationship(
        "ModelCandidate",
        back_populates="job",
        cascade="all, delete-orphan",
        order_by="ModelCandidate.display_order",
    )


class ModelCandidate(Base):
    __tablename__ = "model_candidates"

    id = Column(String(36), primary_key=True, default=new_id)
    job_id = Column(String(36), ForeignKey("training_jobs.id", ondelete="CASCADE"), nullable=False, index=True)
    algorithm = Column(String(60), nullable=False)
    display_name = Column(String(120), nullable=False)
    params_json = Column(JSON, nullable=False, default=dict)
    status = Column(String(30), nullable=False, default="pending")  # succeeded | failed | timed_out | skipped
    failure_reason = Column(Text, nullable=True)
    train_seconds = Column(Float, nullable=False, default=0.0)
    is_baseline = Column(Boolean, nullable=False, default=False)
    simplicity_rank = Column(Integer, nullable=False, default=0)
    display_order = Column(Integer, nullable=False, default=0)
    tuning_trials = Column(Integer, nullable=False, default=0)
    cv_primary_mean = Column(Float, nullable=True)
    cv_primary_std = Column(Float, nullable=True)
    validation_primary = Column(Float, nullable=True)
    delta_vs_baseline = Column(Float, nullable=True)
    details_json = Column(JSON, nullable=False, default=dict)

    job = relationship("TrainingJob", back_populates="candidates")


class ModelEvaluation(Base):
    __tablename__ = "model_evaluations"

    id = Column(String(36), primary_key=True, default=new_id)
    candidate_id = Column(
        String(36), ForeignKey("model_candidates.id", ondelete="CASCADE"), nullable=False, index=True
    )
    split_name = Column(String(20), nullable=False)  # cv | validation | test
    metric_name = Column(String(50), nullable=False)
    metric_value = Column(Float, nullable=False)
    metric_ci_low = Column(Float, nullable=True)
    metric_ci_high = Column(Float, nullable=True)
    extra_json = Column(JSON, nullable=True)


class TrainedModel(Base):
    __tablename__ = "trained_models"

    id = Column(String(36), primary_key=True, default=new_id)
    job_id = Column(String(36), ForeignKey("training_jobs.id", ondelete="CASCADE"), nullable=False, index=True)
    candidate_id = Column(String(36), ForeignKey("model_candidates.id", ondelete="CASCADE"), nullable=False)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String(200), nullable=False)
    version_no = Column(Integer, nullable=False, default=1)
    is_active = Column(Boolean, nullable=False, default=True)
    recommended = Column(Boolean, nullable=False, default=True)
    task_type = Column(String(30), nullable=False)
    target_column = Column(String(300), nullable=False)
    algorithm = Column(String(60), nullable=False)
    artifact_storage_key = Column(String(300), nullable=False)
    artifact_sha256 = Column(String(64), nullable=False)
    signature = Column(String(128), nullable=False)
    pipeline_config_json = Column(JSON, nullable=False, default=dict)
    input_schema_json = Column(JSON, nullable=False, default=dict)
    library_versions_json = Column(JSON, nullable=False, default=dict)
    python_version = Column(String(40), nullable=False)
    calibration_json = Column(JSON, nullable=False, default=dict)
    interval_method_json = Column(JSON, nullable=False, default=dict)
    baseline_comparison_json = Column(JSON, nullable=False, default=dict)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)
    updated_at = Column(DateTime, nullable=False, default=utcnow, onupdate=utcnow)
    deleted_at = Column(DateTime, nullable=True)


class ModelExplanation(Base):
    __tablename__ = "model_explanations"

    id = Column(String(36), primary_key=True, default=new_id)
    model_id = Column(String(36), ForeignKey("trained_models.id", ondelete="CASCADE"), nullable=False, index=True)
    kind = Column(String(20), nullable=False)  # global | sample
    method = Column(String(60), nullable=False)
    data_json = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime, nullable=False, default=utcnow)


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(String(36), primary_key=True, default=new_id)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    model_id = Column(String(36), ForeignKey("trained_models.id", ondelete="CASCADE"), nullable=False, index=True)
    batch_id = Column(String(36), nullable=True, index=True)
    input_json = Column(JSON, nullable=False, default=dict)
    input_storage_key = Column(String(300), nullable=True)
    output_json = Column(JSON, nullable=False, default=dict)
    warnings_json = Column(JSON, nullable=False, default=list)
    created_at = Column(DateTime, nullable=False, default=utcnow, index=True)


class PredictionBatch(Base):
    __tablename__ = "prediction_batches"
    __table_args__ = (UniqueConstraint("user_id", "idempotency_key", name="uq_batch_user_idempotency"),)

    id = Column(String(36), primary_key=True, default=new_id)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    model_id = Column(String(36), ForeignKey("trained_models.id", ondelete="CASCADE"), nullable=False, index=True)
    status = Column(String(30), nullable=False, default="queued")
    input_storage_key = Column(String(300), nullable=True)
    output_storage_key = Column(String(300), nullable=True)
    original_filename = Column(String(255), nullable=True)
    row_count = Column(Integer, nullable=False, default=0)
    processed_rows = Column(Integer, nullable=False, default=0)
    idempotency_key = Column(String(100), nullable=True)
    error_message = Column(Text, nullable=True)
    summary_json = Column(JSON, nullable=False, default=dict)
    drift_json = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime, nullable=False, default=utcnow, index=True)
    completed_at = Column(DateTime, nullable=True)


class Report(Base):
    __tablename__ = "reports"

    id = Column(String(36), primary_key=True, default=new_id)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    job_id = Column(String(36), nullable=True)
    model_id = Column(String(36), ForeignKey("trained_models.id", ondelete="CASCADE"), nullable=False, index=True)
    format = Column(String(10), nullable=False)  # pdf | xlsx | csv
    template_version = Column(String(20), nullable=False, default="1.0")
    storage_key = Column(String(300), nullable=True)
    filename = Column(String(255), nullable=True)
    sha256 = Column(String(64), nullable=True)
    size_bytes = Column(Integer, nullable=False, default=0)
    status = Column(String(30), nullable=False, default="queued")
    error_message = Column(Text, nullable=True)
    narrative_mode = Column(String(30), nullable=False, default="template")
    include_predictions = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, nullable=False, default=utcnow, index=True)
    completed_at = Column(DateTime, nullable=True)


class JobState(Base):
    __tablename__ = "jobs_state"

    id = Column(String(36), primary_key=True, default=new_id)
    kind = Column(String(40), nullable=False)
    ref_id = Column(String(36), nullable=False, index=True)
    state = Column(String(30), nullable=False, default="queued")
    progress = Column(Integer, nullable=False, default=0)
    heartbeat_at = Column(DateTime, nullable=True)
    attempts = Column(Integer, nullable=False, default=0)
    last_error = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    __table_args__ = (Index("ix_audit_created", "created_at"),)

    id = Column(String(36), primary_key=True, default=new_id)
    actor_user_id = Column(String(36), nullable=True, index=True)
    action = Column(String(80), nullable=False)
    resource_type = Column(String(40), nullable=True)
    resource_id = Column(String(40), nullable=True)
    ip_hash = Column(String(64), nullable=True)
    request_id = Column(String(60), nullable=True)
    outcome = Column(String(20), nullable=False, default="success")
    metadata_json = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime, nullable=False, default=utcnow)


class QuotaUsage(Base):
    __tablename__ = "quotas_usage"
    __table_args__ = (UniqueConstraint("user_id", "period", name="uq_quota_user_period"),)

    id = Column(String(36), primary_key=True, default=new_id)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    period = Column(String(20), nullable=False)  # YYYY-MM or YYYY-MM-DD
    jobs_count = Column(Integer, nullable=False, default=0)
    predictions_count = Column(Integer, nullable=False, default=0)
    storage_bytes = Column(Integer, nullable=False, default=0)
    updated_at = Column(DateTime, nullable=False, default=utcnow, onupdate=utcnow)


class ConsentRecord(Base):
    __tablename__ = "consent_records"

    id = Column(String(36), primary_key=True, default=new_id)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    document = Column(String(40), nullable=False)
    version = Column(String(20), nullable=False)
    accepted_at = Column(DateTime, nullable=False, default=utcnow)


class FeatureFlag(Base):
    __tablename__ = "feature_flags"

    key = Column(String(60), primary_key=True)
    enabled = Column(Boolean, nullable=False, default=False)
    rollout_json = Column(JSON, nullable=False, default=dict)
    updated_at = Column(DateTime, nullable=False, default=utcnow, onupdate=utcnow)


class DataDeletionRequest(Base):
    __tablename__ = "data_deletion_requests"

    id = Column(String(36), primary_key=True, default=new_id)
    user_id = Column(String(36), nullable=False, index=True)
    scope = Column(String(40), nullable=False)
    requested_at = Column(DateTime, nullable=False, default=utcnow)
    completed_at = Column(DateTime, nullable=True)
