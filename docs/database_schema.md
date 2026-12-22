# Database schema

The database is created with SQLAlchemy `create_all` at startup. Default
engine: SQLite in WAL mode (`PREDICTIQ_DATABASE_URL`). All timestamps are UTC.
Primary keys are string UUIDs. Secrets (passwords, refresh tokens, email
tokens) are stored only as hashes.

## Tables

### Identity and access

| Table | Key columns | Notes |
| --- | --- | --- |
| `users` | id, name, email (unique), email_verified_at, password_hash, role (`user`/`admin`), status (`active`/`disabled`), quota_override (JSON), settings_json, terms_version_accepted, privacy_version_accepted, last_login_at, created_at, updated_at, deleted_at | Account deletion removes the row. `deleted_at` supports soft-deleted records created elsewhere. |
| `auth_sessions` | id, user_id, refresh_token_hash, family_id, user_agent, ip_hash, issued_at, expires_at, revoked_at, created_at | One row per refresh token. Rotation revokes the old row and issues a new row in the same family. Reuse of a revoked token revokes the whole family. |
| `email_tokens` | id, user_id, purpose (`verify_email`/`reset_password`), token_hash, expires_at, used_at, created_at | Single-use tokens, stored hashed |
| `consent_records` | id, user_id, document (`terms`/`privacy`), version, accepted_at | Append-only consent history |
| `quotas_usage` | id, user_id, period, jobs_count, predictions_count, storage_bytes, updated_at | Usage counters per user and period |

### Datasets

| Table | Key columns | Notes |
| --- | --- | --- |
| `datasets` | id, user_id, name, original_filename, status, current_version_id, source_type, license_note, created_at, updated_at, deleted_at | Logical dataset. Current version pointer is updated on cleaning. |
| `dataset_versions` | id, dataset_id, version_no, storage_key, content_sha256, rows, columns, encoding, delimiter, schema_json, parent_version_id, transform_log_json, size_bytes, sheet_name, created_at | Immutable raw file version. Cleaning writes a new row. |
| `dataset_profiles` | id, dataset_version_id, profile_json, quality_json, generated_at, profiler_version | Cached profiling result for a version |

### Training and models

| Table | Key columns | Notes |
| --- | --- | --- |
| `training_jobs` | id, user_id, dataset_version_id, task_type, target_column, preset, config_json, seed, split_spec_json, status, progress, stage, error_code, error_message, outcome (`model_created`/`no_reliable_model`), result_json, warnings_json, principal_metric, created_at, queued_at, started_at, completed_at, cancelled_at, cancel_requested, idempotency_key, worker_id | `result_json` stores comparison, validation, the single test evaluation, split info, fairness and warnings |
| `model_candidates` | id, job_id, algorithm, display_name, params_json, status, failure_reason, train_seconds, is_baseline, simplicity_rank, display_order, tuning_trials, cv_primary_mean, cv_primary_std, validation_primary, delta_vs_baseline, details_json | Baseline rows have is_baseline = true |
| `model_evaluations` | id, candidate_id, split_name, metric_name, metric_value, metric_ci_low, metric_ci_high, extra_json | Normalized per-candidate metrics (validation and test) |
| `trained_models` | id, job_id, candidate_id, user_id, name, version_no, is_active, recommended, task_type, target_column, algorithm, artifact_storage_key, artifact_sha256, signature, pipeline_config_json, input_schema_json, library_versions_json, python_version, calibration_json, interval_method_json, baseline_comparison_json, notes, created_at, updated_at, deleted_at | signature is an HMAC over the artifact hash and model identity. Loading verifies both. |
| `model_explanations` | id, model_id, kind (`global`), method, data_json, created_at | Global SHAP summary. Local explanations are computed on request and not stored. |

### Predictions, reports and operations

| Table | Key columns | Notes |
| --- | --- | --- |
| `predictions` | id, user_id, model_id, batch_id (nullable), input_json, input_storage_key, output_json, warnings_json, created_at | One row per single prediction and per batch row |
| `prediction_batches` | id, user_id, model_id, status, input_storage_key, output_storage_key, original_filename, row_count, processed_rows, idempotency_key, error_message, summary_json, drift_json, created_at, completed_at | Batch result file in storage |
| `reports` | id, user_id, job_id, model_id, format (`pdf`/`xlsx`/`csv`), template_version, storage_key, filename, sha256, size_bytes, status, error_message, narrative_mode (`template`/`llm`), include_predictions, created_at, completed_at | Download uses a signed token link or a Bearer token |
| `jobs_state` | id, kind, ref_id, state, progress, heartbeat_at, attempts, last_error, created_at | Shared job bookkeeping for workers |
| `audit_logs` | id, actor_user_id, action, resource_type, resource_id, ip_hash, request_id, outcome, metadata_json, created_at | No passwords, tokens or raw values |
| `feature_flags` | key, enabled, rollout_json, updated_at | Admin controlled. Domain engine flags are fixed off and return 409 if changed. |
| `data_deletion_requests` | id, user_id, scope, requested_at, completed_at | Deletion bookkeeping |

## Relationships

- `users` 1:N `datasets`, `trained_models`, `training_jobs`, `predictions`,
  `prediction_batches`, `reports`, `auth_sessions`, `email_tokens`,
  `consent_records`, `audit_logs`.
- `datasets` 1:N `dataset_versions`; each version has 0..1 `dataset_profiles`.
- `training_jobs` 1:N `model_candidates`; each candidate 1:N `model_evaluations`.
- `training_jobs` 1:0..1 `trained_models` (only when a model is created).
- `trained_models` 1:N `model_explanations`, `predictions`,
  `prediction_batches`, `reports`.

## Indexes and constraints

- Unique: `users.email`, `(dataset_id, version_no)`, `(job_id, algorithm)` for
  candidate rows where applicable, `email_tokens.token_hash`,
  `auth_sessions.refresh_token_hash`, `(user_id, period)` on `quotas_usage`,
  feature flag `key`.
- Foreign keys connect child rows to parents as described above.
- SQLite writes use WAL mode and a busy timeout so the worker threads and
  request threads can share the file.

## Migrations

The MVP creates tables from the ORM at startup. Alembic is installed as a
dependency for future schema migrations. For production upgrades, back up the
database file and storage folder before you deploy a new version (see
`docs/runbook.md`).
