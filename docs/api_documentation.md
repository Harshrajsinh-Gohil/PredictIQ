# API reference

Base URL: `/api/v1`. In development, interactive OpenAPI docs are at `/docs`
and the schema is at `/openapi.json`. Docs are off when
`PREDICTIQ_ENV=production` unless `PREDICTIQ_DOCS_ENABLED=true`.

## Conventions

- JSON in and out, except file uploads (`multipart/form-data`) and downloads.
- Authentication: `Authorization: Bearer <access token>`. The access token is
  returned by login, refresh and registration. It is short-lived
  (`PREDICTIQ_ACCESS_TOKEN_MINUTES`, default 15).
- Refresh cookie: `refresh_token` (httpOnly, SameSite=Lax, Secure in
  production, path `/api/v1/auth`). `POST /auth/refresh` rotates it. `refresh`, `logout` and
  `logout-all` require the header `X-Requested-With: PredictIQ`.
- List endpoints use `limit` (1–100, default varies by endpoint) and return
  `next_cursor`; pass it back as `cursor`.
- Idempotency: `POST /training/jobs` and `POST /predictions/batch` accept an
  `Idempotency-Key` header.
- Errors use one envelope:

```json
{"error": {"code": "VALIDATION_ERROR", "message": "Request validation failed.", "details": [{"loc": ["body", "email"], "message": "...", "type": "..."}], "request_id": "..."}}
```

Common codes: `VALIDATION_ERROR` (400, 413 or 422), `PARSE_FAILED` (400),
`UNAUTHENTICATED` (401), `FORBIDDEN` (403), `NOT_FOUND` (404, also used for
other users' records), `CONFLICT` (409), `ACKNOWLEDGEMENT_REQUIRED` (409),
`MODEL_INCOMPATIBLE` (409), `UNSUPPORTED_FILE` (415), `RATE_LIMITED` (429),
`SEVERE_IMBALANCE` (422, inside insuffiency details), `INTERNAL_ERROR` (500).
- Every response has `X-Request-ID`, `X-Process-Time-Ms`, and security headers.

## Health

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Liveness: status, version, time. No auth. |
| GET | `/health/ready` | Readiness: database and storage checks, environment, version. 503 when not ready. |

## Auth (`/auth`)

| Method | Path | Body / notes |
| --- | --- | --- |
| POST | `/register` | `{name, email, password, accept_terms, accept_privacy}`. 201. Creates an account. Non-production responses include `dev_verification_token` and the verification link is logged. An unverified account cannot create training jobs or upload files larger than `PREDICTIQ_VERIFY_UPLOAD_MB` (default 5 MB); those calls return 403 with `details.reason = "email_not_verified"`. |
| POST | `/verify-email` | `{token}`. Verifies the email. |
| POST | `/login` | `{email, password}`. Returns `{user, access_token, expires_in}` and sets the refresh cookie. Throttled after `PREDICTIQ_LOGIN_ATTEMPTS` failures. |
| POST | `/refresh` | Cookie + `X-Requested-With: PredictIQ`. Returns a new access token and rotates the refresh cookie. Reuse of a revoked token revokes the session family. |
| POST | `/logout` | Cookie + `X-Requested-With: PredictIQ`. Revokes the current session. |
| POST | `/logout-all` | Revokes all sessions of the user. Requires auth (Bearer or cookie + header). |
| POST | `/forgot-password` | `{email}`. Always returns the same response. Non-production responses include `dev_reset_token`; the reset link is logged. |
| POST | `/reset-password` | `{token, new_password}`. Revokes existing sessions. |
| POST | `/change-password` | `{current_password, new_password}`. Requires auth. Revokes other sessions. |

Password policy: at least 12 characters, upper and lower case letters, a number
and a symbol. Common passwords and passwords containing the user's name or
email are rejected.

## Users (`/users/me`)

| Method | Path | Description |
| --- | --- | --- |
| GET | `/me` | Current profile, settings and role |
| PATCH | `/me` | `{name?, settings?}`. Settings keys: theme, llm_assisted, disable_ai_summaries, ood_policy, default_preset |
| GET | `/me/quota` | Limits and current usage |
| GET | `/me/sessions` | Active sessions |
| DELETE | `/me/sessions/{session_id}` | Revoke one session |
| GET | `/me/export` | JSON export of the account's data |
| DELETE | `/me` | `{password}`. Deletes the account and owned data. 204. |

## Datasets (`/datasets`)

| Method | Path | Description |
| --- | --- | --- |
| POST | `/upload` | Multipart: `file` (CSV, TSV, TXT, XLSX, XLS), optional `sheet_name`, `header_row`, `encoding`, `delimiter`, `name`, `license_note`. 201 with `{dataset, version, analysis}`. |
| GET | `` | List datasets |
| GET | `/{dataset_id}` | Dataset with current version summary and profile |
| PATCH | `/{dataset_id}` | `{name?, license_note?}` |
| GET | `/{dataset_id}/versions` | Version list |
| GET | `/{dataset_id}/preview` | Query: `version_id?`, `limit` (default 50), `offset` |
| GET | `/{dataset_id}/analysis` | Full profile and quality for the current or given version |
| POST | `/{dataset_id}/transform` | `{actions: [...]}`. 201. Creates a new version. Actions: `drop_duplicates`, `drop_columns`, `rename_column`, `change_type`, `parse_date`, `trim_whitespace`, `standardize_categories`, `impute_missing`, `cap_outliers`. |
| GET | `/{dataset_id}/task-suggestions` | Suggested task types and target columns from the profile |
| GET | `/{dataset_id}/leakage-check` | Query: `target`, `task_type`, optional `version_id`, `group_column`, `include_sensitive`, `include_high_cardinality`. Returns warnings and hard errors. |
| DELETE | `/{dataset_id}` | No dependent jobs or models: deletes and returns 200. Otherwise 409 with `details.dependencies` and `options`: `delete_all` or `keep_models` (soft delete; quota still counts versions). |

Upload limits: `PREDICTIQ_MAX_UPLOAD_MB` (50), `PREDICTIQ_MAX_ROWS` (1,000,000),
`PREDICTIQ_MAX_COLS` (500), XLSX uncompressed size and compression ratio limits.
Files containing NUL bytes or unsupported formats return 400 or 415. Files over
5 MB need a verified email (403 `email_not_verified`).

## Training (`/training`)

| Method | Path | Description |
| --- | --- | --- |
| POST | `/jobs` | See body below. 202 with `{job}`. Needs a verified email (403). 409 `ACKNOWLEDGEMENT_REQUIRED` for warnings. 422 for hard sufficiency refusals (for example single class, too few rows, target not usable as a feature). 409 for quota or concurrency limits. |
| GET | `/jobs` | Query: `limit`, `cursor`, `status?` |
| GET | `/jobs/{job_id}` | Job with result, warnings and progress |
| POST | `/jobs/{job_id}/cancel` | Request cancellation |
| POST | `/jobs/{job_id}/retry` | 202. New job from the same request |
| DELETE | `/jobs/{job_id}` | 204 |

Request body (`TrainingJobRequest`):

```json
{
  "dataset_id": "uuid (or dataset_version_id)",
  "task_type": "classification | regression",
  "target_column": "churned",
  "preset": "quick | balanced | thorough",
  "seed": 42,
  "exclude_columns": [],
  "features": null,
  "include_sensitive": false,
  "include_high_cardinality": false,
  "acknowledge_imbalance": false,
  "acknowledge_warnings": false,
  "group_column": null,
  "sensitive_columns": [],
  "ordinal_columns": [],
  "frequency_encoding_columns": [],
  "target_encoding_columns": [],
  "numeric_imputer": "median | mean | constant | knn",
  "categorical_imputer": "most_frequent | constant",
  "scaling": "auto | standard | minmax | robust | none",
  "winsorize_outliers": true,
  "datetime_features": true,
  "rare_category_min_frequency": 0.01
}
```

Outcomes: `status` is `queued`, `running`, `succeeded`, `failed` or
`cancelled`. `outcome` is `model_created` or `no_reliable_model`. A job with
`no_reliable_model` is a successful, honest result.

## Models (`/models`)

| Method | Path | Description |
| --- | --- | --- |
| GET | `` | Query: `limit`, `cursor`, `task_type?` |
| GET | `/{model_id}` | Model detail with comparison, test metrics, calibration info |
| PATCH | `/{model_id}` | `{name?, notes?}` |
| DELETE | `/{model_id}` | Soft delete. 204. |
| GET | `/{model_id}/schema` | `input_schema` with feature types, ranges, categories |
| GET | `/{model_id}/evaluation` | Stored validation and test metrics, charts details, fairness |
| GET | `/{model_id}/explain` | Global SHAP explanation |
| POST | `/{model_id}/explain/local` | `{input}`. SHAP local contributions for one input |

## Predictions (`/predictions`)

| Method | Path | Description |
| --- | --- | --- |
| POST | `/single` | `{model_id, input}`. 201. Returns prediction, probability or interval, warnings and `note`. |
| POST | `/batch` | Multipart: `model_id`, `file` (CSV using canonical feature headers). Optional `Idempotency-Key`. 201 with `{batch}` when rows ≤ threshold (sync), 202 with `Location` when queued. |
| GET | `/batch/{batch_id}` | Batch status, summary and drift |
| GET | `/batch/{batch_id}/download` | Result CSV (Bearer). Formula-like cells are neutralized. |
| GET | `/history` | Query: `limit`, `cursor`, `model_id?`, `kind?` |
| GET | `/{prediction_id}` | One stored prediction |
| DELETE | `/{prediction_id}` | 204 |

## Reports (`/reports`)

| Method | Path | Description |
| --- | --- | --- |
| POST | `` | `{model_id, format: "pdf"|"xlsx"|"csv", narrative_mode: "template"|"llm", include_predictions}`. 202. Always queued. Poll the report. |
| GET | `` | Query: `limit`, `cursor`, `model_id?` |
| GET | `/{report_id}` | Status, size, filename, sha256 |
| GET | `/{report_id}/download-link` | `{url, expires_in_seconds, filename}`. Signed URL, default 300 s. |
| GET | `/{report_id}/download?token=...` | File download. Accepts a signed token or a Bearer token. |
| DELETE | `/{report_id}` | 204 |

LLM draft mode is used only when the server has a provider configured, the
user opted in, the `disable_ai_summaries` flag is off and the user asked for
`narrative_mode: "llm"`. Otherwise the template is used and the report says so.

## Analytics (`/analytics`)

| Method | Path | Description |
| --- | --- | --- |
| GET | `/{entity_id}` | Chart data for a model or dataset, assembled from stored results only |

## Assistant (`/assistant`)

| Method | Path | Description |
| --- | --- | --- |
| GET | `/status` | Whether an LLM provider is configured and whether the account opted in |
| POST | `/chat` | `{message, model_id?, dataset_id?}`. Returns `{answer, method ("template" or "llm"), ...}`. |

Template answers use structured facts only (metrics, splits, feature names,
warnings, limitations). LLM answers pass a number guard against stored facts;
if the guard fails, the template answer is returned.

## Admin (`/admin`, role `admin`)

| Method | Path | Description |
| --- | --- | --- |
| GET | `/users` | Query: `limit`, `cursor`, `q?` |
| PATCH | `/users/{user_id}/quota` | `{quota_override: {max_datasets, training_jobs_per_day, concurrent_jobs_per_user, batch_max_rows, max_upload_mb, storage_bytes}}` |
| PATCH | `/users/{user_id}/status` | `{status: "active"|"disabled", reason?}` |
| GET | `/audit-logs` | Query: `limit`, `cursor`, `action?`, `actor_user_id?` |
| GET | `/metrics` | Aggregate counts |
| GET | `/feature-flags` | Flag list |
| PATCH | `/feature-flags/{key}` | `{enabled}`. Domain engine flags are fixed off and return 409. |

## Legal (`/legal`)

| Method | Path | Description |
| --- | --- | --- |
| GET | `/terms` | Terms of Use text and version |
| GET | `/privacy` | Privacy Policy text and version |

## Quick example

```bash
# Register (development returns dev_verification_token)
curl -s -X POST http://127.0.0.1:8000/api/v1/auth/register \
  -H "Content-Type: application/json" \
  -d '{"name":"Demo","email":"demo@example.com","password":"PredictIQ-Demo-2026!","accept_terms":true,"accept_privacy":true}'

# Login and keep the token
TOKEN=$(curl -s -X POST http://127.0.0.1:8000/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"demo@example.com","password":"PredictIQ-Demo-2026!"}' | python -c "import sys,json;print(json.load(sys.stdin)['access_token'])")

# Upload a sample dataset
curl -s -X POST http://127.0.0.1:8000/api/v1/datasets/upload \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@samples/customer_churn_synthetic.csv" -F "name=Churn demo"

# Train a quick model
curl -s -X POST http://127.0.0.1:8000/api/v1/training/jobs \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"dataset_id":"<id>","task_type":"classification","target_column":"churned","preset":"quick","acknowledge_warnings":true}'
```

`samples/seed_demo.py` runs the whole flow (upload, train, predict, explain,
batch, reports, assistant) against a local server.
