# Architecture

## Overview

PredictIQ is a two-tier web application with one deployable unit in production.

```
Browser (React SPA)
   │  HTTPS / JSON, Bearer access token in memory,
   │  httpOnly refresh cookie on /api/v1/auth
   ▼
FastAPI app (backend/app)
   ├── api/v1        routers, validation, authorization, error mapping
   ├── core          security (Argon2id, JWT, HMAC), errors, rate limit, context
   ├── services      domain logic (ingestion, profiling, AutoML, explanation, ...)
   ├── workers       bounded ThreadPoolExecutor for long jobs
   ├── models/orm    SQLAlchemy models (SQLite, WAL mode)
   └── storage/      files on disk: datasets, artifacts, batches, reports
```

In production the FastAPI process also serves `frontend/dist` and falls back to
`index.html` for client-side routes. In development Vite runs on port 5173 and
proxies `/api` to port 8000.

## Main modules

| Layer | Module | Responsibility |
| --- | --- | --- |
| API | `api/v1/auth.py`, `users.py` | Accounts, sessions, consent, export, deletion |
| API | `api/v1/datasets.py` | Upload, versions, preview, analysis, cleaning, suggestions, leakage check |
| API | `api/v1/training.py` | Training job creation and control |
| API | `api/v1/models.py` | Model list/detail, schema, evaluation, explanations |
| API | `api/v1/predictions.py` | Single and batch prediction, history |
| API | `api/v1/reports.py`, `analytics.py`, `assistant.py` | Reports, chart payloads, assistant |
| API | `api/v1/admin.py` | Users, quotas, status, audit logs, metrics, flags |
| Core | `core/security.py` | Password hashing and policy, JWT, download tokens, artifact HMAC |
| Core | `core/rate_limit.py` | Sliding-window in-memory limiter |
| Services | `ingestion.py`, `profiling.py`, `cleaning.py` | File parsing and hardening, profiling, versioned cleaning |
| Services | `task_detection.py`, `leakage.py`, `sufficiency.py` | Task suggestions, leakage warnings, hard refusals |
| Services | `preprocessing.py`, `algorithms.py`, `automl.py` | Pipelines, candidate search, reliability gate |
| Services | `evaluation.py`, `explainability.py`, `fairness.py`, `drift.py` | Metrics with intervals, SHAP, fairness, drift |
| Services | `prediction.py`, `registry.py`, `storage.py` | Inference, artifact signing and loading, file storage |
| Services | `narrative.py`, `report_generator.py`, `visualization.py` | Template/LLM summaries with number guard, PDF/XLSX/CSV, chart images |

## Training flow

1. **Upload** (`POST /datasets/upload`): file is read with size, extension,
   content, zip-ratio and shape checks. The raw file is stored under a random
   key. A dataset, version 1 and profile are created.
2. **Explore**: profiling gives column types, statistics, quality score and
   warnings. Task suggestions and leakage checks read the stored profile.
3. **Clean (optional)**: each transform action creates a new immutable version.
   The original version is never changed.
4. **Request a job** (`POST /training/jobs`): the API checks ownership, quota
   and concurrency. Hard sufficiency problems (too few rows, single class,
   target not usable) return 422 before any acknowledgement is considered.
   Warning-level issues return 409 `ACKNOWLEDGEMENT_REQUIRED` until the client
   sets `acknowledge_warnings`.
5. **Worker runs the job**:
   - builds features and a preprocessing pipeline (imputation, scaling,
     encoding) inside each model pipeline, so no test information leaks into
     fitting;
   - splits rows into train, validation and test. Group-aware splitting is used
     when a group column is set;
   - evaluates the Dummy baseline (most frequent / mean and stratified variants);
   - searches candidates by preset (quick, balanced, thorough) with
     cross-validation on train/validation;
   - applies the **reliability gate**: a model is recommended only if the
     validation improvement over the baseline is above the margin
     (0.01 for classification, 0.02 for regression), the lower bound of the
     95% paired bootstrap confidence interval of the improvement is positive,
     and the cross-validation mean also beats the baseline mean;
   - if the gate fails, the job ends with `outcome = no_reliable_model` and no
     model is created;
   - if the gate passes, the final estimator is the selected pipeline fitted on
     the training split. Classification calibration and regression conformal
     interval quantiles are fitted on the validation split. The final
     estimator is evaluated **once** on the held-out test split.
6. **Model registry**: the fitted pipeline is serialized, hashed and signed.
   Explanations, fairness checks and input schema are stored with the model.

## Predictions

- Single prediction: input is validated against the model input schema, a
  prediction is stored with warnings (for example out-of-range values) and the
  probability or interval is returned. For classification, probabilities can
  be calibrated; intervals for regression use conformal methods.
- Batch prediction: CSV with canonical feature headers. Up to
  `PREDICTIQ_BATCH_ASYNC_THRESHOLD` rows (default 1000) run synchronously and
  return 201. Larger batches queue and return 202 with a `Location` header.
  A drift summary (PSI and KS) compares batch features with training
  statistics. Output CSV cells that look like spreadsheet formulas are
  neutralized.

## Background jobs

`workers/runner.py` uses a bounded `ThreadPoolExecutor`
(`PREDICTIQ_CONCURRENT_JOBS_SYSTEM`, default 4) for training jobs, batch
predictions and report generation. Per-user concurrency is limited by
`PREDICTIQ_CONCURRENT_JOBS_PER_USER`. Job progress is mirrored in the
`jobs_state` table and in the owning row (`training_jobs`, `prediction_batches`,
`reports`). On startup, `recover_interrupted_jobs()` marks jobs left queued or running by
an earlier process as failed (`INTERRUPTED`); the client can retry them.

Because the queue, rate limiter and login throttle live in process memory, run
one process per deployment. Horizontal scaling needs a shared queue, shared
rate-limit store and shared storage.

## Storage layout

`PREDICTIQ_STORAGE_DIR` holds random-keyed files:

```
datasets/    original uploaded files per version
artifacts/   serialized model pipelines (joblib)
batches/     batch input and result CSV files
reports/     generated PDF, XLSX and CSV files
predictions/ large prediction inputs, if stored
tmp/         readiness probe
```

Keys are random UUID-based names. Paths from user input are never used as
filesystem paths. Files are created with restrictive permissions where the OS
supports it.

## Frontend

- `src/App.tsx` defines public routes and authenticated routes. Admin routes
  add a role check.
- `src/services/api.ts` holds the access token in memory, performs single-flight
  refresh on 401, adds `X-Requested-With` on cookie-authenticated auth calls and
  parses the standard error envelope.
- `src/context/AuthContext.tsx` restores a session through refresh on load.
- Pages cover landing, auth, legal/help, dashboard, datasets, dataset explorer,
  cleaning, training setup and progress, model comparison, models, model detail,
  prediction center, analytics, prediction history, assistant, report center,
  settings and admin.
- `PlotlyChart.tsx` wraps Plotly with responsive sizing and a data-table
  alternative for accessibility.
- Theme: Tailwind with a `dark` class toggle stored in local storage.

## Error format

All API errors use this shape:

```json
{"error": {"code": "ACKNOWLEDGEMENT_REQUIRED", "message": "Human readable text.", "details": {}, "request_id": "..."}}
```

`request_id` matches the `X-Request-ID` response header and log entries.
