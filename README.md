# PredictIQ

PredictIQ is an AI-powered prediction and analytics platform for tabular data.
Upload a CSV or Excel file, train a classification or regression model against a
baseline, explain the result, run single or batch predictions, and download
PDF, Excel or CSV reports.

Version 1.0 is the MVP described in the project blueprint. It makes one honest
promise: **every reported number comes from a real evaluation on your data, or
the app says that no reliable model was found.**

- Backend: FastAPI, SQLAlchemy, SQLite (WAL), scikit-learn, XGBoost, LightGBM, SHAP, Optuna
- Frontend: React 18, Vite, TypeScript, Tailwind CSS, Plotly
- Tests: pytest (unit, integration, security)

## What v1.0 does

- **Accounts and security**: Argon2id password hashing, short-lived access tokens
  in memory, rotating refresh tokens in httpOnly cookies, email verification,
  password reset, RBAC (user/admin), rate limits, audit log, quotas, signed
  artifact checks, account export and deletion.
- **Datasets**: CSV and XLSX upload with format hardening, profiling, quality
  score, leakage checks, task suggestions, preview, and non-destructive cleaning
  that creates new versions.
- **AutoML**: classification and regression with a Dummy baseline, stratified
  train/validation/test splits, cross-validation, preset search budgets
  (quick / balanced / thorough), seed control, and a reliability gate. A model
  is created only when the improvement over the baseline is real; otherwise the
  job ends with `no_reliable_model`. The test set is evaluated once, after
  selection.
- **Evaluation and explainability**: metrics with confidence intervals, ROC,
  PR, calibration, confusion matrix, residuals, error by range, SHAP global and
  local explanations, fairness checks for sensitive columns, and subgroup
  error analysis.
- **Predictions**: single prediction with input validation and warnings,
  batch prediction from CSV (small batches return at once, large ones run in a
  background job), out-of-range warnings, drift summary, prediction history.
- **Reports**: PDF, XLSX and CSV reports stored with signed download links.
  Narrative summaries use deterministic templates by default; an optional
  provider-independent LLM can be enabled and its text is checked against
  stored facts by a number guard.
- **AI assistant**: questions about stored models and datasets, answered from
  structured facts only. Templates are the default; no raw dataset rows are
  sent to any LLM.

### Out of scope for v1.0

Time-series forecasting, clustering, anomaly detection, deep neural networks,
domain-specific engines (health, finance, legal), team workspaces, billing.

## Quick start (local)

Requirements: Python 3.12 or newer (3.14 was used during development), and Bun
(or Node.js 20+ with npm). No database server is needed.

### 1. Backend

```bash
cd backend
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Data and storage default to `backend/predictiq.db` and `backend/storage/`.
On first start the database is created automatically.

For tests: `python -m pip install -r requirements-dev.txt` then `python -m pytest -q`.

### 2. Frontend

The backend also serves the built frontend at http://127.0.0.1:8000 when
`frontend/dist` exists. To use the Vite dev server with hot reload:

```bash
cd frontend
bun install
bun run dev        # http://127.0.0.1:5173, proxies /api to 127.0.0.1:8000
```

Build the production bundle with `bun run build` (runs `tsc --noEmit` first).

### 3. Try it with sample data

Two synthetic datasets are included in `samples/` (generated with
`samples/generate_samples.py`, CC0-1.0): `customer_churn_synthetic.csv`
(classification) and `house_prices_synthetic.csv` (regression).

Register an account in the UI. In development, the email verification link is
shown on screen after registration. Then upload a sample file and create a
training job.

To seed a demo account with real results through the API:

```bash
python samples/seed_demo.py --email you@example.com --password 'Your-Passphrase-2026!'
```

Use a real email domain such as `example.com` for test accounts; `.local` and
other special-use domains are rejected by email validation.

### 4. Optional admin account

```bash
cd backend
python -m app.scripts.create_admin admin@example.com "A-strong-passphrase-123" "Admin"
```

Or set `PREDICTIQ_BOOTSTRAP_ADMIN_EMAIL` and `PREDICTIQ_BOOTSTRAP_ADMIN_PASSWORD`.
Admin pages are at `/admin`.

## Configuration

All settings are read from `PREDICTIQ_*` environment variables. See
`.env.example` for the full list. Key settings:

| Variable | Default | Purpose |
| --- | --- | --- |
| `PREDICTIQ_ENV` | `development` | Set `production` to hide docs and enforce production checks |
| `PREDICTIQ_SECRET_KEY` | dev default | Root secret. **Must be changed in production.** |
| `PREDICTIQ_DATABASE_URL` | `sqlite:///backend/predictiq.db` | SQLAlchemy database URL |
| `PREDICTIQ_STORAGE_DIR` | `backend/storage` | Uploaded files, artifacts, reports |
| `PREDICTIQ_APP_URL` | `http://127.0.0.1:5173` | Base URL used in email links |
| `PREDICTIQ_CORS_ORIGINS` | local Vite origins | Allowed frontend origins |
| `PREDICTIQ_MAX_UPLOAD_MB` | `50` | Upload size limit |
| `PREDICTIQ_LLM_API_KEY` | empty | Optional LLM key; empty means templates only |
| `PREDICTIQ_LLM_BASE_URL` | OpenAI API | Any OpenAI-compatible endpoint |
| `PREDICTIQ_LLM_MODEL` | `gpt-4o-mini` | Model name for the optional assistant |

The optional LLM is off unless a key is set, and each user must opt in (or the
admin can force templates with the `disable_ai_summaries` feature flag).

## Docker

```bash
cp .env.example .env      # set PREDICTIQ_SECRET_KEY and other values
docker compose up --build
```

Open http://127.0.0.1:8000. The image builds the frontend and serves API and
UI from one container on port 8000. Data is kept in the `predictiq-data`
volume. Run exactly one container/worker: background jobs, rate limits and
login throttling are stored in process memory.

Verify a running container (health, built SPA, login, refresh rotation, CSRF
check, and with `--full` the upload, training, prediction, report and
assistant flow):

```bash
docker compose logs predictiq > smoke.log
python samples/deploy_smoke.py --base-url http://127.0.0.1:8000 \
  --email smoke@example.com --password 'Strong-Pass-2026!Zq' \
  --register --verify-from-log smoke.log --full
```

Email sending is not integrated. In the container, the verification link is
written to the container log. The smoke script reads the last link from
`smoke.log`. `.env.example` sets `PREDICTIQ_APP_URL=http://127.0.0.1:8000` so
the logged link opens the app in the container.

## Project structure

```
backend/
  app/
    api/v1/        FastAPI routers (auth, datasets, training, models, predictions, analytics, reports, assistant, admin, users, legal, health)
    core/          security, dependencies, errors, rate limit, request context
    models/        SQLAlchemy ORM
    schemas/       Pydantic request models
    services/      ingestion, profiling, cleaning, leakage, sufficiency, AutoML, evaluation, explainability, fairness, prediction, drift, narrative, reports, storage
    workers/       bounded in-process job runner
    scripts/       create_admin
  tests/           unit, integration, security
frontend/
  src/             pages, components, layouts, services, context, utils
docs/              architecture, API, security, threat model, runbook, privacy, dataset register, ADRs
deploy/docker/     Dockerfile
samples/           synthetic sample data and scripts
.github/workflows/ CI
```

## Documentation

- [Architecture](docs/architecture.md)
- [API reference](docs/api_documentation.md) (live OpenAPI at `/docs` in development)
- [Database schema](docs/database_schema.md)
- [Security](docs/security.md) and [threat model](docs/threat_model.md)
- [Operations runbook](docs/runbook.md)
- [Privacy and data lifecycle](docs/privacy.md)
- [Dataset register](docs/dataset_register.md)
- [Architecture decisions](docs/adr/)

## Honest limits

- Predictions are statistical estimates, not guarantees. Explanations describe
  what the model learned, not real-world causes.
- Metrics on small test sets are uncertain. Confidence intervals are shown for
  that reason.
- The built-in in-memory queue, rate limiter and SQLite database suit a single
  process. Scale-out needs shared storage, a shared queue and a shared limiter.
- The optional LLM features were built to fail safe to templates. They are not
  required for any core feature.

## License

MIT. See [LICENSE](LICENSE). Sample datasets are CC0-1.0.
