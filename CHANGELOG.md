# Changelog

All notable changes to PredictIQ are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-22

First MVP release, built to the project blueprint v2.0 with the v1.0 scope.

### Added

- **Accounts**: registration with Terms and Privacy consent, email
  verification, login, rotating refresh sessions, logout and logout-all,
  password reset and change, session list, profile settings, account data
  export and account deletion.
- **Security**: Argon2id hashing, JWT access tokens, httpOnly refresh cookies
  with rotation and reuse detection, CSRF header on cookie-authenticated
  actions, per-user and per-IP rate limits, login throttling, RBAC, audit log,
  quotas, strict security headers, upload hardening and signed model artifacts.
- **Datasets**: CSV and Excel upload, encoding and delimiter detection,
  profiling, quality score and checks, column statistics, charts, preview,
  non-destructive cleaning with versions, task suggestions and leakage checks.
- **Training**: classification and regression AutoML with a Dummy baseline,
  preset budgets, cross-validation, seeded runs, sufficiency refusals, warning
  acknowledgement, reliability gate, `no_reliable_model` outcome, model
  comparison charts and a single held-out test evaluation.
- **Models**: detail page, input schema, evaluation metrics with intervals,
  ROC, PR, calibration, confusion matrix, residuals, error by range, SHAP
  global and local explanations, fairness checks, notes, delete.
- **Predictions**: single prediction with validation and warnings, batch CSV
  prediction with results download, drift summary, prediction history, delete.
- **Reports**: PDF, Excel and CSV reports built from stored results only,
  deterministic template summaries with an optional guarded LLM draft, signed
  download links.
- **Assistant**: deterministic template answers from structured facts, optional
  OpenAI-compatible LLM with a number guard, per-user opt-in.
- **Admin console**: users, quota overrides, account status, audit logs,
  metrics and feature flags.
- **Frontend**: 18 pages with light and dark themes, responsive layout,
  accessible charts with data-table alternatives.
- **Docs and deployment**: architecture, API, database schema, security,
  threat model, runbook, privacy, dataset register, ADRs, Dockerfile,
  docker-compose, CI workflow, synthetic sample datasets and seeding script.

### Excluded from v1.0

Time-series forecasting, clustering, anomaly detection, deep neural networks
and domain-specific engines.
