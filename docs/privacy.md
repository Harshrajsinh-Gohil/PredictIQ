# Privacy and data lifecycle

This is an engineering description of how PredictIQ v1.0 handles data. The
in-app Privacy Policy (`GET /api/v1/legal/privacy`, page `/privacy`) is the
user-facing text. This document helps operators run the system in line with
that policy.

## Data the system stores

| Category | Examples | Where |
| --- | --- | --- |
| Account data | Name, email, hashed password, role, status, settings, consent versions and timestamps | `users`, `consent_records` |
| Session data | Hashed refresh token, session family, expiry, user agent, hashed IP | `auth_sessions` |
| Uploaded data | Raw uploaded files, cleaned versions, profiles and statistics | `dataset_versions`, `dataset_profiles`, storage `datasets/` |
| Models | Pipelines, input schema, metrics, explanations, baseline comparison | `trained_models`, `model_explanations`, storage `artifacts/` |
| Predictions | Inputs, outputs, warnings, batch summary, drift summary | `predictions`, `prediction_batches`, storage `batches/` |
| Reports | Generated PDF, XLSX, CSV files and metadata | `reports`, storage `reports/` |
| Audit trail | Action, actor, resource, request id, hashed IP, outcome | `audit_logs` |
| Usage | Job and prediction counters, storage bytes | `quotas_usage` |

Raw IP addresses are not stored. IP addresses are hashed with
`PREDICTIQ_IP_HASH_KEY` for rate limiting and audit records.

## Purposes

- Provide the service: accounts, datasets, training, predictions, reports and
  the assistant.
- Security: authentication, abuse prevention, audit trail.
- Quotas: enforce plan limits.

PredictIQ does not sell data and does not use uploaded data for advertising or
to train shared models. Each user's models are trained only on that user's data.

## Consent

- Registration requires accepting the Terms of Use and Privacy Policy. The
  document versions and acceptance time are stored in `consent_records`.
- LLM-assisted summaries and assistant answers are opt-in per user
  (`settings.llm_assisted`). The default is off.
- Uploading data requires the user to confirm they are authorized to use it.

## Optional LLM processing

When all of these are true, structured facts are sent to the configured LLM:

1. the operator configured `PREDICTIQ_LLM_API_KEY` (and endpoint, model);
2. the user opted in to LLM assistance;
3. the admin has not set `disable_ai_summaries`;
4. the user requested an LLM draft (report) or the assistant uses LLM mode.

What is sent: metric values, split sizes, metric names, target and feature
names, warning texts, and the user's question. What is not sent: raw dataset
rows, prediction inputs, email addresses, tokens or file contents. The numeric
guard compares numbers in the answer with stored facts and falls back to the
template if they do not match.

With no LLM configuration, no data leaves the server for summaries or
assistant answers.

## Retention

- Account data stays until the user deletes the account.
- Datasets, models, predictions and reports stay until the user deletes them
  or deletes the account.
- Sessions expire after `PREDICTIQ_REFRESH_TOKEN_DAYS` (7 days) or on revoke.
- Email tokens expire after 24 hours (verification) or 60 minutes (reset).
- Audit logs stay for accountability; they contain no raw data or secrets.
- Backups are controlled by the operator's backup rotation.

## User rights and how the system supports them

| Right | Mechanism |
| --- | --- |
| Access and portability | `GET /api/v1/users/me/export` returns a JSON export of account data, datasets metadata, jobs, models, predictions and reports metadata. Users can download datasets and reports directly. |
| Correction | Profile name and settings can be edited; dataset name and note can be edited. |
| Deletion | Deleting a dataset, model, prediction, report or training job removes the record and related files. `DELETE /api/v1/users/me` with the password deletes the account row, owned records and stored files. A deletion request record and audit entries remain. |
| Withdraw consent | Turn off LLM assistance in Settings; delete data or the account to stop processing. |
| Objection or questions | Contact the operator listed in the deployment's privacy notice. |

## Deletion details

- Deleting a dataset that has dependent jobs or models returns 409 with
  options: `delete_all` removes dependents too; `keep_models` keeps models
  usable and soft-deletes the dataset, and stored versions still count toward
  the storage quota until removed.
- Account deletion requires the password. It removes the account row, owned
  records and stored files. A `data_deletion_requests` row and audit entries
  remain with the former user id but without name, email or password hash.
- Backups and logs held by the operator are outside the app's deletion path.
  Rotate them according to your retention policy.

## Cookies and local storage

- One cookie: `predictiq_refresh` (httpOnly, SameSite=Lax, path
  `/api/v1/auth`; the `Secure` flag is on when `PREDICTIQ_ENV=production`). It
  holds the refresh token.
- Local storage in the browser: theme preference only. Access tokens stay in
  memory.

## Children and sensitive data

The service is not directed at children. Users should not upload special
category or sensitive personal data unless they have a lawful basis. Profiling
flags columns that look sensitive and excludes them from training by default.
