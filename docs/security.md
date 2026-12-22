# Security

This document describes the security design of PredictIQ v1.0 and its known
limits. See `SECURITY.md` for the reporting process.

## Identity and sessions

- **Passwords**: Argon2id (defaults: time cost 2, memory 64 MB, parallelism 2).
  Policy: 12+ characters, upper and lower case, a number and a symbol. Common
  passwords, passwords containing the name or email, and repeated characters
  are rejected. Optional Have I Been Pwned k-anonymity check
  (`PREDICTIQ_HIBP_CHECK`).
- **Access token**: JWT (HS256) with user id, session id, role and expiry
  (default 15 minutes). The SPA keeps it in memory only; it is never written to
  local storage.
- **Refresh token**: random URL-safe value (48 bytes) in an httpOnly,
  SameSite=Lax cookie scoped to `/api/v1/auth`. The `Secure` flag is on in
  production. Only its SHA-256 hash is stored. Every refresh
  rotates the token and revokes the old session row. A revoked token used again
  revokes the whole session family.
- **CSRF**: cookie-authenticated state changes (`refresh`, `logout`,
  `logout-all`) require `X-Requested-With: PredictIQ`. Combined with SameSite
  cookies and a JSON-only API, this blocks simple cross-site form posts.
- **Revocation**: each access token carries a session id. Disabling an account,
  revoking a session, changing a password or resetting it takes effect on the
  next API call because the session row is checked on every request.
- **Enumeration**: `forgot-password` returns the same response for unknown
  emails. Cross-user resource access returns 404.

## Authorization (RBAC)

- Role `user` or `admin`. Admin routes use `require_admin` and return 403 for
  other roles.
- Every dataset, job, model, prediction, batch, report and explanation query is
  filtered by the owning user id.
- Admin quota and status changes, audit log reads and feature flag changes are
  recorded in the audit log.

## Rate limits and quotas

- Global per-identity limit `PREDICTIQ_RATE_LIMIT_PER_MINUTE` (default 100),
  keyed by user id when a valid access token is present, else by IP.
- Login throttle per email+IP and per IP (`PREDICTIQ_LOGIN_ATTEMPTS`,
  `PREDICTIQ_LOGIN_WINDOW_MINUTES`), forgot-password and registration throttles.
- Uploads per hour (`PREDICTIQ_UPLOADS_PER_HOUR`).
- User quotas: datasets, training jobs per day, concurrent jobs, batch rows,
  upload size, storage bytes. Admins can override quotas per user.
- In-memory limiter: a single process only. Restarting resets windows.

## Upload and file handling

- Extension and content checks for CSV, TSV, TXT, XLSX and XLS.
- Size limit (`PREDICTIQ_MAX_UPLOAD_MB`, default 50 MB), row limit
  (1,000,000), column limit (500).
- XLSX: zip-bomb protection through an uncompressed size limit and a
  compression ratio limit; formula cells are read as text.
- NUL bytes, binary content, malformed text encodings and empty files are
  rejected (400 or 415).
- Formula-like cells (`=`, `+`, `-`, `@`) are flagged in profiling and
  neutralized in CSV batch results and exports.
- Files are stored under random keys, never under user-supplied names.
- Files larger than 5 MB and all training jobs need a verified email.

## Model artifacts

- Fitted pipelines are saved with joblib, hashed with SHA-256 and signed with
  HMAC (`PREDICTIQ_ARTIFACT_HMAC_KEY`).
- Before loading, the registry verifies the signature over the artifact hash
  and model identity, and checks the hash of the file. A mismatch returns
  `MODEL_INCOMPATIBLE` (409). Joblib files are only loaded from the app's own
  storage after this check.
- Library and Python versions are stored with each model. A load failure is
  reported as an incompatible model, not as a server error.

## Reports and signatures

- Report download links use a signed, short-lived token (default 300 s) bound
  to the user and report. A Bearer token also works.
- Batch results and reports are sent with `Content-Disposition: attachment`,
  `X-Content-Type-Options: nosniff` and `Cache-Control: no-store`.

## HTTP headers and transport

Every response carries:

- `Content-Security-Policy`: `default-src 'self'; script-src 'self';
  style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'
  data:; connect-src 'self'; worker-src 'self' blob:; frame-ancestors 'none';
  object-src 'none'; base-uri 'none'; form-action 'self'`.
  Inline styles are allowed because Plotly injects style tags and the app uses
  a few inline style attributes. Scripts are limited to the app origin, so
  inline script injection still fails.
- `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`,
  `Permissions-Policy: geolocation=(), camera=(), microphone=(), payment=()`.
- `Strict-Transport-Security` when the request is HTTPS (directly or through a
  proxy that sets `X-Forwarded-Proto: https`).
- `X-Request-ID` for correlation with server logs.

CORS is restricted to `PREDICTIQ_CORS_ORIGINS` with credentials allowed only
for those origins.

## Secrets and configuration

- All secrets come from `PREDICTIQ_*` environment variables. `.env` is
  git-ignored and `.env.example` holds no real secrets.
- In production with the development default secret key, the server logs a
  warning at startup. Operators must set real secrets (see `SECURITY.md`).
- Error responses never include stack traces. Server logs include the request
  id and the error code.

## Audit log

Recorded actions include registration, verification, login success and failure,
logout, password reset and change, dataset upload/transform/delete, training
job creation/finish/cancel, single and batch predictions, explanation requests,
report creation and download, assistant calls (intent and method only), admin
changes and account export or deletion. Metadata never contains passwords,
tokens, raw dataset rows or full prediction inputs.

## Logging and email

- Email verification and password reset tokens are stored hashed and expire
  (24 h and 60 min). Email sending is not integrated, so the verification and
  reset links are written to the server log in every environment, including
  production containers. Tokens are returned in API responses only when
  `PREDICTIQ_ENV` is not `production`. Integrate an email sender and remove the
  log fallback before a real public production launch.
- Passwords, tokens and raw data are not written to logs.

## Privacy controls

- Consent records for Terms and Privacy versions are stored per user.
- Users can export their account data as JSON and delete their account with
  password confirmation. Deletion removes the account row, owned records and
  stored files. A deletion request record and audit entries remain.
- LLM use is opt-in per user and requires server-side configuration. Only
  structured facts are sent. The assistant refuses questions that would need
  raw rows.

## Known limits and hardening backlog

- In-memory rate limiter, login throttle and job queue: one process per
  deployment.
- SQLite has no row-level security. Protect the file with OS permissions.
- No built-in SMTP integration; email delivery is deployment-specific.
- No multi-factor authentication, no SSO.
- Admin can force templates via the `disable_ai_summaries` flag.
- Dependency scanning and container image scanning are recommended in CI
  (for example `pip-audit`, `bun audit`, image scanning) but are not enabled
  in the included workflow.
