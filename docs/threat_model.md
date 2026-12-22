# Threat model

Scope: PredictIQ v1.0 running as a single FastAPI process serving the SPA and
API, with SQLite and local file storage. Assets: user accounts and sessions,
uploaded datasets, trained models and artifacts, generated reports, audit
logs, secrets (JWT, artifact HMAC, IP hash, optional LLM key), and service
availability.

Actors: anonymous internet user, authenticated user (including a malicious
user with a valid account), disabled user, compromised user session, admin
(trusted but audited), operator/deployer.

## Threats and mitigations

| # | Threat | Mitigation | Residual risk |
| --- | --- | --- | --- |
| T1 | Credential stuffing or brute force on login | Argon2id slows guessing; per email+IP and per IP throttles; generic error text; audit of failures | Distributed attacks across IPs. Add MFA or WAF at the edge for public deployments. |
| T2 | Weak or leaked passwords | 12+ char policy, composition rules, common-password list, name/email check, optional HIBP check | Users can reuse strong passwords. |
| T3 | Stolen access token | 15-minute lifetime, session row checked on every request, kept in memory only | Short window before expiry or revocation. |
| T4 | Refresh token theft or replay | httpOnly SameSite cookie, hashed storage, rotation on every use, family revocation on reuse, CSRF header | Malware on the user's device can read cookies. |
| T5 | CSRF on cookie-authenticated calls | Only three auth endpoints use cookies, each requires `X-Requested-With: PredictIQ`; SameSite=Lax; JSON API | Same-origin script injection would bypass it; CSP limits script sources. |
| T6 | Cross-user data access (IDOR) | Every query filters by owning user id; other users' records return 404; admin role check | Bugs in new endpoints. Tests cover cross-user access. |
| T7 | Privilege escalation to admin | Role stored server-side; `require_admin` on all admin routes; user cannot change role via profile | Compromised admin account. |
| T8 | Malicious upload (malformed CSV, NUL bytes, binary, huge file) | Extension and content checks, size, row, column limits, encoding checks, 400/415 responses | CPU cost of parsing up to the limits. |
| T9 | XLSX zip bomb | Uncompressed size limit and compression ratio limit; sheet size limits | Files within limits can still be slow; job runs in request for upload parse. |
| T10 | Formula injection in exported files (CSV batch results, reports) | Cells starting with `=`, `+`, `-`, `@` are neutralized on export; flagged in profiling | Users who re-import data into spreadsheets should still be careful. |
| T11 | Stored XSS through dataset values or names | React escapes output; no `dangerouslySetInnerHTML`; strict CSP for scripts; plain text preview | `style-src 'unsafe-inline'` is allowed for Plotly, style-only injection cannot run script. |
| T12 | Tampered or swapped model artifact | HMAC signature over hash and model identity, file hash check before load, `MODEL_INCOMPATIBLE` | An attacker with write access to storage and the HMAC key can forge artifacts. Protect the storage folder and keys. |
| T13 | Unsafe model deserialization | Only artifacts created by the app are loaded, only after signature check; storage keys are random and not user controlled | Joblib is not a safe format for untrusted input. Never import artifacts from third parties. |
| T14 | Prompt injection or hallucinated numbers in LLM answers | LLM is optional and off by default; only structured facts are sent, never raw rows; a number guard rejects answers with numbers that are not in the stored facts and falls back to the template; question intent is classified locally | A model can still phrase facts misleadingly. Text is labelled as a draft. |
| T15 | Data exfiltration through the LLM provider | Server-side key, per-user opt-in, admin kill switch `disable_ai_summaries`; facts contain metrics and feature names | Feature names and target names are sent when the user opts in. |
| T16 | Denial of service by large or many jobs | Bounded thread pool, per-user concurrency, training jobs per day, upload rows per hour, rate limits, batch row cap | Long single requests tie up workers. Run behind a proxy with timeouts. |
| T17 | Token leakage through logs or URLs | Email tokens are logged only in development; report download tokens are short-lived and scoped; access tokens are never logged | Download URLs can appear in browser history. |
| T18 | Account enumeration | Generic login errors; consistent forgot-password response; unique email on register is unavoidable | Registration reveals whether an email exists. Accepted. |
| T19 | Session fixation or hijack after password change | Password change and reset revoke sessions | Existing access token is rejected on the next call because the session is revoked. |
| T20 | Insecure deployment defaults | Production warns on default secret; `.env.example`; docs checklist; non-root container; CORS allowlist | Operator must set secrets. The server does not refuse to start. |
| T21 | Misuse of predictions (decisions about people) | Warnings that predictions are estimates; fairness checks; sensitive column warnings; no claims of causality | Human judgement and domain rules remain the user's responsibility. |
| T22 | Data left on disk after deletion | Account deletion removes owned rows and stored files; dataset delete removes files for all versions | OS backups may retain copies until rotation. |

## Trust boundaries

1. Browser to API (HTTPS in production). Input is untrusted.
2. API to database and storage (same host or trusted volume).
3. API to optional LLM endpoint (external network, opt-in only, structured
   facts only).

## Out of scope

- Physical access to the server, OS-level compromise, supply chain attacks on
  Python or JavaScript packages (pins reduce but do not remove this risk).
- Multi-tenant isolation at the database level; this MVP uses one process and
  one database file protected by file permissions.
