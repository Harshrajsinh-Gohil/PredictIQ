# Operations runbook

PredictIQ v1.0 runs as one process. Background jobs, rate limits and login
throttling are in memory, so do not start several workers or replicas against
one deployment.

## Start and stop

Local development:

```bash
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Docker:

```bash
cp .env.example .env      # set secrets first
docker compose up --build -d
docker compose logs -f predictiq
docker compose down       # keeps the data volume
```

On first start the app creates the SQLite database and the storage folders in
`PREDICTIQ_STORAGE_DIR`.

## Health checks

- `GET /api/v1/health` — liveness. Expect `{"status":"ok","version":"1.0.0",...}`.
- `GET /api/v1/health/ready` — readiness. Checks the database (`SELECT 1`) and a
  storage write probe. Returns 503 when either fails.

The Docker image has a `HEALTHCHECK` on the readiness endpoint.

## Logs

The app logs to standard output. Each line includes a request id where
relevant. Email sending is not integrated, so verification and reset links are
written to the log in every environment, including production containers. Read
them with `docker compose logs predictiq | grep 'link for'`. Tokens are
returned in API responses only outside production.

Useful checks:

- `X-Request-ID` response header matches the log line.
- Startup warning about the development secret key means
  `PREDICTIQ_SECRET_KEY` is still the default.
- Training jobs log their start, selected model or `no_reliable_model` outcome.

## Backup and restore

Everything persistent is in two places:

1. Database file: `PREDICTIQ_DATABASE_URL` (default `backend/predictiq.db` with
   `-wal` and `-shm` files).
2. Storage folder: `PREDICTIQ_STORAGE_DIR` (datasets, artifacts, batches,
   reports).

Backup steps:

```bash
# Stop the service first, or use sqlite3 .backup for a hot copy.
docker compose stop predictiq
docker run --rm -v predictiq_predictiq-data:/data -v "$PWD":/backup alpine \
  tar czf /backup/predictiq-backup-$(date +%F).tgz -C /data .
docker compose start predictiq
```

For a local run, stop uvicorn and copy `backend/predictiq.db*` and
`backend/storage/` together. The database and storage must come from the same
moment or artifacts and reports will not match their records.

Restore: stop the service, replace the database files and storage folder from
one backup, then start. Check `/api/v1/health/ready` and sign in.

## Common problems

| Symptom | Likely cause | Action |
| --- | --- | --- |
| 503 from `/health/ready` | Database path not writable, or storage folder read-only | Check permissions and free disk space; the container user must own `/data`. |
| Startup fails with address in use | Another process on port 8000 | Stop the old process or change the port. |
| Register works but training returns 403 | Email not verified | Open the verification link. In development it is shown on screen and logged. |
| Training returns 409 `ACKNOWLEDGEMENT_REQUIRED` | Warnings need acknowledgement | Submit again with `acknowledge_warnings: true` (and `acknowledge_imbalance` if asked). |
| Training returns 422 | Hard sufficiency refusal | Read `details` (rows, classes, leakage errors) and fix the dataset or target. |
| Job ends with `no_reliable_model` | No candidate beat the baseline reliably | This is a valid result. Show it to the user; try more data, better features or another target. |
| Report stuck in `queued` | Worker busy or restarted | Check logs; retry after other jobs finish. Restart fails interrupted jobs so they can be retried. |
| Batch is queued for long | Large batch or busy worker | Poll `GET /predictions/batch/{id}`. |
| 429 responses | Rate limit or login throttle | Wait for `Retry-After` seconds. Restart clears in-memory windows. |
| Upload 415 or 400 | Unsupported format or malformed content | Check the file type, encoding and content. |
| Model fails with `MODEL_INCOMPATIBLE` | Artifact changed, missing, or library version mismatch | Retrain the model. Do not edit files in storage by hand. |

## Smoke check after deploy

Run the deployment smoke test against a fresh or running server. It checks
health, the built SPA, security headers, login, refresh rotation, the CSRF
header check, and with `--full` the upload, training, prediction, batch,
report and assistant flow:

```bash
docker compose logs predictiq > smoke.log
python samples/deploy_smoke.py --base-url http://127.0.0.1:8000 \
  --email smoke@example.com --password 'Strong-Pass-2026!Zq' \
  --register --verify-from-log smoke.log --full
```

Use a password that does not contain the email name. The default login throttle
allows 5 attempts per email and IP in 15 minutes. The script uses 3 logins
with `--full`. Restart clears the in-memory counters.

## Admin tasks

- Create or promote an admin:
  `cd backend && python -m app.scripts.create_admin admin@example.com "Strong-Passphrase-2026!" "Name"`.
- Bootstrap admin on first start: set `PREDICTIQ_BOOTSTRAP_ADMIN_EMAIL` and
  `PREDICTIQ_BOOTSTRAP_ADMIN_PASSWORD`.
- Disable a user: Admin Console or
  `PATCH /api/v1/admin/users/{id}/status {"status":"disabled","reason":"..."}`.
  Active sessions stop working on the next request.
- Quota override: `PATCH /api/v1/admin/users/{id}/quota`.
- Force template-only summaries: set the `disable_ai_summaries` feature flag.
- Review `GET /api/v1/admin/audit-logs` or the Admin Console.

## Secret rotation

- `PREDICTIQ_JWT_SECRET`: rotating it invalidates all access tokens. Refresh
  sessions continue until they expire or are revoked. Users sign in again.
- `PREDICTIQ_ARTIFACT_HMAC_KEY`: rotating it makes existing models fail
  signature checks (`MODEL_INCOMPATIBLE`). Rotate only if you accept that
  existing models must be retrained, or keep the old key to verify old models.
- `PREDICTIQ_SECRET_KEY`: changing it affects any derived keys. Set the three
  specific keys explicitly in production to control this.
- `PREDICTIQ_LLM_API_KEY`: rotate at the provider, then restart the process.

## Upgrades

1. Back up the database and storage folder.
2. Pull the new code or image.
3. Review `CHANGELOG.md` for schema or behavior changes.
4. Rebuild and restart. The app creates missing tables at startup; it does not
   alter existing ones. For column changes, migrate the database manually or
   with Alembic before restart.
5. Check `/api/v1/health/ready` and run a quick smoke test: sign in, open a
   model, generate a report.

## Scaling notes

If you need more throughput: move the job runner to an external queue, move
rate limits and throttles to Redis, replace SQLite with a server database and
replace local storage with object storage. Keep the same API contracts.
