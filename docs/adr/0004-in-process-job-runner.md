# ADR 0004: Bounded in-process worker instead of an external queue

- Status: Accepted
- Date: 2026-12-22

## Context

Training, large batch predictions and report generation take longer than a
normal request. The MVP must run on one computer with no Redis or message
broker. Jobs must be limited per user and per system, and must report progress.

## Decision

- `backend/app/workers/runner.py` uses a bounded `ThreadPoolExecutor`
  (`PREDICTIQ_CONCURRENT_JOBS_SYSTEM`, default 4) with a per-user concurrency
  check (`PREDICTIQ_CONCURRENT_JOBS_PER_USER`, default 1).
- Training jobs, reports and large batches are queued. Clients poll their
  resource endpoint. Small batches run synchronously.
- Progress and state are written to `jobs_state` and the owning row
  (`training_jobs`, `prediction_batches`, `reports`). On startup,
  `recover_interrupted_jobs()` marks jobs left queued or running by an earlier
  process as failed so they can be retried.
- Idempotency keys avoid duplicate jobs for repeated submissions.
- NumPy, scikit-learn, XGBoost and LightGBM release the GIL for heavy work, so
  threads keep the API responsive enough for the MVP.

## Consequences

- No extra infrastructure.
- Jobs are lost on crash; users retry them. This is acceptable for training
  and reports.
- Memory use grows with concurrent jobs. Limits are configurable.
- Running several processes breaks the queue and limits. The runbook says one
  process per deployment.

## Alternatives considered

- Celery or RQ with Redis: rejected for setup cost in the MVP.
- Process pool: heavier memory use (each process loads the ML stack) and more
  serialization work for the same benefit.
