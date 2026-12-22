"""Local background job runner (prototype tier).

Training, large batch predictions and reports run in a bounded thread pool so
API requests stay responsive. In production these are replaced by Celery
workers with the same service functions; the API only uses ``submit_*``.
"""
from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor

from ..config import get_settings
from ..database import SessionLocal, utcnow
from ..models.orm import JobState, PredictionBatch, Report, TrainingJob

logger = logging.getLogger("predictiq.workers")

_executor: ThreadPoolExecutor | None = None
_lock = threading.Lock()


def _get_executor() -> ThreadPoolExecutor:
    global _executor
    with _lock:
        if _executor is None:
            settings = get_settings()
            _executor = ThreadPoolExecutor(max_workers=max(1, settings.concurrent_jobs_system), thread_name_prefix="predictiq-job")
        return _executor


def _record_job_state(kind: str, ref_id: str, state: str, progress: int = 0, error: str | None = None) -> None:
    db = SessionLocal()
    try:
        row = db.query(JobState).filter(JobState.kind == kind, JobState.ref_id == ref_id).order_by(JobState.created_at.desc()).first()
        if row is None:
            row = JobState(kind=kind, ref_id=ref_id)
            db.add(row)
        row.state = state
        row.progress = progress
        row.heartbeat_at = utcnow()
        row.attempts = (row.attempts or 0) + (1 if state == "running" else 0)
        if error:
            row.last_error = error[:500]
        db.commit()
    except Exception:  # pragma: no cover
        logger.exception("Could not update job state for %s/%s", kind, ref_id)
        db.rollback()
    finally:
        db.close()


def _run_training(job_id: str) -> None:
    from ..services.automl import run_training_job

    _record_job_state("training", job_id, "running")
    try:
        run_training_job(job_id)
        _record_job_state("training", job_id, "finished", progress=100)
    except Exception as exc:  # pragma: no cover - automl records its own failures
        logger.exception("Training wrapper failed for %s", job_id)
        _record_job_state("training", job_id, "failed", error=str(exc))


def _run_batch(batch_id: str) -> None:
    from ..services.prediction import run_batch_prediction

    _record_job_state("batch_prediction", batch_id, "running")
    try:
        run_batch_prediction(batch_id)
        _record_job_state("batch_prediction", batch_id, "finished", progress=100)
    except Exception as exc:  # pragma: no cover
        logger.exception("Batch wrapper failed for %s", batch_id)
        _record_job_state("batch_prediction", batch_id, "failed", error=str(exc))


def _run_report(report_id: str) -> None:
    from ..services.report_generator import run_report_job

    _record_job_state("report", report_id, "running")
    try:
        run_report_job(report_id)
        _record_job_state("report", report_id, "finished", progress=100)
    except Exception as exc:  # pragma: no cover
        logger.exception("Report wrapper failed for %s", report_id)
        _record_job_state("report", report_id, "failed", error=str(exc))


def recover_interrupted_jobs() -> None:
    """Mark jobs left queued or running by a previous process as failed.

    Called once at application startup. The queue lives in process memory, so
    no worker is still working on these rows. Users can retry the job.
    """
    db = SessionLocal()
    try:
        now = utcnow()
        message = "The server restarted before this job finished. Retry the job."
        changed = 0
        for row in db.query(TrainingJob).filter(TrainingJob.status.in_(("queued", "running"))).all():
            row.status = "failed"
            row.error_code = "INTERRUPTED"
            row.error_message = message
            row.completed_at = now
            changed += 1
        for row in db.query(PredictionBatch).filter(PredictionBatch.status.in_(("queued", "running"))).all():
            row.status = "failed"
            row.error_message = message
            row.completed_at = now
            changed += 1
        for row in db.query(Report).filter(Report.status.in_(("queued", "running"))).all():
            row.status = "failed"
            row.error_message = message
            row.completed_at = now
            changed += 1
        db.query(JobState).filter(JobState.state.in_(("queued", "running"))).update(
            {JobState.state: "failed", JobState.last_error: message}, synchronize_session=False
        )
        db.commit()
        if changed:
            logger.warning("Marked %s interrupted job(s) as failed after restart", changed)
    except Exception:  # pragma: no cover - startup must not fail on cleanup
        logger.exception("Could not recover interrupted jobs")
        db.rollback()
    finally:
        db.close()


def submit_training_job(job_id: str) -> None:
    _get_executor().submit(_run_training, job_id)


def submit_batch_prediction(batch_id: str) -> None:
    _get_executor().submit(_run_batch, batch_id)


def submit_report(report_id: str) -> None:
    _get_executor().submit(_run_report, report_id)


def wait_for_jobs() -> None:
    """Testing helper: wait for queued jobs in this process to finish."""
    global _executor
    with _lock:
        executor = _executor
    if executor is not None:
        executor.shutdown(wait=True)
        with _lock:
            _executor = None
