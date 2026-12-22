"""Health routes (no sensitive details)."""
from __future__ import annotations

from fastapi import APIRouter, Response
from sqlalchemy import text

from ...config import APP_VERSION, get_settings
from ...database import SessionLocal, utcnow
from ...services.storage import get_storage

router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    return {"status": "ok", "version": APP_VERSION, "time": utcnow().isoformat() + "Z"}


@router.get("/health/ready")
def ready(response: Response):
    checks = {"database": "ok", "storage": "ok"}
    ok = True
    db = SessionLocal()
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        checks["database"] = "unavailable"
        ok = False
    finally:
        db.close()
    try:
        storage = get_storage()
        key = storage.new_key("tmp", ".probe")
        storage.save_bytes(key, b"ok")
        storage.delete(key)
    except Exception:
        checks["storage"] = "unavailable"
        ok = False
    if not ok:
        response.status_code = 503
    return {"status": "ready" if ok else "not_ready", "checks": checks, "environment": get_settings().env, "version": APP_VERSION}
