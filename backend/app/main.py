"""PredictIQ FastAPI application entry point."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .api.v1 import admin, analytics, assistant, auth, datasets, health, legal, models, predictions, reports, training, users
from .config import APP_VERSION, get_settings
from .core.context import client_ip_from_request, get_request_id, new_request_id, set_client_ip, set_request_id
from .core.errors import error_body, register_exception_handlers
from .core.rate_limit import limiter
from .core.security import decode_access_token, hash_password
from .database import SessionLocal, init_db
from .models.orm import User
from .services.storage import get_storage
from .workers.runner import recover_interrupted_jobs

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("predictiq")


def _bootstrap_admin() -> None:
    settings = get_settings()
    if not (settings.bootstrap_admin_email and settings.bootstrap_admin_password):
        return
    db = SessionLocal()
    try:
        email = settings.bootstrap_admin_email.lower()
        existing = db.query(User).filter(User.email == email).first()
        if existing is not None:
            return
        admin = User(
            name="Administrator",
            email=email,
            password_hash=hash_password(settings.bootstrap_admin_password),
            role="admin",
            status="active",
            settings_json={"theme": "light", "llm_assisted": False, "disable_ai_summaries": False, "ood_policy": "warn", "default_preset": "balanced"},
        )
        from .database import utcnow

        admin.email_verified_at = utcnow()
        db.add(admin)
        db.commit()
        logger.info("Bootstrap admin account created for %s", email)
    except Exception:
        logger.exception("Bootstrap admin failed")
        db.rollback()
    finally:
        db.close()


def create_app() -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        get_storage()
        init_db()
        recover_interrupted_jobs()
        _bootstrap_admin()
        if settings.is_production and settings.secret_key.startswith("dev-insecure"):
            logger.warning("PREDICTIQ_SECRET_KEY is still the development default. Set real secrets in production.")
        yield

    docs_kwargs = {}
    if settings.docs_enabled:
        docs_kwargs = {"docs_url": "/docs", "openapi_url": "/openapi.json", "redoc_url": None}
    else:
        docs_kwargs = {"docs_url": None, "openapi_url": None, "redoc_url": None}

    app = FastAPI(
        title="PredictIQ API",
        description="AI-powered prediction and analytics platform. v1.0: tabular classification and regression with honest evaluation, explainability, reports and an optional AI assistant.",
        version=APP_VERSION,
        lifespan=lifespan,
        **docs_kwargs,
    )
    register_exception_handlers(app)

    @app.middleware("http")
    async def predictiq_middleware(request: Request, call_next):
        request_id = new_request_id()
        set_request_id(request_id)
        ip = client_ip_from_request(request)
        set_client_ip(ip)
        start = time.monotonic()
        path = request.url.path
        skip_limits = path.startswith("/health") or path.startswith("/docs") or path.startswith("/openapi") or path.startswith("/assets") or path in ("/", "/favicon.ico")
        if request.method != "OPTIONS" and not skip_limits:
            # Identify authenticated users by access token when present, else by IP.
            identity = f"ip:{ip}"
            auth_header = request.headers.get("authorization", "")
            if auth_header.lower().startswith("bearer "):
                try:
                    payload = decode_access_token(auth_header.split(" ", 1)[1])
                    identity = f"user:{payload.get('sub')}"
                except Exception:
                    pass
            allowed, retry_after = limiter.allow(f"api:{identity}", settings.rate_limit_per_minute, 60)
            if not allowed:
                response = JSONResponse(
                    status_code=429,
                    content=error_body("RATE_LIMITED", "Rate limit exceeded. Slow down and try again shortly.", {"retry_after_seconds": retry_after}),
                    headers={"Retry-After": str(retry_after), "X-Request-ID": request_id},
                )
                return response
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "geolocation=(), camera=(), microphone=(), payment=()"
        # Plotly needs inline <style> tags and inline style attributes (style-src 'unsafe-inline');
        # scripts stay restricted to the app origin.
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; worker-src 'self' blob:; "
            "frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'"
        )
        if request.headers.get("x-forwarded-proto", "").lower() == "https" or request.url.scheme == "https":
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["X-Process-Time-Ms"] = f"{(time.monotonic() - start) * 1000:.1f}"
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "X-Requested-With"],
        expose_headers=["Location", "Retry-After", "Content-Disposition", "X-Request-ID", "X-Process-Time-Ms"],
    )

    api_prefix = "/api/v1"
    app.include_router(health.router, prefix=api_prefix)
    app.include_router(auth.router, prefix=api_prefix)
    app.include_router(users.router, prefix=api_prefix)
    app.include_router(datasets.router, prefix=api_prefix)
    app.include_router(training.router, prefix=api_prefix)
    app.include_router(models.router, prefix=api_prefix)
    app.include_router(predictions.router, prefix=api_prefix)
    app.include_router(analytics.router, prefix=api_prefix)
    app.include_router(reports.router, prefix=api_prefix)
    app.include_router(assistant.router, prefix=api_prefix)
    app.include_router(admin.router, prefix=api_prefix)
    app.include_router(legal.router, prefix=api_prefix)

    # Optional: serve the built frontend from the same origin (production single-container mode).
    dist = (Path(__file__).resolve().parents[2] / "frontend" / "dist").resolve()
    if dist.exists() and (dist / "index.html").exists():
        assets = dist / "assets"
        if assets.exists():
            app.mount("/assets", StaticFiles(directory=str(assets)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa_fallback(full_path: str):
            if full_path.startswith("api/") or full_path in ("docs", "openapi.json"):
                return JSONResponse(status_code=404, content=error_body("NOT_FOUND", "Not found."))
            candidate = (dist / full_path).resolve()
            if full_path and dist in candidate.parents and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(dist / "index.html"))

    return app


app = create_app()
