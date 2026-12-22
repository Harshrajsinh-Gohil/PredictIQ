"""Authentication routes: register, email verification, login, refresh
rotation with reuse detection, logout, password reset and change."""
from __future__ import annotations

import uuid
from datetime import timedelta
from typing import Optional

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.orm import Session

from ...config import PRIVACY_VERSION, TERMS_VERSION, get_settings
from ...core.context import client_ip_from_request, get_client_ip, hash_ip
from ...core.deps import get_current_user
from ...core.errors import AppError
from ...core.rate_limit import limiter
from ...core.security import (
    create_access_token,
    generate_refresh_token,
    hash_password,
    hash_token,
    password_needs_rehash,
    validate_password,
    verify_password,
)
from ...database import get_db, utcnow
from ...models.orm import AuthSession, ConsentRecord, User
from ...schemas.schemas import (
    ChangePasswordRequest,
    ForgotPasswordRequest,
    LoginRequest,
    RegisterRequest,
    ResetPasswordRequest,
    VerifyEmailRequest,
)
from ...services.audit import audit
from ...services.email import consume_email_token, create_email_token, deliver_email
from .helpers import user_to_dict

router = APIRouter(prefix="/auth", tags=["auth"])

REFRESH_COOKIE = "refresh_token"
COOKIE_PATH = "/api/v1/auth"


def _set_refresh_cookie(response: Response, raw_token: str) -> None:
    settings = get_settings()
    response.set_cookie(
        key=REFRESH_COOKIE,
        value=raw_token,
        httponly=True,
        secure=settings.is_production,
        samesite="lax",
        max_age=settings.refresh_token_days * 24 * 3600,
        path=COOKIE_PATH,
    )


def _clear_refresh_cookie(response: Response) -> None:
    response.delete_cookie(key=REFRESH_COOKIE, path=COOKIE_PATH)


def _csrf_check(request: Request) -> None:
    """Double-submit style protection for cookie-authenticated endpoints.

    A custom header forces a CORS preflight, and CORS only allows the known
    frontend origin. Requests without the header are rejected.
    """
    if request.headers.get("x-requested-with") != "PredictIQ":
        raise AppError("FORBIDDEN", "CSRF check failed: missing X-Requested-With header.", 403)


def _ip_hash(request: Request) -> Optional[str]:
    return hash_ip(client_ip_from_request(request), get_settings().ip_hash_key)


def _new_session(db: Session, user: User, request: Request, family_id: str | None = None) -> tuple[AuthSession, str, str]:
    settings = get_settings()
    raw_refresh, refresh_hash = generate_refresh_token()
    now = utcnow()
    session = AuthSession(
        user_id=user.id,
        refresh_token_hash=refresh_hash,
        family_id=family_id or str(uuid.uuid4()),
        user_agent=(request.headers.get("user-agent") or "")[:300],
        ip_hash=_ip_hash(request),
        issued_at=now,
        expires_at=now + timedelta(days=settings.refresh_token_days),
    )
    db.add(session)
    db.flush()
    access = create_access_token(user.id, user.role, session.id)
    return session, raw_refresh, access


@router.post("/register", status_code=201)
def register(payload: RegisterRequest, request: Request, db: Session = Depends(get_db)):
    settings = get_settings()
    ip = client_ip_from_request(request)
    limiter.check(f"register:{ip}", 10, 3600, "Too many registration attempts. Try again later.")
    if not payload.accept_terms or not payload.accept_privacy:
        raise AppError("VALIDATION_ERROR", "You must accept the Terms of Use and Privacy Policy to register.", 422)
    email = payload.email.strip().lower()
    name = payload.name.strip()
    issues = validate_password(payload.password, email=email, name=name)
    if issues:
        raise AppError("VALIDATION_ERROR", issues[0], 422, details={"password_issues": issues})
    existing = db.query(User).filter(User.email == email).first()
    if existing is not None:
        raise AppError("CONFLICT", "An account with this email already exists.", 409)
    user = User(
        name=name,
        email=email,
        password_hash=hash_password(payload.password),
        role="user",
        status="active",
        settings_json={"theme": "light", "llm_assisted": False, "disable_ai_summaries": False, "ood_policy": "warn", "default_preset": "balanced"},
        terms_version_accepted=TERMS_VERSION,
        privacy_version_accepted=PRIVACY_VERSION,
    )
    db.add(user)
    db.flush()
    db.add(ConsentRecord(user_id=user.id, document="terms", version=TERMS_VERSION))
    db.add(ConsentRecord(user_id=user.id, document="privacy", version=PRIVACY_VERSION))
    db.commit()
    raw_token = create_email_token(db, user.id, "verify_email", 24 * 60)
    dev_token = deliver_email(db, user, "verify_email", raw_token)
    audit(db, "auth.register", actor_user_id=user.id, resource_type="user", resource_id=user.id, commit=True)
    return {
        "user": user_to_dict(user),
        "message": "Account created. Check your email for the verification link.",
        "dev_verification_token": dev_token if not settings.is_production else None,
    }


@router.post("/verify-email")
def verify_email(payload: VerifyEmailRequest, db: Session = Depends(get_db)):
    user = consume_email_token(db, "verify_email", payload.token)
    if user is None:
        raise AppError("VALIDATION_ERROR", "Verification link is invalid or has expired.", 400)
    if user.email_verified_at is None:
        user.email_verified_at = utcnow()
    db.commit()
    audit(db, "auth.email_verified", actor_user_id=user.id, resource_type="user", resource_id=user.id, commit=True)
    return {"user": user_to_dict(user), "message": "Email address verified."}


@router.post("/login")
def login(payload: LoginRequest, request: Request, response: Response, db: Session = Depends(get_db)):
    settings = get_settings()
    email = payload.email.strip().lower()
    ip = client_ip_from_request(request)
    limiter.check(
        f"login:{ip}:{email}",
        settings.login_attempts,
        settings.login_window_minutes * 60,
        "Too many login attempts. Try again later.",
    )
    limiter.check(f"login-ip:{ip}", settings.login_attempts * 6, settings.login_window_minutes * 60, "Too many login attempts from this address.")
    user = db.query(User).filter(User.email == email).first()
    ok = user is not None and user.deleted_at is None and verify_password(payload.password, user.password_hash)
    if not ok:
        audit(db, "auth.login", actor_user_id=user.id if user else None, outcome="failure", metadata={"email_hash": hash_token(email)[:16]}, commit=True)
        raise AppError("UNAUTHENTICATED", "Invalid email or password.", 401)
    if user.status != "active":
        audit(db, "auth.login", actor_user_id=user.id, outcome="failure", metadata={"reason": "disabled"}, commit=True)
        raise AppError("FORBIDDEN", "This account is disabled. Contact an administrator.", 403)
    if password_needs_rehash(user.password_hash):
        user.password_hash = hash_password(payload.password)
    user.last_login_at = utcnow()
    session, raw_refresh, access = _new_session(db, user, request)
    db.commit()
    _set_refresh_cookie(response, raw_refresh)
    audit(db, "auth.login", actor_user_id=user.id, resource_type="session", resource_id=session.id, commit=True)
    return {"user": user_to_dict(user), "access_token": access, "token_type": "bearer", "expires_in": settings.access_token_minutes * 60}


@router.post("/refresh")
def refresh(request: Request, response: Response, db: Session = Depends(get_db)):
    _csrf_check(request)
    settings = get_settings()
    raw = request.cookies.get(REFRESH_COOKIE)
    if not raw:
        raise AppError("UNAUTHENTICATED", "Refresh token cookie is missing.", 401)
    token_hash = hash_token(raw)
    session = db.query(AuthSession).filter(AuthSession.refresh_token_hash == token_hash).first()
    if session is None:
        _clear_refresh_cookie(response)
        raise AppError("UNAUTHENTICATED", "Refresh token is invalid. Sign in again.", 401)
    if session.revoked_at is not None:
        # Reuse of an already rotated/revoked token: revoke the entire family.
        db.query(AuthSession).filter(AuthSession.family_id == session.family_id, AuthSession.revoked_at.is_(None)).update(
            {AuthSession.revoked_at: utcnow()}, synchronize_session=False
        )
        db.commit()
        audit(db, "auth.refresh_reuse_detected", actor_user_id=session.user_id, resource_type="session", resource_id=session.id, outcome="failure", commit=True)
        _clear_refresh_cookie(response)
        raise AppError("UNAUTHENTICATED", "Refresh token reuse detected. All sessions in this family were revoked. Sign in again.", 401)
    if session.expires_at < utcnow():
        _clear_refresh_cookie(response)
        raise AppError("UNAUTHENTICATED", "Session has expired. Sign in again.", 401)
    user = db.get(User, session.user_id)
    if user is None or user.deleted_at is not None or user.status != "active":
        _clear_refresh_cookie(response)
        raise AppError("UNAUTHENTICATED", "Account is not available.", 401)
    # Rotate: revoke the current session row and issue a new one in the same family.
    session.revoked_at = utcnow()
    new_session, raw_refresh, access = _new_session(db, user, request, family_id=session.family_id)
    db.commit()
    _set_refresh_cookie(response, raw_refresh)
    audit(db, "auth.refresh", actor_user_id=user.id, resource_type="session", resource_id=new_session.id, commit=True)
    return {"user": user_to_dict(user), "access_token": access, "token_type": "bearer", "expires_in": settings.access_token_minutes * 60}


@router.post("/logout")
def logout(request: Request, response: Response, db: Session = Depends(get_db)):
    _csrf_check(request)
    raw = request.cookies.get(REFRESH_COOKIE)
    revoked_any = False
    session_id = None
    if raw:
        session = db.query(AuthSession).filter(AuthSession.refresh_token_hash == hash_token(raw)).first()
        if session is not None:
            session_id = session.id
            if session.revoked_at is None:
                session.revoked_at = utcnow()
                revoked_any = True
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        try:
            from ...core.security import decode_access_token

            payload = decode_access_token(auth_header.split(" ", 1)[1])
            sid = payload.get("sid")
            access_session = db.get(AuthSession, sid) if sid else None
            if access_session is not None and access_session.revoked_at is None:
                access_session.revoked_at = utcnow()
                revoked_any = True
                session_id = access_session.id
                if access_session.user_id:
                    audit(db, "auth.logout", actor_user_id=access_session.user_id, resource_type="session", resource_id=access_session.id)
        except AppError:
            pass
    db.commit()
    _clear_refresh_cookie(response)
    return {"message": "Signed out.", "revoked": revoked_any}


@router.post("/logout-all")
def logout_all(request: Request, response: Response, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _csrf_check(request)
    db.query(AuthSession).filter(AuthSession.user_id == user.id, AuthSession.revoked_at.is_(None)).update(
        {AuthSession.revoked_at: utcnow()}, synchronize_session=False
    )
    db.commit()
    _clear_refresh_cookie(response)
    audit(db, "auth.logout_all", actor_user_id=user.id, resource_type="user", resource_id=user.id, commit=True)
    return {"message": "All sessions were revoked."}


@router.post("/forgot-password")
def forgot_password(payload: ForgotPasswordRequest, request: Request, db: Session = Depends(get_db)):
    settings = get_settings()
    ip = client_ip_from_request(request)
    limiter.check(f"forgot:{ip}", 5, 3600, "Too many password reset requests. Try again later.")
    email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == email, User.deleted_at.is_(None)).first()
    dev_token = None
    if user is not None and user.status == "active":
        raw = create_email_token(db, user.id, "reset_password", 60)
        dev_token = deliver_email(db, user, "reset_password", raw)
        audit(db, "auth.password_reset_requested", actor_user_id=user.id, resource_type="user", resource_id=user.id, commit=True)
    # Generic response to avoid account enumeration.
    return {
        "message": "If an account exists for that email, a password reset link has been sent.",
        "dev_reset_token": dev_token if not settings.is_production else None,
    }


@router.post("/reset-password")
def reset_password(payload: ResetPasswordRequest, request: Request, db: Session = Depends(get_db)):
    user = consume_email_token(db, "reset_password", payload.token)
    if user is None:
        raise AppError("VALIDATION_ERROR", "Reset link is invalid or has expired.", 400)
    if user.deleted_at is not None or user.status != "active":
        raise AppError("VALIDATION_ERROR", "Account is not available.", 400)
    issues = validate_password(payload.new_password, email=user.email, name=user.name)
    if issues:
        raise AppError("VALIDATION_ERROR", issues[0], 422, details={"password_issues": issues})
    user.password_hash = hash_password(payload.new_password)
    db.query(AuthSession).filter(AuthSession.user_id == user.id, AuthSession.revoked_at.is_(None)).update(
        {AuthSession.revoked_at: utcnow()}, synchronize_session=False
    )
    db.commit()
    audit(db, "auth.password_reset", actor_user_id=user.id, resource_type="user", resource_id=user.id, commit=True)
    return {"message": "Password has been reset. Sign in with your new password."}


@router.post("/change-password")
def change_password(payload: ChangePasswordRequest, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not verify_password(payload.current_password, user.password_hash):
        audit(db, "auth.password_change", actor_user_id=user.id, outcome="failure", commit=True)
        raise AppError("UNAUTHENTICATED", "Current password is incorrect.", 401)
    issues = validate_password(payload.new_password, email=user.email, name=user.name)
    if issues:
        raise AppError("VALIDATION_ERROR", issues[0], 422, details={"password_issues": issues})
    if verify_password(payload.new_password, user.password_hash):
        raise AppError("VALIDATION_ERROR", "The new password must differ from the current password.", 422)
    current_session_id = getattr(request.state, "session_id", None)
    user.password_hash = hash_password(payload.new_password)
    now = utcnow()
    for session in db.query(AuthSession).filter(AuthSession.user_id == user.id, AuthSession.revoked_at.is_(None)).all():
        if session.id != current_session_id:
            session.revoked_at = now
    db.commit()
    audit(db, "auth.password_changed", actor_user_id=user.id, resource_type="user", resource_id=user.id, commit=True)
    return {"message": "Password changed. Other sessions were signed out."}
