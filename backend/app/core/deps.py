"""FastAPI dependencies for authentication and role checks."""
from __future__ import annotations

from typing import Optional

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from ..database import get_db, utcnow
from ..models.orm import AuthSession, User
from .errors import AppError
from .security import decode_access_token

_bearer = HTTPBearer(auto_error=False)


def get_current_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
    db: Session = Depends(get_db),
) -> User:
    if credentials is None or not credentials.credentials:
        raise AppError("UNAUTHENTICATED", "Authentication required.", 401)
    payload = decode_access_token(credentials.credentials)
    user = db.get(User, payload.get("sub"))
    if user is None or user.deleted_at is not None:
        raise AppError("UNAUTHENTICATED", "Account not found.", 401)
    if user.status != "active":
        raise AppError("FORBIDDEN", "This account is disabled.", 403)
    session = db.get(AuthSession, payload.get("sid"))
    if session is None or session.user_id != user.id or session.revoked_at is not None:
        raise AppError("UNAUTHENTICATED", "Session has been revoked. Sign in again.", 401)
    if session.expires_at < utcnow():
        raise AppError("UNAUTHENTICATED", "Session has expired. Sign in again.", 401)
    request.state.user_id = user.id
    request.state.session_id = session.id
    return user


def require_admin(user: User = Depends(get_current_user)) -> User:
    if user.role != "admin":
        raise AppError("FORBIDDEN", "Administrator access is required.", 403)
    return user


def require_verified_email(user: User = Depends(get_current_user)) -> User:
    if user.email_verified_at is None:
        raise AppError(
            "FORBIDDEN",
            "Verify your email address before using this feature.",
            403,
            details={"reason": "email_not_verified"},
        )
    return user
