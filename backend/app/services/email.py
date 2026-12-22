"""Email verification and password reset tokens.

No SMTP provider is configured in the local prototype. The delivery function
is an interface: in development it logs the link and returns the token so the
UI and tests can complete the flow. Plug a real provider in production.
"""
from __future__ import annotations

import logging
import secrets
from datetime import timedelta
from typing import Optional

from sqlalchemy.orm import Session

from ..database import utcnow
from ..models.orm import EmailToken, User
from ..core.security import hash_token
from ..config import get_settings

logger = logging.getLogger("predictiq.email")


def create_email_token(db: Session, user_id: str, purpose: str, ttl_minutes: int) -> str:
    raw = secrets.token_urlsafe(32)
    db.add(
        EmailToken(
            user_id=user_id,
            purpose=purpose,
            token_hash=hash_token(raw),
            expires_at=utcnow() + timedelta(minutes=ttl_minutes),
        )
    )
    db.commit()
    return raw


def consume_email_token(db: Session, purpose: str, raw_token: str) -> Optional[User]:
    token_hash = hash_token(raw_token or "")
    row = (
        db.query(EmailToken)
        .filter(
            EmailToken.token_hash == token_hash,
            EmailToken.purpose == purpose,
            EmailToken.used_at.is_(None),
        )
        .first()
    )
    if row is None or row.expires_at < utcnow():
        return None
    user = db.get(User, row.user_id)
    if user is None or user.deleted_at is not None:
        return None
    row.used_at = utcnow()
    return user


def deliver_email(db: Session, user: User, purpose: str, raw_token: str) -> Optional[str]:
    """Deliver the link. Returns the token in non-production for local flows."""
    settings = get_settings()
    if purpose == "verify_email":
        link = f"{settings.app_url}/verify-email?token={raw_token}"
        logger.info("Verification link for %s: %s", user.email, link)
    else:
        link = f"{settings.app_url}/reset-password?token={raw_token}"
        logger.info("Password reset link for %s: %s", user.email, link)
    # Store the latest link so the dev mailbox page can show it (development only).
    return raw_token if not settings.is_production else None
