"""Audit logging. Metadata must never contain secrets or raw dataset rows."""
from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from ..core.context import get_client_ip, get_request_id, hash_ip
from ..config import get_settings
from ..models.orm import AuditLog


def audit(
    db: Session,
    action: str,
    *,
    actor_user_id: str | None = None,
    resource_type: str | None = None,
    resource_id: str | None = None,
    outcome: str = "success",
    metadata: dict[str, Any] | None = None,
    ip_hash: str | None = None,
    request_id: str | None = None,
    commit: bool = False,
) -> None:
    try:
        if ip_hash is None:
            ip_hash = hash_ip(get_client_ip(), get_settings().ip_hash_key)
        row = AuditLog(
            actor_user_id=actor_user_id,
            action=action,
            resource_type=resource_type,
            resource_id=str(resource_id) if resource_id else None,
            ip_hash=ip_hash,
            request_id=request_id or get_request_id(),
            outcome=outcome,
            metadata_json=metadata or {},
        )
        db.add(row)
        if commit:
            db.commit()
    except Exception:  # pragma: no cover - audit must not break the main flow silently; log instead
        import logging

        logging.getLogger("predictiq.audit").exception("Audit write failed for action=%s", action)
        db.rollback()
