"""Request-scoped context helpers."""
from __future__ import annotations

import contextvars
import hashlib
import secrets
from typing import Optional

from fastapi import Request

_request_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("request_id", default=None)
_client_ip: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("client_ip", default=None)


def set_request_id(value: str) -> None:
    _request_id.set(value)


def get_request_id() -> str:
    return _request_id.get() or "-"


def new_request_id() -> str:
    return secrets.token_hex(12)


def set_client_ip(ip: Optional[str]) -> None:
    _client_ip.set(ip)


def get_client_ip() -> Optional[str]:
    return _client_ip.get()


def hash_ip(ip: Optional[str], key: str) -> Optional[str]:
    if not ip:
        return None
    return hashlib.sha256(f"{key}:{ip}".encode("utf-8")).hexdigest()[:32]


def client_ip_from_request(request: Request) -> Optional[str]:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client:
        return request.client.host
    return None
