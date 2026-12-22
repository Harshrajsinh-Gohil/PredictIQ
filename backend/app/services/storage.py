"""Private local file storage. Keys are server-generated random identifiers;
user-supplied names never become paths (blueprint section 14.1)."""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from ..config import get_settings
from ..core.errors import AppError

_SAFE_KEY = re.compile(r"^[A-Za-z0-9_\-./]+$")


class LocalStorage:
    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or get_settings().storage_dir).resolve()
        for sub in ("datasets", "artifacts", "reports", "predictions", "batches", "tmp"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def new_key(self, prefix: str, suffix: str = "") -> str:
        safe_suffix = re.sub(r"[^A-Za-z0-9.]", "", suffix)[:12]
        return f"{prefix}/{uuid.uuid4().hex}{safe_suffix}"

    def path_for(self, key: str) -> Path:
        if not key or not _SAFE_KEY.match(key) or ".." in key or key.startswith("/"):
            raise AppError("VALIDATION_ERROR", "Invalid storage key.", 400)
        path = (self.root / key).resolve()
        if self.root not in path.parents:
            raise AppError("VALIDATION_ERROR", "Invalid storage key.", 400)
        return path

    def save_bytes(self, key: str, data: bytes) -> Path:
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)
        return path

    def read_bytes(self, key: str) -> bytes:
        path = self.path_for(key)
        if not path.exists():
            raise AppError("NOT_FOUND", "Stored file not found.", 404)
        return path.read_bytes()

    def exists(self, key: str) -> bool:
        try:
            return self.path_for(key).exists()
        except AppError:
            return False

    def size(self, key: str) -> int:
        try:
            path = self.path_for(key)
            return path.stat().st_size if path.exists() else 0
        except AppError:
            return 0

    def delete(self, key: str | None) -> None:
        if not key:
            return
        try:
            path = self.path_for(key)
            if path.exists():
                path.unlink()
        except AppError:
            return

    def delete_prefix(self, prefix: str) -> None:
        base = self.path_for(prefix.rstrip("/"))
        if base.exists() and base.is_dir():
            for item in base.rglob("*"):
                if item.is_file():
                    item.unlink()


def get_storage() -> LocalStorage:
    return LocalStorage()
