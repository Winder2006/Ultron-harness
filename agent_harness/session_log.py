"""JSONL session log. Every record passes through the Redactor before it touches disk."""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .redact import Redactor


def _truncate(value: Any, limit: int) -> Any:
    if isinstance(value, str) and value.startswith("data:image/"):
        return f"[image data, {len(value):,} chars]"  # never write screenshots into the log
    if isinstance(value, str) and len(value) > limit:
        return value[:limit] + f"... [truncated, {len(value)} chars total]"
    if isinstance(value, dict):
        return {k: _truncate(v, limit) for k, v in value.items()}
    if isinstance(value, list):
        return [_truncate(v, limit) for v in value]
    return value


class SessionLog:
    def __init__(self, log_dir: Path, redactor: Redactor, field_limit: int = 2000):
        self.redactor = redactor
        self.field_limit = field_limit
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path = log_dir / f"session-{stamp}.jsonl"
        n = 1
        while self.path.exists():
            self.path = log_dir / f"session-{stamp}-{n}.jsonl"
            n += 1
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o600)
        self._fh = os.fdopen(fd, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def event(self, kind: str, **data: Any) -> None:
        record = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": kind, **data}
        record = self.redactor.obj(_truncate(record, self.field_limit))
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        with self._lock:  # parallel read-only tools may log from worker threads
            self._fh.write(line)
            self._fh.flush()

    def add_secrets(self, secrets) -> None:
        self.redactor.add(secrets)

    def close(self) -> None:
        self._fh.close()
