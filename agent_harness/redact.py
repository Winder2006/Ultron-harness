"""Secret redaction for anything written to logs."""
from __future__ import annotations

import re
from typing import Any

REDACTED = "[REDACTED]"

# Generic shapes of API keys and tokens. Configured key values are also redacted exactly, whatever their shape.
_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"), REDACTED),                      # OpenAI-style
    (re.compile(r"\bBSA[A-Za-z0-9_\-]{20,}"), REDACTED),                       # Brave Search API
    (re.compile(r"\bfw_[A-Za-z0-9]{20,}"), REDACTED),                          # Fireworks
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"), REDACTED),                   # GitHub
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), REDACTED),                           # AWS access key id
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"), REDACTED),  # JWT
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._\-~+/=]{12,}"), r"\1 " + REDACTED),
    (re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|secret|password|passwd"
                r"|x-subscription-token|authorization)(\"?\s*[:=]\s*\"?)([^\s\"',;&]{8,})"), r"\1\2" + REDACTED),
]


class Redactor:
    def __init__(self, secrets: list[str] | tuple[str, ...] = ()):
        # Longest first so a secret that contains another is removed whole.
        self.secrets = sorted({s for s in secrets if s and len(s) >= 6}, key=len, reverse=True)

    def add(self, secrets) -> None:
        """Add secrets at runtime (e.g. the cookie values of a login profile that was just loaded)."""
        self.secrets = sorted(set(self.secrets) | {s for s in secrets if s and len(s) >= 6}, key=len, reverse=True)

    def text(self, value: str) -> str:
        for secret in self.secrets:
            value = value.replace(secret, REDACTED)
        for pattern, repl in _PATTERNS:
            value = pattern.sub(repl, value)
        return value

    def obj(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {self.text(str(k)): self.obj(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.obj(v) for v in value]
        return value
