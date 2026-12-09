"""Saved browser logins ("profiles"): Playwright storage state (cookies, localStorage, IndexedDB) captured after the
user signs in themselves in a visible browser window (browser_handoff).

Profiles live in PROFILES_DIR, OUTSIDE the workspace (the model's file tools can't read them), in a 0700 folder
with 0600 files, like the API key. While a profile is loaded, its cookie and token values are secrets: tool
output and logs have them replaced (see secrets_from_state and tools/base.py dispatch).
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
MIN_SECRET_LEN = 8


class ProfileError(Exception):
    pass


def _path(directory: Path, name: str) -> Path:
    if not NAME_RE.match(name or "") or name.endswith(".json") or ".." in name:
        raise ProfileError("profile names may use letters, digits, '.', '_' and '-' (max 64), e.g. github or work-mail")
    return Path(directory) / f"{name}.json"


def default_name(url: str) -> str:
    from urllib.parse import urlsplit
    host = (urlsplit(url).hostname or "site").lower()
    host = host[4:] if host.startswith("www.") else host
    return re.sub(r"[^a-z0-9.-]", "-", host)[:64] or "site"


def save(directory: Path, name: str, state: dict, session_storage: dict | None = None) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o700)
    path = _path(directory, name)
    data = {"saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "state": state, "session_storage": session_storage or {}}
    tmp = path.with_suffix(".json.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp, path)
    return path


def load(directory: Path, name: str) -> dict:
    return load_full(directory, name)[0]


def load_full(directory: Path, name: str) -> tuple[dict, dict]:
    """(storage state, sessionStorage by origin)."""
    path = _path(directory, name)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        raise ProfileError(f"no saved login profile {name!r}" + (f"; saved: {', '.join(list_names(directory))}"
                                                                 if list_names(directory) else ""))
    with os.fdopen(fd, encoding="utf-8") as fh:
        data = json.load(fh)
    state = data.get("state") if isinstance(data, dict) else None
    if not isinstance(state, dict) or not isinstance(state.get("cookies", []), list):
        raise ProfileError(f"profile {name!r} is damaged")
    session = data.get("session_storage") or {}
    if not isinstance(session, dict) or not all(isinstance(v, dict) for v in session.values()):
        raise ProfileError(f"profile {name!r} is damaged (sessionStorage)")
    return state, session


def list_names(directory: Path) -> list[str]:
    d = Path(directory)
    return sorted(p.stem for p in d.glob("*.json")) if d.is_dir() else []


def describe(directory: Path) -> list[str]:
    rows = []
    for name in list_names(directory):
        try:
            state = load(directory, name)
        except (ProfileError, ValueError):
            rows.append(f"{name}  (damaged)")
            continue
        domains = sorted({c.get("domain", "").lstrip(".") for c in state.get("cookies", [])} - {""})
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(_path(directory, name).stat().st_mtime))
        rows.append(f"{name:<24} saved {when}  {len(state.get('cookies', []))} cookie(s)  {', '.join(domains[:6])}")
    return rows


def delete(directory: Path, name: str) -> bool:
    path = _path(directory, name)
    if path.exists():
        path.unlink()
        return True
    return False


TOKEN_MIN_LEN = 16


def _token_like(v: str) -> bool:
    return len(v) >= TOKEN_MIN_LEN and not any(ch.isspace() for ch in v)


def _strings(value, out: set, depth: int = 0) -> None:
    """Every token-like string inside a (JSON-ish) structure, e.g. IndexedDB records."""
    if depth > 12:
        return
    if isinstance(value, str):
        if value[:1] in "{[" and len(value) >= TOKEN_MIN_LEN:  # a JSON string holding tokens (it may contain spaces)
            try:
                _strings(json.loads(value), out, depth + 1)
                return
            except ValueError:
                pass
        if _token_like(value):
            out.add(value)
    elif isinstance(value, dict):
        for v in value.values():
            _strings(v, out, depth + 1)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _strings(v, out, depth + 1)


def secrets_from_state(state: dict, session_storage: dict | None = None) -> list[str]:
    """Values that must never reach the model or the logs: every cookie value (8+ characters; shorter ones would
    also match ordinary text), and token-like values (16+ characters, no whitespace) anywhere in localStorage,
    sessionStorage or IndexedDB records, including tokens inside JSON values."""
    found = {c.get("value", "") for c in state.get("cookies", []) if isinstance(c, dict)}
    tokens: set = set()
    for origin in state.get("origins", []) or []:
        for item in origin.get("localStorage", []) or []:
            _strings(str(item.get("value", "")), tokens)
        _strings(origin.get("indexedDB") or [], tokens)
    for items in (session_storage or {}).values():
        _strings(list((items or {}).values()), tokens)
    found |= tokens
    return sorted((v for v in found if len(v) >= MIN_SECRET_LEN), key=len, reverse=True)
