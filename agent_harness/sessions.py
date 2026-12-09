"""Save and resume conversations. Files live in SESSIONS_DIR (outside the workspace), mode 600, with configured
API keys redacted. Loaded files are validated so a damaged or hand-edited file can't produce an invalid request.

History: every interactive or one-shot session is autosaved as auto-<start time>.json (the newest MAX_AUTOSAVES are
kept) and also as last.json. Each file carries a short description (first and last request, files written) so
/history, --resume and the history tool can list, search and recap earlier work without loading it all."""
from __future__ import annotations

import json
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path

from .context import DROPPED_NOTE, SUMMARY_HEADER, is_exchange_start, is_summary, message_text, strip_images
from .redact import Redactor

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
ROLES = {"system", "user", "assistant", "tool"}
AUTO_PREFIX = "auto-"
MAX_AUTOSAVES = 50
MAX_FILE_BYTES = 50_000_000
FILE_TOOLS = ("write_file", "edit_file", "edit_files")


class SessionError(Exception):
    pass


def _path(directory: Path, name: str) -> Path:
    if not NAME_RE.match(name or "") or name.endswith(".json"):
        raise SessionError("session names may use letters, digits, '.', '_' and '-' (max 64), e.g. research-1")
    return directory / f"{name}.json"


def _request_text(m: dict) -> str:
    text = message_text(m)
    return (text[len(DROPPED_NOTE):] if text.startswith(DROPPED_NOTE) else text).strip()


def requests_of(messages: list[dict]) -> list[str]:
    """The user's own requests (not harness check-ins, not the context summary), oldest first."""
    return [_request_text(m) for m in messages if is_exchange_start(m) and not is_summary(m)]


def files_of(messages: list[dict]) -> list[str]:
    """Workspace paths written or edited with the file tools, in first-touched order."""
    files: list[str] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") not in FILE_TOOLS:
                continue
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                continue
            if not isinstance(args, dict):
                continue
            paths = [args.get("path")] + [e.get("path") for e in args.get("edits") or [] if isinstance(e, dict)]
            for p in paths:
                if isinstance(p, str) and p and p not in files:
                    files.append(p)
    return files


def describe(messages: list[dict]) -> dict:
    requests = requests_of(messages)
    return {"title": requests[0][:160] if requests else "", "last_request": requests[-1][:240] if requests else "",
            "requests": len(requests), "files": files_of(messages)[-40:],
            "summarized": any(is_summary(m) for m in messages)}


def save(directory: Path, name: str, messages: list[dict], model: str, redactor: Redactor,
         autosave_of: str | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o700)
    path = _path(directory, name)
    data = {"version": 1, "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": model,
            "meta": redactor.obj(describe(messages)), "messages": redactor.obj(strip_images(messages))}
    if autosave_of:
        data["autosave_of"] = autosave_of   # 'last' is a copy of this autosave
    tmp = path.with_suffix(".json.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return path


def validate(messages) -> list[dict]:
    if not isinstance(messages, list) or not messages:
        raise SessionError("session has no messages")
    pending: set[str] = set()
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            raise SessionError(f"message {i} has an invalid role")
        if m["role"] == "assistant":
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict) or not tc.get("id"):
                    raise SessionError(f"message {i} has a tool call without an id")
                pending.add(tc["id"])
        elif m["role"] == "tool":
            if m.get("tool_call_id") not in pending:
                raise SessionError(f"message {i} answers an unknown tool call")
            pending.discard(m["tool_call_id"])
        content = m.get("content")
        if isinstance(content, list):  # harness attachment messages: text parts (images are not saved)
            if m["role"] != "user" or not all(isinstance(p, dict) and p.get("type") == "text"
                                              and isinstance(p.get("text"), str) for p in content):
                raise SessionError(f"message {i} has unsupported content parts")
        elif content is not None and not isinstance(content, str):
            raise SessionError(f"message {i} has non-text content")
    if pending:
        raise SessionError("session ends with unanswered tool calls")
    return messages


def _read(directory: Path, name: str) -> dict:
    """A saved session's data. Refuses symlinks (O_NOFOLLOW), non-regular files and huge files."""
    path = _path(directory, name)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        raise SessionError(f"no saved session named {name!r} (see /history)") from None
    except OSError as e:
        raise SessionError(f"could not open {path.name}: {e.strerror or e}") from None
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_FILE_BYTES:
        os.close(fd)
        raise SessionError(f"{path.name} is not a regular file" if not stat.S_ISREG(st.st_mode)
                           else f"{path.name} is too large to load")
    with os.fdopen(fd, "rb") as fh:
        try:
            data = json.loads(fh.read().decode("utf-8"))
        except (OSError, ValueError) as e:
            raise SessionError(f"could not read {path.name}: {e}") from None
    if not isinstance(data, dict):
        raise SessionError(f"{path.name} is not a saved session")
    return data


def load(directory: Path, name: str) -> tuple[list[dict], str]:
    data = _read(directory, name)
    return validate(data.get("messages")), str(data.get("model") or "")


def autosave(directory: Path, name: str, messages: list[dict], model: str, redactor: Redactor,
             keep: int = MAX_AUTOSAVES) -> Path:
    """Save this session under its own name and as 'last', then keep only the newest `keep` autosaves."""
    keep_legacy_last(directory)
    path = save(directory, name, messages, model, redactor)
    save(directory, "last", messages, model, redactor, autosave_of=name)
    prune(directory, keep)
    return path


def keep_legacy_last(directory: Path) -> str | None:
    """Before history existed, only last.json was kept. If it isn't a copy of an autosave, move it to its own
    auto-<time>.json so the next autosave doesn't overwrite it. Returns the new name, if any."""
    last = directory / "last.json"
    if not last.is_file() or last.is_symlink():
        return None
    try:
        data = _read(directory, "last")
    except SessionError:
        return None
    if data.get("autosave_of"):
        return None
    try:
        when = datetime.fromisoformat(str(data.get("saved_at"))).astimezone(timezone.utc)
        name = AUTO_PREFIX + when.strftime("%Y%m%dT%H%M%SZ")
    except ValueError:
        name = AUTO_PREFIX + "earlier"
    target = directory / f"{name}.json"
    if target.exists() or target.is_symlink():
        return None
    os.replace(last, target)   # keeps its time, so it sorts where it belongs in /history
    return name


def prune(directory: Path, keep: int = MAX_AUTOSAVES) -> int:
    """Delete autosaves (auto-*.json, regular files only) beyond the newest `keep`. Named saves are never touched."""
    autos = [p for p in directory.glob(f"{AUTO_PREFIX}*.json") if p.is_file() and not p.is_symlink()]
    autos.sort(key=_mtime, reverse=True)
    for p in autos[keep:]:
        p.unlink()
    return max(0, len(autos) - keep)


def _when(saved_at) -> str:
    try:
        return datetime.fromisoformat(saved_at).astimezone().strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return str(saved_at or "?")


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def history(directory: Path, exclude=()) -> list[dict]:
    """Saved sessions, newest first, with their descriptions. 'last' (a copy of the newest autosave) and the names
    in `exclude` (the session in progress) are left out. Unreadable files are skipped."""
    if not directory or not directory.is_dir():
        return []
    rows = []
    for p in sorted(directory.glob("*.json"), key=_mtime, reverse=True):
        name = p.stem
        if name == "last" or name in exclude or p.is_symlink() or not NAME_RE.match(name):
            continue
        try:
            data = _read(directory, name)
            messages = data.get("messages") if isinstance(data.get("messages"), list) else []
            meta = describe(messages)        # worked out from the messages, never taken from the file
        except (SessionError, AttributeError, TypeError):
            continue
        rows.append({**meta, "name": name, "saved_at": str(data.get("saved_at") or ""),
                     "when": _when(data.get("saved_at")), "model": str(data.get("model") or ""),
                     "messages": len(messages)})
    return rows


def resolve(directory: Path, choice: str, exclude=()) -> str:
    """A session name from what the user typed: '' or 'latest' (the newest other session), a number from /history,
    or a name."""
    choice = (choice or "").strip()
    if choice in ("", "latest") or choice.isdigit():
        rows = history(directory, exclude)
        index = int(choice) - 1 if choice.isdigit() else 0
        if not rows:
            raise SessionError("no earlier sessions saved yet")
        if not 0 <= index < len(rows):
            raise SessionError(f"/history lists {len(rows)} session(s); there is no number {choice}")
        return rows[index]["name"]
    return choice


def search(directory: Path, query: str, exclude=(), limit: int = 10) -> list[dict]:
    """Sessions whose requests or answers contain `query` (any case), newest first, with a few snippets."""
    needle = query.lower().strip()
    found = []
    for row in history(directory, exclude):
        try:
            messages = _read(directory, row["name"]).get("messages") or []
        except SessionError:
            continue
        snippets = []
        for m in messages:
            if m.get("role") not in ("user", "assistant") or is_summary(m):
                continue
            text = message_text(m)
            at = text.lower().find(needle)
            if at >= 0:
                start = max(0, at - 80)
                snippets.append(("USER: " if m["role"] == "user" else "ULTRON: ")
                                + ("..." if start else "") + text[start:at + len(needle) + 120].replace("\n", " "))
            if len(snippets) >= 3:
                break
        if snippets:
            found.append({**row, "snippets": snippets})
        if len(found) >= limit:
            break
    return found


def _final_reply(segment: list[dict]) -> str:
    for m in reversed(segment):
        if m.get("role") == "assistant" and (m.get("content") or "").strip() and not m.get("tool_calls"):
            return m["content"].strip()
    for m in reversed(segment):
        if m.get("role") == "assistant" and (m.get("content") or "").strip():
            return m["content"].strip()
    return "(no reply)"


def _last_plan(messages: list[dict]) -> str:
    plan_calls = {tc.get("id") for m in messages if m.get("role") == "assistant" for tc in m.get("tool_calls") or []
                  if (tc.get("function") or {}).get("name") == "update_plan"}
    for m in reversed(messages):
        if m.get("role") == "tool" and m.get("tool_call_id") in plan_calls and "Plan (" in (m.get("content") or ""):
            text = m["content"]
            return text[text.index("Plan ("):].split("\nTip:")[0].split("\nNext:")[0].split("\nAll steps")[0]
    return ""


def recap(directory: Path, name: str, max_chars: int = 7000) -> tuple[str, bool]:
    """A compact recap of a saved session: its requests and the final replies, the files written, the last plan.
    Returns (text, had_web_content)."""
    data = _read(directory, name)
    messages = validate(data.get("messages"))
    web = any(m.get("role") == "tool" and "untrusted_web_content" in (m.get("content") or "") for m in messages)
    summary = next((message_text(m)[len(SUMMARY_HEADER):] for m in messages if is_summary(m)), "")
    web = web or bool(summary)  # a summary may carry text that came from web pages
    head = [f"Session {name}, saved {_when(data.get('saved_at'))}"
            + (f" (model {data['model']})" if data.get("model") else "") + "."]
    files = files_of(messages)
    if files:
        head.append(f"Files written or edited ({len(files)}): " + ", ".join(files[-25:]))
    plan = _last_plan(messages)
    if plan:
        head.append("Last plan:\n" + plan[:1500])
    if summary:
        head.append("Summary of the start of that session (written by the model then):\n" + summary.strip()[:2500])
    starts = [i for i, m in enumerate(messages) if is_exchange_start(m) and not is_summary(m)]
    exchanges = []
    for k, i in enumerate(starts):
        segment = messages[i + 1:starts[k + 1] if k + 1 < len(starts) else len(messages)]
        calls = sum(len(m.get("tool_calls") or []) for m in segment if m.get("role") == "assistant")
        exchanges.append(f"USER: {_request_text(messages[i])[:700]}\nULTRON ({calls} tool calls): "
                         f"{_final_reply(segment)[:1000]}")
    text = "\n\n".join(head)
    shown: list[str] = []
    for block in reversed(exchanges):                 # the newest requests matter most; older ones go first
        if len(text) + sum(len(b) + 2 for b in shown) + len(block) > max_chars and shown:
            break
        shown.insert(0, block)
    hidden = len(exchanges) - len(shown)
    body = ([f"({hidden} earlier request(s) not shown)"] if hidden else []) + shown
    return text + "\n\nConversation (" + str(len(exchanges)) + " request(s)):\n\n" + "\n\n".join(body), web


def list_sessions(directory: Path) -> list[tuple[str, str, int]]:
    out = []
    if not directory.is_dir():
        return out
    for p in sorted(directory.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            out.append((p.stem, str(data.get("saved_at", "?")), len(data.get("messages") or [])))
        except (OSError, ValueError):
            out.append((p.stem, "unreadable", 0))
    return out
