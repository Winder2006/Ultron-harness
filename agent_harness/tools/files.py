"""read_file / write_file / edit_file / list_files, confined to the workspace.

Paths are walked one component at a time with O_NOFOLLOW relative to an open directory fd, so a symlink
anywhere in the path (or swapped in during the call) is refused rather than followed. Hard-linked files are
refused too, since a hard link inside the workspace can point at a file outside it.

Every change (write_file, edit_file) is shown to the user as a unified diff and needs approval (unless
APPROVE_FILE_WRITES=false), and a workspace snapshot is taken first so /undo can reverse it.

Coding safeguards (CHECK_SYNTAX, the staleness check):
- A change that would leave a .py/.json/.toml/.js file unparseable is refused with the error and the lines around
  it (check_syntax=false skips this for a file that is meant to be incomplete). A file that was already broken
  gets a warning instead.
- Each agent remembers the content it last read or wrote (ctx.file_seen). A change to a file that has changed
  since (a command, a sub-agent or the user changed it) is refused until it is read again, and write_file won't
  replace an existing file the agent hasn't read, so nothing is overwritten unseen.
- Successful edits return the edited region with line numbers, so the model can check indentation and context.
"""
from __future__ import annotations

import difflib
import errno
import hashlib
import os
import stat

from .base import Tool, ToolContext, ToolError

MAX_WRITE_BYTES = 2_000_000
MAX_READ_BYTES = 2_000_000


def split_relative(path) -> list[str]:
    if not isinstance(path, str) or not path.strip():
        raise ToolError("path is empty")
    if "\x00" in path:
        raise ToolError("path contains a NUL byte")
    p = path.strip().replace("\\", "/")
    if p.startswith("/") or p.startswith("~"):
        raise ToolError(f"absolute paths are not allowed ({path!r}); use a path relative to the workspace")
    parts = [part for part in p.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ToolError(f"'..' is not allowed in paths ({path!r})")
    return parts


def open_dir_chain(workspace, parts: list[str], create: bool) -> int:
    """Return an fd for workspace/parts..., refusing symlinks and non-directories at every step."""
    fd = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts:
            try:
                nfd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise ToolError(f"directory {part!r} does not exist")
                os.mkdir(part, 0o755, dir_fd=fd)
                nfd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except OSError as e:
                if e.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise ToolError(f"{part!r} is a symlink or not a directory; refusing to follow it")
                raise
            os.close(fd)
            fd = nfd
        return fd
    except BaseException:
        os.close(fd)
        raise


def _open_leaf(dfd: int, name: str, flags: int, mode: int = 0o644) -> int:
    try:
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, mode, dir_fd=dfd)
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise ToolError(f"{name!r} is a symlink; refusing to follow it")
        if e.errno == errno.ENOENT:
            raise ToolError(f"file {name!r} does not exist")
        if e.errno == errno.EISDIR:
            raise ToolError(f"{name!r} is a directory")
        raise ToolError(f"cannot open {name!r}: {e.strerror}")


def _check_regular_single_link(fd: int, name: str) -> os.stat_result:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise ToolError(f"{name!r} is not a regular file")
    if st.st_nlink != 1:
        raise ToolError(f"{name!r} has {st.st_nlink} hard links; refusing (it may point outside the workspace)")
    return st


def _file_parts(path) -> list[str]:
    parts = split_relative(path)
    if not parts:
        raise ToolError("path refers to the workspace itself; give a file path")
    return parts


def _read_bytes(ctx: ToolContext, parts: list[str], missing_ok: bool = False) -> tuple[bytes, os.stat_result] | None:
    try:
        dfd = open_dir_chain(ctx.cfg.workspace, parts[:-1], create=False)
    except ToolError:
        if missing_ok:
            return None
        raise
    try:
        try:
            fd = _open_leaf(dfd, parts[-1], os.O_RDONLY)
        except ToolError as e:
            if missing_ok and "does not exist" in str(e):
                return None
            raise
    finally:
        os.close(dfd)
    try:
        st = _check_regular_single_link(fd, parts[-1])
        return os.read(fd, MAX_READ_BYTES), st
    finally:
        os.close(fd)


def _write_bytes(ctx: ToolContext, parts: list[str], data: bytes) -> None:
    dfd = open_dir_chain(ctx.cfg.workspace, parts[:-1], create=True)
    try:
        # No O_TRUNC here: check the target first, so a hard link to an outside file is never truncated.
        fd = _open_leaf(dfd, parts[-1], os.O_WRONLY | os.O_CREAT)
    finally:
        os.close(dfd)
    try:
        _check_regular_single_link(fd, parts[-1])
        os.ftruncate(fd, 0)
        view = memoryview(data)
        while view:
            n = os.write(fd, view)
            view = view[n:]
    finally:
        os.close(fd)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _seen(ctx: ToolContext) -> dict:
    seen = getattr(ctx, "file_seen", None)
    if seen is None:
        seen = ctx.file_seen = {}
    return seen


def _check_fresh(ctx: ToolContext, tool: str, rel: str, old: str | None) -> None:
    """Refuse to change a file the agent's view of which is out of date (or, for write_file, that it never saw)."""
    if old is None:
        return
    known = _seen(ctx).get(rel)
    if known is None:
        if tool == "write_file":
            raise ToolError(f"{rel} already exists and you haven't read it in this session, so write_file would "
                            "replace content you haven't seen. read_file it first (or use edit_file to change part "
                            "of it). Nothing was changed.")
        return
    if known != _sha(old.encode("utf-8")):
        raise ToolError(f"{rel} has changed since you last read or wrote it (a command, a sub-agent or the user "
                        "changed it). read_file it again and base the change on its current content. Nothing was "
                        "changed.")


def _syntax_gate(rel: str, old: str | None, new: str, check: bool) -> str:
    """Raise if `new` breaks a file that parsed before (or a new file); return a warning if it was already broken."""
    from .. import coding
    if not check or not coding.checkable(rel):
        return ""
    err = coding.syntax_error(rel, new)
    if not err:
        return ""
    if old is not None and coding.syntax_error(rel, old):
        return f"\nWarning: {rel} still doesn't parse (it didn't before this change either):\n{err}"
    raise ToolError(f"the change was NOT applied: it would leave {rel} with a syntax error:\n{err}\nFix the "
                    "change and try again. (check_syntax=false skips this check, only for a file that is meant to "
                    "be incomplete for now.)")


SNIPPET_CONTEXT = 3
SNIPPET_MAX_LINES = 40


def changed_snippet(old: str, new: str) -> str:
    """The changed region(s) of `new` with line numbers and a few lines of context, like `cat -n` of the edit."""
    a, b = old.splitlines(), new.splitlines()
    if len(a) + len(b) > 40_000:
        return ""
    ops = [op for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"]
    out: list[str] = []
    last = -1
    for _, _, _, j1, j2 in ops:
        lo, hi = max(0, j1 - SNIPPET_CONTEXT, last + 1), min(len(b), max(j2, j1) + SNIPPET_CONTEXT)
        if out and lo > last + 1:
            out.append("   ...")
        for n in range(lo, hi):
            if len(out) >= SNIPPET_MAX_LINES:
                out.append("   ... [more changes; read_file to see them]")
                return "\n".join(out)
            line = b[n] if len(b[n]) <= 300 else b[n][:300] + " ..."
            out.append(f"{n + 1:>6}\t{line}")
        last = max(last, hi - 1)
    return "\n".join(out)


def _approve_and_apply(ctx: ToolContext, tool: str, parts: list[str], old: str | None, new: str,
                       check_syntax: bool = True, prechecked: str | None = None) -> str:
    """prechecked: edit_files already ran the freshness and syntax checks for all its files (the warning, or '')."""
    rel = "/".join(parts)
    data = new.encode("utf-8")
    if len(data) > MAX_WRITE_BYTES:
        raise ToolError(f"content is {len(data)} bytes; the limit is {MAX_WRITE_BYTES}")
    if old == new:
        return f"No change: {rel} already has exactly this content."
    if prechecked is None:
        _check_fresh(ctx, tool, rel, old)
        syntax_note = _syntax_gate(rel, old, new, check_syntax and getattr(ctx.cfg, "check_syntax", True))
    else:
        syntax_note = prechecked
    diff = "".join(difflib.unified_diff(
        (old or "").splitlines(keepends=True), new.splitlines(keepends=True),
        fromfile=f"a/{rel}" if old is not None else "/dev/null", tofile=f"b/{rel}"))
    warnings = []
    if ctx.web_content_this_turn:
        warnings.append("Proposed after reading web content. A web page may have suggested this change.")
    elif ctx.web_content_in_session:
        warnings.append("Web content was read earlier in this session.")
    from .base import auto_mode
    if ctx.cfg.approve_file_writes and not auto_mode(ctx):
        try:
            approved = ctx.approver(diff, rel, warnings, "file_write") is True  # strictly True, not merely truthy
        except Exception:
            approved = False
    else:
        approved = True
        if ctx.display:
            try:
                ctx.display("file_write", rel, diff, warnings)
            except Exception:
                pass
    if ctx.log:
        ctx.log.event("approval", tool=tool, path=rel, diff=diff,
                      decision=("approved" if approved else "denied") if ctx.cfg.approve_file_writes else "auto")
    if not approved:
        return (f"The user REJECTED this change to {rel}; the file was NOT modified. "
                "Ask the user what they want changed.")
    if ctx.snapshots is not None:
        try:
            ctx.snapshots.snapshot(f"{tool} {rel}")
        except Exception as e:
            raise ToolError(f"workspace snapshot failed, so the change was NOT applied: {e}")
    _write_bytes(ctx, parts, data)
    _seen(ctx)[rel] = _sha(data)
    added = sum(1 for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff.splitlines() if l.startswith("-") and not l.startswith("---"))
    verb = "Created" if old is None else "Updated"
    result = f"{verb} {rel} ({len(data)} bytes, +{added} -{removed} lines)"
    if old is not None and tool != "write_file":
        snippet = changed_snippet(old, new)
        if snippet:
            result += f"\nEdited region now (line numbers in the new file):\n{snippet}"
    return result + syntax_note


def read_file(args: dict, ctx: ToolContext) -> str:
    parts = _file_parts(args["path"])
    found = _read_bytes(ctx, parts)
    assert found is not None  # missing_ok=False raises instead of returning None
    data, st = found
    if b"\x00" in data[:8192]:
        return f"{args['path']}: binary file ({st.st_size} bytes); not shown"
    if st.st_size <= MAX_READ_BYTES:
        _seen(ctx)["/".join(parts)] = _sha(data)
    text = data.decode("utf-8", errors="replace")
    limit = ctx.cfg.file_read_chars
    offset, count = args.get("offset"), args.get("limit")
    if offset is not None or count is not None:
        lines = text.splitlines(keepends=True)
        start = max(1, int(offset or 1))
        end = min(len(lines), start - 1 + max(1, int(count or 2000)))
        if start > len(lines):
            return f"[file has {len(lines)} lines; offset {start} is past the end]"
        chunk = "".join(lines[start - 1:end])
        if len(chunk) > limit:
            chunk = chunk[:limit] + f"\n... [cut at {limit} characters; use a smaller limit]"
        return f"[lines {start}-{end} of {len(lines)}]\n{chunk}"
    note = ""
    if len(text) > limit or st.st_size > MAX_READ_BYTES:
        shown = text[:limit]
        note = (f"\n... [truncated: showing the first {limit} characters (about {shown.count(chr(10)) + 1} lines) of a "
                f"{st.st_size}-byte file. Use offset and limit to read other lines.]")
        text = shown
    return text + note


def _existing_text(ctx: ToolContext, parts: list[str], required: bool) -> str | None:
    found = _read_bytes(ctx, parts, missing_ok=not required)
    if found is None:
        return None
    data, st = found
    if st.st_size > MAX_READ_BYTES:
        raise ToolError(f"{'/'.join(parts)} is larger than {MAX_READ_BYTES} bytes; refusing to modify it")
    if b"\x00" in data[:8192]:
        raise ToolError(f"{'/'.join(parts)} is a binary file; refusing to modify it")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise ToolError(f"{'/'.join(parts)} is not valid UTF-8 text; refusing to modify it")


def write_file(args: dict, ctx: ToolContext) -> str:
    parts = _file_parts(args["path"])
    old = _existing_text(ctx, parts, required=False)
    return _approve_and_apply(ctx, "write_file", parts, old, args["content"], args.get("check_syntax") is not False)


def edit_file(args: dict, ctx: ToolContext) -> str:
    parts = _file_parts(args["path"])
    old_text, new_text = args["old_text"], args["new_text"]
    if not old_text:
        raise ToolError("old_text is empty; give the exact text to replace (use write_file to create files)")
    old = _existing_text(ctx, parts, required=True)
    assert old is not None  # required=True raises if the file is missing
    count = old.count(old_text)
    if count == 0:
        raise ToolError(f"old_text was not found in {'/'.join(parts)}. It must match exactly, including "
                        "whitespace and indentation. read_file the file and copy the text precisely.")
    replace_all = bool(args.get("replace_all", False))
    if count > 1 and not replace_all:
        raise ToolError(f"old_text appears {count} times in {'/'.join(parts)}. Include more surrounding text so "
                        "it matches exactly once, or set replace_all to true.")
    new = old.replace(old_text, new_text) if replace_all else old.replace(old_text, new_text, 1)
    return _approve_and_apply(ctx, "edit_file", parts, old, new, args.get("check_syntax") is not False)


MAX_MULTI_EDITS = 50


def edit_files(args: dict, ctx: ToolContext) -> str:
    """Several exact-snippet edits, possibly across files, checked together first: if any edit doesn't match, nothing
    is written. Then each changed file goes through the usual diff/approval/snapshot path."""
    edits = args.get("edits")
    if not isinstance(edits, list) or not edits:
        raise ToolError("edits must be a non-empty list of {path, old_text, new_text} objects")
    if len(edits) > MAX_MULTI_EDITS:
        raise ToolError(f"at most {MAX_MULTI_EDITS} edits per call")
    order: list[str] = []
    files: dict[str, dict] = {}
    for i, e in enumerate(edits, 1):
        if not isinstance(e, dict) or not all(isinstance(e.get(k), str) for k in ("path", "old_text", "new_text")):
            raise ToolError(f"edit {i}: needs string path, old_text and new_text")
        if not e["old_text"]:
            raise ToolError(f"edit {i}: old_text is empty")
        parts = _file_parts(e["path"])
        rel = "/".join(parts)
        if rel not in files:
            old = _existing_text(ctx, parts, required=True)
            files[rel] = {"parts": parts, "old": old, "new": old}
            order.append(rel)
        f = files[rel]
        count = f["new"].count(e["old_text"])
        if count != 1 and not (count > 1 and e.get("replace_all")):
            raise ToolError(f"edit {i} ({rel}): old_text matches {count} times (after the earlier edits to this file); "
                            "it must match exactly once (or set replace_all). Nothing was changed.")
        f["new"] = f["new"].replace(e["old_text"], e["new_text"]) if e.get("replace_all") \
            else f["new"].replace(e["old_text"], e["new_text"], 1)
    check = args.get("check_syntax") is not False and getattr(ctx.cfg, "check_syntax", True)
    for rel in order:  # every file passes the freshness and syntax checks before any is written
        f = files[rel]
        _check_fresh(ctx, "edit_files", rel, f["old"])
        f["note"] = _syntax_gate(rel, f["old"], f["new"], check) if f["new"] != f["old"] else ""
    results = []
    for rel in order:
        f = files[rel]
        out = _approve_and_apply(ctx, "edit_files", f["parts"], f["old"], f["new"], prechecked=f["note"])
        results.append(out)
        if "REJECTED" in out:
            skipped = order[order.index(rel) + 1:]
            if skipped:
                results.append("Stopped: not applied to " + ", ".join(skipped) + " because the user rejected a change.")
            break
    return "\n".join(results)


def list_files(args: dict, ctx: ToolContext) -> str:
    raw = args.get("path") or "."
    parts = split_relative(raw) if raw.strip() not in (".", "./") else []
    dfd = open_dir_chain(ctx.cfg.workspace, parts, create=False)
    try:
        entries = sorted(os.listdir(dfd))
        lines = []
        for name in entries[:500]:
            st = os.stat(name, dir_fd=dfd, follow_symlinks=False)
            kind = "dir " if stat.S_ISDIR(st.st_mode) else "link" if stat.S_ISLNK(st.st_mode) else "file"
            lines.append(f"{kind} {st.st_size:>10}  {name}")
    finally:
        os.close(dfd)
    more = f"\n... and {len(entries) - 500} more" if len(entries) > 500 else ""
    return ("\n".join(lines) or "(empty directory)") + more


_CHECK_SYNTAX = {"type": "boolean", "description": "Default true: refuse a change that leaves a .py/.json/.toml/.js "
                 "file unparseable. false only for a file that is meant to be incomplete for now"}

TOOLS = [
    Tool("read_file", "Read a UTF-8 text file from the workspace. Path must be relative to the workspace. For large "
         "files, read a range of lines with offset (1-based first line) and limit (number of lines).",
         {"type": "object", "properties": {
             "path": {"type": "string", "description": "Relative path, e.g. notes/todo.md"},
             "offset": {"type": "integer", "description": "First line to read (1-based); optional"},
             "limit": {"type": "integer", "description": "Number of lines to read; optional"}},
          "required": ["path"]}, read_file),
    Tool("write_file", "Create a file, or replace a whole file, in the workspace. Parent folders are created. "
         "Replacing an existing file needs a read_file of it first in this session. The user sees a diff (and may "
         "be asked to approve it). To change part of an existing file use edit_file instead. Python, JSON, TOML "
         "and JavaScript files must parse, or the write is refused with the error.",
         {"type": "object", "properties": {"path": {"type": "string", "description": "Relative path"},
                                           "content": {"type": "string", "description": "Full file content"},
                                           "check_syntax": _CHECK_SYNTAX},
          "required": ["path", "content"]}, write_file),
    Tool("edit_file", "Change part of an existing workspace file by replacing an exact snippet. old_text must match "
         "exactly once (including whitespace) unless replace_all is true. Refused if the file changed since you "
         "last read it, or if the edit would leave a Python/JSON/TOML/JavaScript file unparseable. Returns the "
         "edited region with line numbers. The user sees a diff (and may be asked to approve it).",
         {"type": "object", "properties": {
             "path": {"type": "string", "description": "Relative path"},
             "old_text": {"type": "string", "description": "Exact existing text to replace"},
             "new_text": {"type": "string", "description": "Replacement text"},
             "replace_all": {"type": "boolean", "description": "Replace every occurrence (default false)"},
             "check_syntax": _CHECK_SYNTAX},
          "required": ["path", "old_text", "new_text"]}, edit_file),
    Tool("edit_files", "Make several exact-snippet edits in one call, in one or more files (applied in order; later "
         "edits to the same file see the earlier ones). All edits are checked first: if any old_text doesn't match "
         "exactly once, or a file would no longer parse, nothing is changed. Use it for coordinated changes (rename "
         "across files, a function and its callers).",
         {"type": "object", "properties": {"edits": {"type": "array", "description": "List of edits", "items": {
             "type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"},
                                              "new_text": {"type": "string"}, "replace_all": {"type": "boolean"}},
             "required": ["path", "old_text", "new_text"]}}, "check_syntax": _CHECK_SYNTAX},
          "required": ["edits"]}, edit_files),
    Tool("list_files", "List files in a workspace folder (default: the workspace root).",
         {"type": "object", "properties": {"path": {"type": "string", "description": "Relative folder path; omit for root"}},
          "required": []}, list_files),
]
