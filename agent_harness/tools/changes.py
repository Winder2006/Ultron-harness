"""changes: what changed in the workspace during this task (or this session), as a diff.

It diffs against the snapshot taken when the task started (snapshots.py, a git repository outside the workspace), so
it covers every way files changed: file tools, shell commands, background jobs, sub-agents. The critic gets it too,
so the review sees exactly what was done.
"""
from __future__ import annotations

from .base import Tool, ToolContext, ToolError, truncate_middle
from .files import split_relative

DEFAULT_CHARS, MAX_CHARS = 12_000, 40_000


def changes(args: dict, ctx: ToolContext) -> str:
    snaps = ctx.snapshots
    if snaps is None:
        raise ToolError("workspace snapshots are off (SNAPSHOT_DIR / --no-snapshots), so there is no record to diff "
                        "against. If the project is a git repository, run git diff with run_shell instead.")
    since = (args.get("since") or "task").lower()
    if since not in ("task", "session"):
        raise ToolError("since must be task (default) or session")
    base = getattr(snaps, "task_base", None) if since == "task" else None
    base = base or getattr(snaps, "session_base", None)
    if not base:
        raise ToolError("no starting snapshot is recorded yet")
    raw = (args.get("path") or "").strip()
    path = "/".join(split_relative(raw)) if raw and raw not in (".", "./") else ""
    limit = max(1000, min(int(args.get("max_chars") or DEFAULT_CHARS), MAX_CHARS))
    when = "the start of this task" if since == "task" and getattr(snaps, "task_base", None) else "the session start"
    try:
        stat = snaps.diff(base, path, stat_only=True)
        if not stat.strip():
            return f"No changes{' in ' + path if path else ''} since {when}."
        if args.get("stat_only"):
            return f"Changed since {when}:\n{stat}"
        body = snaps.diff(base, path)
    except Exception as e:
        raise ToolError(f"could not compute the diff: {e}")
    return f"Changed since {when}:\n{stat}\n\n{truncate_middle(body, limit)}"


CHANGES_TOOL = Tool(
    "changes", "Show what changed in the workspace since the start of this task (since=session: since the session "
    "started), as a unified diff with a summary: every change, whether made by file tools, shell commands or "
    "sub-agents. Review it before your final report. path= limits it to a file or folder; stat_only=true gives "
    "just the list of changed files.",
    {"type": "object", "properties": {
        "path": {"type": "string", "description": "File or folder to limit the diff to (default: everything)"},
        "since": {"type": "string", "description": "task (default) or session"},
        "stat_only": {"type": "boolean", "description": "Only the changed files and line counts"},
        "max_chars": {"type": "integer", "description": f"Diff size limit (default {DEFAULT_CHARS}, max {MAX_CHARS})"}},
     "required": []}, changes)
