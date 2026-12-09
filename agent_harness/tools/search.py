"""grep and find: fast, read-only code search inside the workspace (no approval needed).

grep uses ripgrep when installed (it does not follow symlinks; it respects .gitignore), with a pure-Python
fallback. find walks the tree without following symlinks. Both refuse paths outside the workspace.
"""
from __future__ import annotations

import fnmatch
import os
import re
import shutil
import stat
import subprocess

from .base import Tool, ToolContext, ToolError, truncate_middle
from .files import open_dir_chain, split_relative
from .shell import scrubbed_env

MAX_OUTPUT_CHARS = 12_000
SKIP_DIRS = {".git"}


def _validated(ctx: ToolContext, raw: str | None) -> str:
    """Return a safe workspace-relative path ('.' for the root). Every component is checked for symlinks."""
    raw = (raw or ".").strip()
    if raw in (".", "./", ""):
        return "."
    parts = split_relative(raw)
    dfd = open_dir_chain(ctx.cfg.workspace, parts[:-1], create=False)
    try:
        try:
            st = os.stat(parts[-1], dir_fd=dfd, follow_symlinks=False)
        except FileNotFoundError:
            raise ToolError(f"{raw!r} does not exist")
        if stat.S_ISLNK(st.st_mode):
            raise ToolError(f"{raw!r} is a symlink; refusing to follow it")
    finally:
        os.close(dfd)
    return "/".join(parts)


def _python_grep(ctx: ToolContext, rel: str, pattern: str, ignore_case: bool, glob: str | None, limit: int) -> list[str]:
    try:
        rx = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
    except re.error as e:
        raise ToolError(f"invalid regular expression: {e}")
    root = ctx.cfg.workspace / rel
    files = [root] if root.is_file() else []
    if root.is_dir():
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            files += [os.path.join(dirpath, f) for f in sorted(filenames)]
    out = []
    for path in files:
        if os.path.islink(path) or (glob and not fnmatch.fnmatch(os.path.basename(path), glob)):
            continue
        try:
            with open(path, "rb") as fh:
                data = fh.read(5_000_000)
        except OSError:
            continue
        if b"\x00" in data[:8192]:
            continue
        for n, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            if rx.search(line):
                out.append(f"{os.path.relpath(path, ctx.cfg.workspace)}:{n}:{line[:300]}")
                if len(out) > limit:
                    return out
    return out


def grep(args: dict, ctx: ToolContext) -> str:
    pattern = args["pattern"]
    if not pattern:
        raise ToolError("pattern is empty")
    rel = _validated(ctx, args.get("path"))
    limit = max(1, min(int(args.get("max_results", 100)), 1000))
    ignore_case = bool(args.get("ignore_case", False))
    glob = args.get("glob") or None
    rg = shutil.which("rg")
    if rg:
        argv = [rg, "--no-config", "--line-number", "--no-heading", "--color=never", "--hidden", "-g", "!.git",
                "--max-columns", "300", "--max-columns-preview", "--max-filesize", "5M"]
        if ignore_case:
            argv.append("-i")
        if glob:
            argv += ["-g", glob]
        argv += ["-e", pattern, "--", rel]
        try:
            r = subprocess.run(argv, cwd=ctx.cfg.workspace, env=scrubbed_env(), capture_output=True, text=True,
                               timeout=30, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise ToolError("search took longer than 30s; narrow the path or pattern")
        if r.returncode == 2 and not r.stdout:
            raise ToolError(f"ripgrep error: {r.stderr.strip()[:300]}")
        lines = r.stdout.splitlines()
    else:
        lines = _python_grep(ctx, rel, pattern, ignore_case, glob, limit)
    if not lines:
        return "No matches."
    more = f"\n... more matches not shown (limit {limit}); narrow the search" if len(lines) > limit else ""
    return truncate_middle("\n".join(lines[:limit]), MAX_OUTPUT_CHARS) + more


def find(args: dict, ctx: ToolContext) -> str:
    rel = _validated(ctx, args.get("path"))
    pattern = args.get("pattern") or "*"
    kind = args.get("type", "any")
    if kind not in ("any", "file", "dir"):
        raise ToolError("type must be 'any', 'file' or 'dir'")
    limit = max(1, min(int(args.get("max_results", 200)), 2000))
    root = ctx.cfg.workspace / rel
    if not root.is_dir():
        raise ToolError(f"{rel!r} is not a directory")
    matches: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        entries = ([(d, True) for d in dirnames] if kind != "file" else []) + \
                  ([(f, False) for f in sorted(filenames)] if kind != "dir" else [])
        for name, is_dir in entries:
            path = os.path.relpath(os.path.join(dirpath, name), ctx.cfg.workspace)
            target = path if "/" in pattern else name
            if fnmatch.fnmatch(target, pattern):
                matches.append(path + ("/" if is_dir else ""))
                if len(matches) > limit:
                    break
        if len(matches) > limit:
            break
    if not matches:
        return "No matches."
    more = f"\n... more not shown (limit {limit})" if len(matches) > limit else ""
    return "\n".join(sorted(matches[:limit])) + more


TOOLS = [
    Tool("grep", "Search file contents in the workspace with a regular expression (ripgrep). Returns "
         "path:line:text. Respects .gitignore; skips binary files.",
         {"type": "object", "properties": {
             "pattern": {"type": "string", "description": "Regular expression"},
             "path": {"type": "string", "description": "Relative file or folder to search (default: whole workspace)"},
             "glob": {"type": "string", "description": "Only files matching this glob, e.g. *.py"},
             "ignore_case": {"type": "boolean", "description": "Case-insensitive (default false)"},
             "max_results": {"type": "integer", "description": "Default 100, max 1000"}},
          "required": ["pattern"]}, grep),
    Tool("find", "Find files or folders in the workspace by name pattern (glob, e.g. *.md or src/**/test_*.py).",
         {"type": "object", "properties": {
             "pattern": {"type": "string", "description": "Glob for names (or for paths if it contains /). Default *"},
             "path": {"type": "string", "description": "Relative folder to search (default: workspace root)"},
             "type": {"type": "string", "description": "'file', 'dir' or 'any' (default)"},
             "max_results": {"type": "integer", "description": "Default 200, max 2000"}},
          "required": []}, find),
]
