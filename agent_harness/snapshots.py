"""Workspace snapshots in a git repository kept OUTSIDE the workspace, plus /undo.

A snapshot is taken before every file change and every approved shell command. /undo restores the workspace
to the state before the most recent change of this session; the state being replaced is committed first, so
nothing is lost.

Safety: the repository lives in SNAPSHOT_DIR (default ~/agent-sandbox/.snapshots), where read_file/write_file
cannot reach. Git runs with system/global config ignored, hooks disabled and fsmonitor off, so files the model
places in the workspace (e.g. .gitattributes) cannot make the harness execute anything.
Limits: nested git repositories inside the workspace are recorded as a pointer, not their contents.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from .tools.shell import scrubbed_env

GIT_SAFETY = [
    "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", "-c", "gc.auto=0",
    "-c", "commit.gpgSign=false", "-c", "core.autocrlf=false", "-c", "core.excludesFile=/dev/null",
    "-c", "user.name=agent-harness", "-c", "user.email=agent-harness@localhost",
]


class SnapshotError(Exception):
    pass


class Snapshots:
    def __init__(self, workspace: Path, store: Path):
        self.workspace = Path(workspace)
        self.git_dir = Path(store) / "workspace.git"
        self.points: list[tuple[str, str]] = []  # (commit, label) restore points for this session, oldest first
        self.session_base: str | None = None  # the workspace when the session started (init)
        self.task_base: str | None = None     # ... and when the current task started (mark_task); `changes` diffs it

    def _git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        env = scrubbed_env()
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null", GIT_TERMINAL_PROMPT="0",
                   GIT_OPTIONAL_LOCKS="0", LC_ALL="C")
        cmd = ["git", *GIT_SAFETY, f"--git-dir={self.git_dir}", f"--work-tree={self.workspace}", *args]
        try:
            r = subprocess.run(cmd, cwd=self.workspace, env=env, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise SnapshotError(f"git {args[0]} failed: {e}")
        if check and r.returncode != 0:
            raise SnapshotError(f"git {args[0]} failed: {(r.stderr or r.stdout).strip()[:300]}")
        return r

    def _head(self) -> str | None:
        r = self._git("rev-parse", "--verify", "-q", "HEAD", check=False)
        return r.stdout.strip() if r.returncode == 0 else None

    def _commit_all(self, message: str) -> str:
        """Stage everything (ignored files too) and commit if anything changed. Returns HEAD."""
        self._git("add", "-A", "-f", ".")
        head = self._head()
        if head is None or self._git("diff", "--cached", "--quiet", check=False).returncode != 0:
            self._git("commit", "-q", "--no-verify", "-m", message, *([] if head else ["--allow-empty"]))
        return self._head() or ""

    def init(self) -> None:
        if not (self.git_dir / "HEAD").exists():
            self.git_dir.parent.mkdir(parents=True, exist_ok=True)
            self.git_dir.parent.chmod(0o700)
            self._git("init", "-q")
        self.session_base = self._commit_all("session start")

    def mark_task(self) -> str:
        """Record the workspace as it is when a user task starts: what the `changes` tool diffs against."""
        self.task_base = self._commit_all("task start")
        return self.task_base

    def diff(self, base: str, path: str = "", stat_only: bool = False) -> str:
        """The workspace now (every file, staged into the snapshot index) against commit `base`. External diff and
        textconv drivers are off, so workspace .gitattributes can't make git run anything."""
        self._git("add", "-A", "-f", ".")
        args = ["diff", "--cached", "--no-color", "--no-ext-diff", "--no-textconv", "-M"]
        args += ["--stat=200"] if stat_only else []
        return self._git(*args, base, "--", *([path] if path else [])).stdout

    def snapshot(self, label: str) -> str:
        """Record the current state as the restore point for the change that is about to happen."""
        commit = self._commit_all(f"before: {label}")
        self.points.append((commit, label))
        return commit

    def undo(self) -> str:
        if not self.points:
            return "Nothing to undo in this session."
        current = self._commit_all("state before undo")
        current_tree = self._git("rev-parse", f"{current}^{{tree}}").stdout.strip()
        while self.points:
            commit, label = self.points.pop()
            if self._git("rev-parse", f"{commit}^{{tree}}").stdout.strip() != current_tree:
                break
        else:
            return "Nothing to undo: the workspace already matches the state before every change this session."
        self._git("read-tree", "-u", "--reset", commit)
        self._git("commit", "-q", "--no-verify", "--allow-empty", "-m", f"undo: restored state before '{label}'")
        stat = self._git("diff", "--stat", current, "HEAD").stdout.strip()
        return f"Undid: {label}\n{stat or '(no file differences)'}"

    def history(self, n: int = 10) -> str:
        r = self._git("log", f"-{n}", "--format=%h  %cr  %s", check=False)
        return r.stdout.strip() or "(no snapshots yet)"
