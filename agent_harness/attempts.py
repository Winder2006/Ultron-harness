"""Best-of-N attempts (test-time compute for coding): run one task N times independently, then keep the attempt the
tests like best.

Each attempt works in its own copy of the workspace with a fresh conversation (same model, tools and settings), so
attempts can't see or disturb each other. Selection follows the test-based voting of CodeMonkeys-style systems: every
attempt's code is run against every test suite in play, which is the tests already in the workspace (in their
ORIGINAL form, so an attempt that weakened a test gains nothing) plus the test files each attempt wrote. The winner
has the most passing minus failing tests; ties go to fewer failures, then to an attempt that finished normally and
changed something, then to the smallest change. Tests run only in the no-network sandbox. The winner's changes are
applied to the real workspace after a snapshot, so /undo reverts them.

Not carried over from an attempt: files under node_modules, virtualenvs, .git and caches (see SKIP), and anything
larger than MAX_FILE_BYTES.
"""
from __future__ import annotations

import copy
import difflib
import os
import shutil
import stat
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import coding

SKIP = coding._SKIP_DIRS | {".git", ".hg", ".svn"}
MAX_FILE_BYTES = 5_000_000
MAX_TREE_BYTES = 300_000_000
SUITE_TIMEOUT = 300
MAX_ATTEMPTS = 8


@dataclass
class Attempt:
    index: int
    dir: Path
    final_text: str = ""
    stop: str = ""
    seconds: float = 0.0
    tool_calls: int = 0
    usage: dict = field(default_factory=dict)
    changed: dict = field(default_factory=dict)      # rel -> new bytes, or None if deleted
    tests: dict = field(default_factory=dict)        # test files it added or changed: rel -> bytes
    passed: int = 0
    failed: int = 0
    diff_lines: int = 0

    @property
    def net(self) -> int:
        return self.passed - self.failed

    @property
    def finished(self) -> bool:
        return self.stop == "final"


def tree(root: Path) -> dict[str, bytes]:
    """Regular files under root (workspace-relative, '/' separators), skipping SKIP folders and symlinks."""
    out: dict[str, bytes] = {}
    total = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in SKIP]
        for name in filenames:
            path = os.path.join(dirpath, name)
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_FILE_BYTES:
                continue
            total += st.st_size
            if total > MAX_TREE_BYTES:
                raise ValueError(f"the workspace has more than {MAX_TREE_BYTES // 1_000_000} MB of files; best-of-N "
                                 "attempts need a smaller project folder")
            with open(path, "rb") as f:
                out[os.path.relpath(path, root).replace(os.sep, "/")] = f.read()
    return out


def changes_between(base: dict[str, bytes], now: dict[str, bytes]) -> dict[str, bytes | None]:
    out: dict[str, bytes | None] = {rel: data for rel, data in now.items() if base.get(rel) != data}
    out.update({rel: None for rel in base if rel not in now})
    return out


RUNNABLE = (".py", ".js", ".cjs", ".mjs")


def is_test_support(rel: str) -> bool:
    """A test file, or something tests need next to them: conftest.py, helpers and fixtures in a test folder."""
    name = rel.rsplit("/", 1)[-1]
    parts = rel.split("/")[:-1]
    return bool(coding._TEST_FILE.match(name)) or name == "conftest.py" or \
        any(p in ("tests", "test", "__tests__") for p in parts)


def is_runnable_test(rel: str) -> bool:
    return rel.endswith(RUNNABLE) and bool(coding._TEST_FILE.match(rel.rsplit("/", 1)[-1]))


def _diff_lines(base: dict[str, bytes], changed: dict[str, bytes | None]) -> int:
    n = 0
    for rel, data in changed.items():
        old = base.get(rel, b"").decode("utf-8", "replace").splitlines()
        new = (data or b"").decode("utf-8", "replace").splitlines()
        if len(old) + len(new) > 20_000:
            n += abs(len(old) - len(new)) + 100
            continue
        n += sum(1 for line in difflib.unified_diff(old, new, lineterm="", n=0)
                 if line[:1] in "+-" and not line.startswith(("+++", "---")))
    return n


def suite_commands(files: list[str]) -> list[str]:
    """Commands that run exactly these test files in the sandbox (pytest for Python, node --test for JavaScript)."""
    files = [f for f in files if is_runnable_test(f)]
    py = [f for f in files if f.endswith(".py")]
    js = [f for f in files if f.endswith((".js", ".cjs", ".mjs"))]
    quote = lambda fs: " ".join("'" + f.replace("'", "'\\''") + "'" for f in fs)
    cmds = []
    if py:
        cmds.append(f"python3 -m pytest -q -p no:cacheprovider {quote(py)}")
    if js:
        cmds.append(f"node --test --test-reporter=tap {quote(js)}")
    return cmds


def run_suite(code_dir: Path, suite: dict[str, bytes], scratch: Path) -> tuple[int, int]:
    """(passed, failed) for the test files in `suite`, written over a copy of code_dir."""
    from .tools.shell import _run, bwrap_argv, toolchain_args
    if scratch.exists():
        shutil.rmtree(scratch)
    shutil.copytree(code_dir, scratch, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    for rel, data in suite.items():
        target = scratch / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            target.unlink()
        target.write_bytes(data)
    passed = failed = 0
    for cmd in suite_commands(sorted(suite)):
        text, code, timed_out, _ = _run(bwrap_argv(str(scratch), cmd, toolchain_args()), str(scratch),
                                        {"PATH": "/usr/bin:/bin"}, SUITE_TIMEOUT, 200_000)
        p, f = coding.test_counts(text)
        if timed_out or (code != 0 and f == 0):
            f = max(f, 1)  # it broke without saying which tests failed (crash, collection error, timeout)
        passed, failed = passed + p, failed + f
    shutil.rmtree(scratch, ignore_errors=True)
    return passed, failed


def select(attempts: list[Attempt], base: dict[str, bytes], work: Path, notice=lambda s: None) -> Attempt | None:
    """Score every usable attempt against every suite and return the winner (None if no attempt finished at all)."""
    usable = [a for a in attempts if a.stop in ("final", "max_iterations")]
    if not usable:
        return None
    suites: list[tuple[str, dict[str, bytes]]] = []
    existing = {rel: data for rel, data in base.items() if is_test_support(rel)}
    if any(is_runnable_test(rel) for rel in existing):
        suites.append(("the workspace's own tests", existing))
    for a in usable:
        if any(is_runnable_test(rel) for rel in a.tests):
            suites.append((f"attempt {a.index}'s tests", a.tests))
    for a in usable:
        a.passed = a.failed = 0
        for _, suite in suites:
            p, f = run_suite(a.dir, suite, work / f"score-{a.index}")
            a.passed, a.failed = a.passed + p, a.failed + f
        notice(f"  attempt {a.index}: {a.passed} passed, {a.failed} failed across {len(suites)} test suite(s)")
    return max(usable, key=lambda a: (a.net, -a.failed, a.finished, bool(a.changed), -a.diff_lines, -a.index))


def apply(winner: Attempt, ctx) -> list[str]:
    """Write the winner's changes into the real workspace (confined like the file tools). Returns the paths."""
    from .tools.files import _write_bytes, open_dir_chain, split_relative
    done = []
    for rel, data in sorted(winner.changed.items()):
        parts = split_relative(rel)
        if data is None:
            try:
                dfd = open_dir_chain(ctx.cfg.workspace, parts[:-1], create=False)
            except Exception:
                continue
            try:
                st = os.stat(parts[-1], dir_fd=dfd, follow_symlinks=False)
                if stat.S_ISREG(st.st_mode):
                    os.unlink(parts[-1], dir_fd=dfd)
                    done.append(rel)
            except FileNotFoundError:
                pass
            finally:
                os.close(dfd)
        else:
            _write_bytes(ctx, parts, data)
            done.append(rel)
    return done


def best_of_n(task: str, cfg, client, n: int, approver=None, display=None, ui=None, log=None, snapshots=None) -> dict:
    """Run `task` n times, pick the best attempt by tests, apply it to cfg.workspace. Returns a summary dict."""
    from .loop import Agent
    from .snapshots import Snapshots
    from .tools import build_tools
    from .tools.base import ToolContext
    n = max(1, min(int(n), MAX_ATTEMPTS))
    notice = (lambda s: ui.notice(s)) if ui is not None else (lambda s: None)
    workspace = Path(cfg.workspace)
    base = tree(workspace)
    work = Path(tempfile.mkdtemp(prefix="ultron-attempts-"))
    attempts: list[Attempt] = []
    started = time.monotonic()
    try:
        for i in range(1, n + 1):
            d = work / f"attempt-{i}"
            shutil.copytree(workspace, d, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
            acfg = copy.copy(cfg)
            acfg.workspace = d
            tools = build_tools(acfg)[0]
            tools.pop("notes", None)
            snaps = None
            try:
                snaps = Snapshots(d, work / f"snapshots-{i}")
                snaps.init()
            except Exception:
                snaps = None
            ctx = ToolContext(cfg=acfg, approver=approver or (lambda *a: False), log=log, snapshots=snaps,
                              display=display, ask_user=None)
            agent = Agent(acfg, client, tools, ctx, ui=ui, log=log)
            notice(f"↻ attempt {i}/{n}")
            if log is not None:
                log.event("attempt_start", n=i, of=n)
            a = Attempt(i, d)
            t0 = time.monotonic()
            try:
                result = agent.run_task(task)
                a.stop, a.final_text = result.stop_reason, result.final_text
            except KeyboardInterrupt:
                raise
            except Exception as e:
                a.stop = f"crashed: {type(e).__name__}: {e}"
            finally:
                agent.close_browser()
            a.seconds = round(time.monotonic() - t0, 1)
            a.tool_calls = sum(len(t.get("tools", [])) for t in agent.turn_history)
            a.usage = dict(agent.session_usage)
            now = tree(d)
            a.changed = changes_between(base, now)
            a.tests = {rel: data for rel, data in a.changed.items() if data is not None and is_test_support(rel)}
            a.diff_lines = _diff_lines(base, a.changed)
            attempts.append(a)
            if log is not None:
                log.event("attempt_end", n=i, stop=a.stop, tool_calls=a.tool_calls, changed=sorted(a.changed))
        notice("↻ choosing the best attempt by running every attempt against every test suite")
        winner = select(attempts, base, work, notice)
        applied: list[str] = []
        if winner is not None:
            if snapshots is not None:
                try:
                    snapshots.snapshot(f"best-of-{n}: attempt {winner.index}")
                except Exception as e:
                    raise RuntimeError(f"workspace snapshot failed, so no attempt was applied: {e}")
            apply_ctx = ToolContext(cfg=cfg, approver=lambda *a: False)
            applied = apply(winner, apply_ctx)
        rows = [{"attempt": a.index, "stop": a.stop, "passed": a.passed, "failed": a.failed,
                 "changed_files": len(a.changed), "diff_lines": a.diff_lines, "tool_calls": a.tool_calls,
                 "seconds": a.seconds, "prompt_tokens": a.usage.get("prompt", 0),
                 "completion_tokens": a.usage.get("completion", 0), "cost": a.usage.get("cost", 0)}
                for a in attempts]
        summary = (f"Best of {n}: " + (f"attempt {winner.index} chosen ({winner.passed} passed, {winner.failed} "
                                       f"failed); applied {len(applied)} changed file(s)" if winner else
                                       "no attempt finished, so nothing was applied"))
        if log is not None:
            log.event("attempts_selected", winner=winner.index if winner else None, attempts=rows)
        return {"winner": winner.index if winner else None, "final_text": winner.final_text if winner else "",
                "applied": applied, "attempts": rows, "summary": summary,
                "seconds": round(time.monotonic() - started, 1),
                "usage": {k: sum(r[k] or 0 for r in rows) for k in ("prompt_tokens", "completion_tokens", "cost")},
                "dirs": {a.index: str(a.dir) for a in attempts}, "work": str(work)}
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise


def cleanup(outcome: dict) -> None:
    shutil.rmtree(outcome.get("work") or "", ignore_errors=True)
