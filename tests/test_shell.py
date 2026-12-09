"""Requirement 3: run_shell never executes without approval."""
import os
import signal
import subprocess
import threading
import time

import pytest

from agent_harness.tools import shell


@pytest.fixture
def no_spawn(monkeypatch):
    """Make any attempt to start a process fail the test loudly."""
    spawned = []

    def forbidden(*args, **kwargs):
        spawned.append(args)
        raise AssertionError("a process was started without approval")

    monkeypatch.setattr(shell.subprocess, "Popen", forbidden)
    return spawned


def test_denied_command_never_runs(call, approver, workspace, no_spawn):
    approver.answers = [False]
    out, ok = call("run_shell", command=f"touch {workspace}/PWNED")
    assert "DENIED" in out and "NOT run" in out
    assert no_spawn == []
    assert not (workspace / "PWNED").exists()
    assert approver.calls[0].kind == "shell" and approver.calls[0].text == f"touch {workspace}/PWNED"


@pytest.mark.parametrize("answer", [False, None, 0, "", "y", "yes", 1])
def test_only_literal_true_counts_as_approval(call, approver, no_spawn, answer):
    # The terminal approver returns True only for an explicit y; any other value must never run the command.
    approver.answers = [answer]
    out, _ = call("run_shell", command="echo hi")
    assert "DENIED" in out and no_spawn == []


def test_approver_crash_counts_as_denial(call, ctx, no_spawn):
    def broken(*a):
        raise RuntimeError("terminal went away")

    ctx.approver = broken
    out, _ = call("run_shell", command="echo hi")
    assert "DENIED" in out and no_spawn == []


def test_approved_command_runs_in_workspace(call, approver, workspace):
    approver.answers = [True]
    out, ok = call("run_shell", command="pwd && echo hello > made.txt")
    assert ok and "exit code 0" in out and str(workspace) in out
    assert (workspace / "made.txt").read_text() == "hello\n"


def test_secrets_are_not_inherited(call, approver, monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "leakme123")
    monkeypatch.setenv("LLM_API_KEY", "leakme456")
    monkeypatch.setenv("HARMLESS_VAR", "visible")
    approver.answers = [True]
    out, _ = call("run_shell", command="env")
    assert "leakme" not in out and "HARMLESS_VAR=visible" in out


def test_timeout_kills_process_group(call, approver, cfg):
    cfg.shell_timeout = 1
    approver.answers = [True]
    out, _ = call("run_shell", command="sleep 30 & sleep 30")
    assert "killed after 1s timeout" in out


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A killed child of a reaped process can briefly linger as a zombie; treat zombies as dead.
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return False


def _run_bounded(command: str, timeout: int, limit_s: float):
    """Run shell._run in a thread so that a regression (hang) fails the test instead of hanging the suite.
    The command must print the background pid ($!) on its first line; that process is killed afterwards, which
    also unblocks a hung reader."""
    result, pids = {}, []

    def target():
        result["r"] = shell._run(["/bin/bash", "-c", command], "/tmp", {"PATH": "/usr/bin:/bin"}, timeout, 5000)

    t = threading.Thread(target=target, daemon=True)
    start = time.monotonic()
    t.start()
    try:
        t.join(limit_s)
        elapsed = time.monotonic() - start
        hung = t.is_alive()
    finally:
        # find the background pid even if _run never returned: it is a sleep with our marker duration
        out = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", "^sleep 47$"], capture_output=True, text=True)
        pids = [int(p) for p in out.stdout.split()]
        for p in pids:
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass
        t.join(5)
    return result.get("r"), elapsed, hung


def test_detached_background_process_does_not_hang():
    # The reported bug: an approved command left a setsid'd process holding stdout, and the turn hung forever.
    r, elapsed, hung = _run_bounded("setsid sleep 47 & echo started", timeout=30, limit_s=12)
    assert not hung, "run_shell hung on a detached background process"
    text, code, timed_out, held_open = r
    assert "started" in text and code == 0 and not timed_out and held_open
    assert elapsed < 2 * shell.OUTPUT_GRACE + 3  # returns soon after bash exits, not after the 30s timeout


def test_timeout_with_detached_background_process_does_not_hang():
    r, elapsed, hung = _run_bounded("setsid sleep 47 & echo started; sleep 30", timeout=1, limit_s=12)
    assert not hung, "run_shell hung after its timeout"
    text, code, timed_out, held_open = r
    assert "started" in text and timed_out and held_open
    assert elapsed < 1 + shell.OUTPUT_GRACE + 3


def test_plain_background_job_is_killed_when_command_ends():
    # Same process group: killpg still reaches it, so it does not outlive the tool call.
    r, elapsed, hung = _run_bounded("sleep 47 & echo $!; echo done", timeout=30, limit_s=12)
    assert not hung
    text, code, timed_out, held_open = r
    pid = int(text.split()[0])
    assert "done" in text and code == 0 and not timed_out and not held_open
    assert not _alive(pid)
    assert elapsed < 2 * shell.OUTPUT_GRACE + 3


def test_late_output_from_background_job_is_captured():
    out = shell._run(["/bin/bash", "-c", "(sleep 0.5; echo late) & echo early"], "/tmp", {"PATH": "/usr/bin:/bin"},
                     30, 5000)
    assert "early" in out[0] and "late" in out[0] and out[1] == 0 and not out[3]


def test_detached_process_note_reaches_the_model(call, approver, workspace):
    approver.answers = [True]
    try:
        out, ok = call("run_shell", command="setsid sleep 47 & echo started")
    finally:
        subprocess.run(["pkill", "-u", str(os.getuid()), "-f", "^sleep 47$"])
    assert ok and "started" in out and "detached background process" in out


def test_output_is_truncated(call, approver, cfg):
    cfg.shell_output_chars = 500
    approver.answers = [True]
    out, _ = call("run_shell", command="yes x | head -c 100000")
    assert "characters omitted" in out and len(out) < 1000


def test_flag_after_web_content(call, approver, ctx, no_spawn):
    ctx.web_content_this_turn = True
    approver.answers = [False]
    call("run_shell", command="ls")
    assert any("Proposed after reading web content" in w for w in approver.calls[0].warnings)


def test_no_shell_flag_removes_tool(cfg):
    from agent_harness.tools import build_tools

    cfg.enable_shell = False
    tools, notes = build_tools(cfg)
    assert "run_shell" not in tools and any("run_shell disabled" in n for n in notes)
