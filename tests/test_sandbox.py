"""The shell sandbox: auto-runs, but with no network, no view outside the workspace, and no inherited secrets."""
import pytest

from agent_harness.tools import shell

pytestmark = pytest.mark.skipif(not shell.shutil.which("bwrap"), reason="bubblewrap not installed")


def test_sandbox_self_test_passes_on_this_machine(workspace):
    """bubblewrap is installed here, so the self-test must pass. If the sandbox setup regresses (e.g. the network
    namespace is lost), this fails loudly instead of the other sandbox tests being skipped."""
    ok, why = shell.sandbox_works(str(workspace) + "/")  # distinct key, bypasses the lru_cache
    assert ok, why


@pytest.fixture
def sandboxed(cfg, workspace):
    cfg.shell_sandbox = True
    ok, why = shell.sandbox_works(str(workspace))
    if not ok:
        pytest.skip(f"sandbox unavailable here: {why}")
    return cfg


def test_runs_without_approval_and_is_shown(sandboxed, call, approver, shown, workspace):
    out, ok = call("run_shell", command="echo hi > made.txt && cat made.txt")
    assert ok and "exit code 0" in out and "hi" in out and "[sandboxed" in out
    assert approver.calls == []
    assert shown and shown[-1][0] == "shell_sandboxed"
    assert (workspace / "made.txt").read_text() == "hi\n"  # workspace writes reach the real workspace


def test_no_network(sandboxed, call):
    out, _ = call("run_shell", command="python3 -c \"import socket; s=socket.socket(); s.settimeout(3); "
                                       "s.connect(('1.1.1.1', 443)); print('CONNECTED')\"")
    assert "CONNECTED" not in out and "exit code 1" in out
    out, _ = call("run_shell", command="getent hosts example.com || echo NO_DNS")
    assert "NO_DNS" in out


def test_outside_files_are_invisible(sandboxed, call, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET")
    out, _ = call("run_shell", command=f"cat {secret}; test -e /home/agent/.pi && echo PI_VISIBLE || echo PI_HIDDEN; "
                                       "ls /mnt 2>&1 | head -1")
    assert "TOP SECRET" not in out and "PI_HIDDEN" in out


def test_system_is_read_only(sandboxed, call):
    out, _ = call("run_shell", command="touch /usr/pwned 2>&1; touch /etc/pwned 2>&1")
    assert out.count("Read-only file system") == 2


def test_no_inherited_secrets(sandboxed, call, monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "leakme123")
    monkeypatch.setenv("HARMLESS_VAR", "x")
    out, _ = call("run_shell", command="env")
    assert "leakme123" not in out and "HARMLESS_VAR" not in out  # the sandbox starts with a clean environment


def test_timeout_inside_sandbox(sandboxed, call, cfg):
    cfg.shell_timeout = 1
    out, _ = call("run_shell", command="sleep 30")
    assert "killed after 1s timeout" in out


def test_unsandboxed_requires_approval(sandboxed, call, approver, workspace):
    approver.answers = [False]
    out, _ = call("run_shell", command="touch PWNED", sandbox=False)
    assert "DENIED" in out and not (workspace / "PWNED").exists()
    assert any("WITHOUT the sandbox" in w for w in approver.calls[0].warnings)


def test_unavailable_sandbox_says_so(sandboxed, call, monkeypatch, approver):
    monkeypatch.setattr(shell, "sandbox_works", lambda ws: (False, "test"))
    out, ok = call("run_shell", command="echo hi")
    assert not ok and "sandbox=false" in out and approver.calls == []
