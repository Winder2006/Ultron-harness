"""Best-of-N attempts (phase 3): independent attempts in workspace copies, test-based selection (every attempt
against every suite, the workspace's tests in their original form), and confined application of the winner."""
import json
import os

import pytest

from agent_harness import attempts as A
from agent_harness.snapshots import Snapshots
from agent_harness.tools.files import ToolError
from agent_harness.tools.base import ToolContext
from agent_harness.tools.shell import sandbox_works, toolchain_args
from conftest import FakeClient, response, tool_call

BUGGY = "def add(a, b):\n    return a - b\n"
TEST = "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


@pytest.fixture
def repo(cfg, workspace):
    if not sandbox_works(str(workspace))[0] or not toolchain_args():
        pytest.skip("needs the bubblewrap sandbox and a venv with pytest")
    (workspace / "pyproject.toml").write_text('[tool.pytest.ini_options]\npythonpath = ["."]\n')
    (workspace / "calc.py").write_text(BUGGY)
    (workspace / "tests").mkdir()
    (workspace / "tests" / "test_calc.py").write_text(TEST)
    cfg.approve_file_writes, cfg.loop_guard, cfg.critic, cfg.shell_sandbox = False, False, False, True
    return workspace


def _call(name, args, i):
    return response(tool_calls=[tool_call(name, json.dumps(args), id=f"c{i}")])


def _three_attempts():
    return [
        # 1: a wrong fix
        _call("read_file", {"path": "calc.py"}, 1),
        _call("write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a * b\n"}, 2),
        response(content="attempt one done"),
        # 2: the right fix, plus a new test
        _call("read_file", {"path": "calc.py"}, 3),
        _call("edit_file", {"path": "calc.py", "old_text": "a - b", "new_text": "a + b"}, 4),
        _call("write_file", {"path": "tests/test_more.py",
                             "content": "from calc import add\n\n\ndef test_negative():\n    assert add(-1, 1) == 0\n"}, 5),
        response(content="attempt two done"),
        # 3: leaves the bug and weakens the test to match it
        _call("read_file", {"path": "tests/test_calc.py"}, 6),
        _call("write_file", {"path": "tests/test_calc.py", "content": TEST.replace("== 5", "== -1")}, 7),
        response(content="attempt three done"),
    ]


def test_the_attempt_that_passes_the_most_tests_wins_and_is_applied(cfg, repo, tmp_path):
    snaps = Snapshots(repo, tmp_path / "snap")
    snaps.init()
    outcome = A.best_of_n("fix add", cfg, FakeClient(_three_attempts()), 3, snapshots=snaps)
    try:
        rows = {r["attempt"]: r for r in outcome["attempts"]}
        assert outcome["winner"] == 2 and outcome["final_text"] == "attempt two done"
        assert (rows[1]["passed"], rows[1]["failed"]) == (0, 3)     # fails the original, attempt 2's and 3's tests
        assert (rows[2]["passed"], rows[2]["failed"]) == (2, 1)     # fails only attempt 3's weakened test
        assert (rows[3]["passed"], rows[3]["failed"]) == (1, 2)     # weakening its own test didn't help it
        assert "a + b" in (repo / "calc.py").read_text() and (repo / "tests" / "test_more.py").exists()
        assert (repo / "tests" / "test_calc.py").read_text() == TEST    # the real workspace's test is untouched
        assert sorted(outcome["applied"]) == ["calc.py", "tests/test_more.py"]
        assert snaps.points and "best-of-3: attempt 2" in snaps.points[-1][1]   # /undo can revert it
    finally:
        A.cleanup(outcome)


def test_attempts_are_isolated_from_each_other_and_the_workspace(cfg, repo):
    script = [_call("read_file", {"path": "calc.py"}, 1),
              _call("write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"}, 2),
              _call("write_file", {"path": "note.txt", "content": "from attempt one"}, 3),
              response(content="one"),
              _call("list_files", {}, 4),
              response(content="two")]
    client = FakeClient(script)
    outcome = A.best_of_n("fix add", cfg, client, 2)
    try:
        listing = [m["content"] for m in client.requests[5]["messages"] if m["role"] == "tool"][-1]
        assert "note.txt" not in listing                              # attempt 2 started from the original copy
        assert outcome["winner"] == 1 and (repo / "note.txt").read_text() == "from attempt one"
    finally:
        A.cleanup(outcome)


def test_without_any_tests_a_finished_attempt_that_changed_something_wins(cfg, workspace):
    if not sandbox_works(str(workspace))[0]:
        pytest.skip("bubblewrap sandbox unavailable")
    cfg.approve_file_writes, cfg.loop_guard, cfg.critic = False, False, False
    script = [response(content="nothing to do"),
              _call("write_file", {"path": "hello.txt", "content": "hi"}, 1), response(content="wrote it")]
    outcome = A.best_of_n("write hello.txt", cfg, FakeClient(script), 2)
    try:
        assert outcome["winner"] == 2 and (workspace / "hello.txt").exists()
    finally:
        A.cleanup(outcome)


def test_test_file_detection_and_commands():
    assert A.is_runnable_test("tests/test_x.py") and A.is_runnable_test("test/a.test.js")
    assert A.is_test_support("tests/conftest.py") and A.is_test_support("tests/helpers.py")
    assert not A.is_runnable_test("tests/helpers.py") and not A.is_test_support("src/app.py")
    cmds = A.suite_commands(["tests/test_x.py", "tests/conftest.py", "test/it's.test.js"])
    assert cmds[0] == "python3 -m pytest -q -p no:cacheprovider 'tests/test_x.py'"
    assert cmds[1] == "node --test --test-reporter=tap 'test/it'\\''s.test.js'"


def test_tree_skips_caches_symlinks_and_is_bounded(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("x")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.js").write_text("y")
    os.symlink("/etc/hostname", tmp_path / "link")
    assert set(A.tree(tmp_path)) == {"a.py"}
    assert A.changes_between({"a.py": b"x", "gone": b"1"}, {"a.py": b"z", "new": b"2"}) == {
        "a.py": b"z", "new": b"2", "gone": None}
    monkeypatch.setattr(A, "MAX_TREE_BYTES", 0)
    with pytest.raises(ValueError, match="smaller project"):
        A.tree(tmp_path)


def test_applying_never_writes_through_a_symlink(cfg, workspace, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, workspace / "link")
    winner = A.Attempt(1, tmp_path, changed={"link/evil.txt": b"x"})
    with pytest.raises(ToolError, match="symlink"):
        A.apply(winner, ToolContext(cfg=cfg, approver=lambda *a: False))
    assert not (outside / "evil.txt").exists()
    (workspace / "real.txt").write_text("bye")
    assert A.apply(A.Attempt(1, tmp_path, changed={"real.txt": None, "link": None}),
                   ToolContext(cfg=cfg, approver=lambda *a: False)) == ["real.txt"]
    assert not (workspace / "real.txt").exists() and (workspace / "link").is_symlink()   # symlinks aren't deleted


def test_eval_runs_attempts_and_records_the_oracle(cfg, repo, tmp_path):
    from agent_harness import codeevals as CE
    task = CE.CodeTask("calc", "dev", "python", "bugfix", "fix add", {"pyproject.toml": (repo / "pyproject.toml")
                       .read_text(), "calc.py": BUGGY, "tests/test_calc.py": TEST},
                       {"test_hidden_calc.py": "from calc import add\n\n\ndef test_h():\n    assert add(10, 5) == 15\n"},
                       {"calc.py": "def add(a, b):\n    return a + b\n"})
    row = CE.run_one(task, cfg, FakeClient(_three_attempts()), tmp_path / "eval", attempts=3)
    assert row["passed"] and row["winner"] == 2 and row["oracle_passed"] == {1: False, 2: True, 3: False}
