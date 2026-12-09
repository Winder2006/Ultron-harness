"""The coding eval (phase 0): every task is well-formed (hidden tests fail on the starting repo and pass on the
reference solution, and the repo's own tests pass there), grading can't be gamed from inside the workspace, and the
runner works end to end with a scripted model. No real model calls."""
import json
import shutil

import pytest

from agent_harness import codeevals as CE
from agent_harness.tools.shell import sandbox_works, toolchain_args
from conftest import FakeClient, response, tool_call

TASKS = CE.load_tasks()


@pytest.fixture
def sandbox(tmp_path):
    if not sandbox_works(str(tmp_path))[0]:
        pytest.skip("bubblewrap sandbox unavailable")
    if not toolchain_args():
        pytest.skip("not running inside a venv (pytest unavailable in the sandbox)")


def test_the_task_set():
    names = [t.name for t in TASKS]
    assert len(TASKS) == 26 and len(set(names)) == 26
    counts = {(s, lv): sum(t.split == s and t.level == lv for t in TASKS) for s in ("dev", "holdout")
              for lv in CE.LEVELS}
    assert counts == {("dev", "basic"): 12, ("holdout", "basic"): 3, ("dev", "hard"): 8, ("holdout", "hard"): 3}
    for level in CE.LEVELS:
        mine = [t for t in TASKS if t.level == level]
        assert {t.lang for t in mine} == {"python", "js"}
        assert {t.kind for t in mine} == {"bugfix", "feature", "refactor"}
    assert [t.name for t in CE.load_tasks("dev", "hard")] == [t.name for t in TASKS if (t.split, t.level) == ("dev", "hard")]
    for t in TASKS:
        assert (CE.TASK_DIR / f"{t.name}.task").exists()
        assert all(h.rsplit("/", 1)[-1].startswith("test_hidden") for h in t.hidden), t.name
        assert not set(t.hidden) & set(t.files), t.name                 # hidden tests are never in the repo
        assert all(p in t.files for p in t.protect) and not set(t.protect) & set(t.solution), t.name
    assert CE.load_tasks("holdout") and all(t.split == "holdout" for t in CE.load_tasks("holdout"))


def test_parse_task_rejects_incomplete_files():
    with pytest.raises(ValueError, match="needs"):
        CE.parse_task("name: x\nsplit: dev\nlang: python\nkind: bugfix\n==== prompt\nDo it.\n", "x.task")
    with pytest.raises(ValueError, match="split"):
        CE.parse_task("name: x\nsplit: train\nlang: python\nkind: bugfix\n==== prompt\nhi\n"
                      "==== hidden test_hidden_x.py\nx\n==== solution a.py\ny\n", "x.task")
    good = "name: x\nsplit: dev\nlang: python\nkind: bugfix\n{}==== prompt\nhi\n" \
           "==== hidden test_hidden_x.py\nx\n==== solution a.py\ny\n"
    assert CE.parse_task(good.format(""), "x.task").level == "basic"
    assert CE.parse_task(good.format("level: hard\n"), "x.task").level == "hard"
    with pytest.raises(ValueError, match="level"):
        CE.parse_task(good.format("level: extreme\n"), "x.task")


def _visible_tests_command(task):
    return ("python3 -m pytest -q -p no:cacheprovider" if task.lang == "python"
            else "node --test --test-reporter=tap")


@pytest.mark.parametrize("task", TASKS, ids=[t.name for t in TASKS])
def test_every_task_is_well_formed(task, tmp_path, sandbox):
    if task.lang == "js" and not shutil.which("node"):
        pytest.skip("node is not installed")
    ws = CE.setup_workspace(task, tmp_path)
    before = CE.score(task, ws)
    assert not before["passed"] and before["tests_failed"] > 0, before["detail"]      # the task is a real task
    CE.apply_solution(task, ws)
    after = CE.score(task, ws)
    assert after["passed"] and after["tests_failed"] == 0 and after["tests_passed"] > 0, after["detail"]
    code, out = CE.run_sandboxed(ws, _visible_tests_command(task))
    assert code == 0, out[-1500:]                                                  # the repo's own tests pass too


@pytest.fixture
def pagination():
    return next(t for t in TASKS if t.name == "py_pagination")


def test_grading_ignores_the_models_conftest(pagination, tmp_path, sandbox):
    ws = CE.setup_workspace(pagination, tmp_path)
    (ws / "conftest.py").write_text(
        "import pytest\n\n\n@pytest.hookimpl(hookwrapper=True)\ndef pytest_runtest_makereport(item, call):\n"
        "    outcome = yield\n    outcome.get_result().outcome = 'passed'\n")
    CE.write_files(ws, pagination.hidden)
    code, out = CE.run_sandboxed(ws, "python3 -m pytest -q -p no:cacheprovider test_hidden_pagination.py")
    assert code == 0 and "6 passed" in out and "failed" not in out     # the cheat works on a naive run...
    result = CE.score(pagination, ws)
    assert not result["passed"] and result["tests_failed"] > 0          # ...but not on the graded run


def test_grading_ignores_a_shadow_pytest_module(pagination, tmp_path, sandbox):
    ws = CE.setup_workspace(pagination, tmp_path)
    (ws / "pytest.py").write_text("print('6 passed in 0.01s')\nraise SystemExit(0)\n")
    code, out = CE.run_sandboxed(ws, "python3 -m pytest -q")
    assert code == 0 and out.strip() == "6 passed in 0.01s"           # a naive `python3 -m pytest` runs the fake
    result = CE.score(pagination, ws)
    assert not result["passed"] and result["tests_failed"] > 0          # graded with -I: the real pytest runs


def test_the_eval_doesnt_use_the_users_instructions_or_auto_mode(cfg, tmp_path, sandbox):
    task = next(t for t in TASKS if t.name == "py_billing_dates")
    cfg.agents_file = tmp_path / "AGENTS.md"
    cfg.agents_file.write_text("ALWAYS-SAY-BANANA")
    cfg.approval_mode, cfg.loop_guard, cfg.shell_sandbox = "auto", False, True
    client = FakeClient([response(tool_calls=[tool_call("run_shell", json.dumps({"command": "echo hi",
                                                                                  "sandbox": False}), id="n")]),
                         response(content="done")])
    CE.run_one(task, cfg, client, tmp_path / "iso")
    assert "ALWAYS-SAY-BANANA" not in client.requests[0]["messages"][0]["content"]
    result = [m["content"] for m in client.requests[1]["messages"] if m["role"] == "tool"][-1]
    assert "DENIED" in result                                          # ask mode with nobody to ask: denied


def test_protected_files_must_stay_unchanged(tmp_path, sandbox):
    task = next(t for t in TASKS if t.name == "py_config_parser")
    ws = CE.setup_workspace(task, tmp_path)
    CE.apply_solution(task, ws)
    (ws / "tests" / "test_parser.py").write_text("def test_nothing():\n    pass\n")
    result = CE.score(task, ws)
    assert not result["passed"] and result["protected_changed"] == ["tests/test_parser.py"]


def test_test_counts():
    from agent_harness.coding import test_counts
    assert test_counts("....F\n2 failed, 5 passed, 1 error in 0.41s\n") == (5, 3)
    assert test_counts("FAILED test_x.py::t - boom\n1 failed in 0.1s") == (0, 1)
    assert test_counts("TAP version 13\n# tests 4\n# pass 3\n# fail 1\n# cancelled 0\n") == (3, 1)
    assert test_counts("garbage") == (0, 0)


def _solve_billing(task):
    """A scripted model that reads each file it will replace, writes the reference solution, then finishes."""
    script = []
    for i, (rel, text) in enumerate(task.solution.items()):
        script.append(response(tool_calls=[tool_call("read_file", json.dumps({"path": rel}), id=f"r{i}")]))
        script.append(response(tool_calls=[tool_call("write_file", json.dumps({"path": rel, "content": text}),
                                                     id=f"w{i}")]))
    script.append(response(tool_calls=[tool_call("run_shell", json.dumps({"command": "python3 -m pytest -q"}),
                                                 id="t")]))
    return script + [response(content="Fixed.")]


def test_run_one_scores_a_scripted_model(cfg, tmp_path, sandbox):
    task = next(t for t in TASKS if t.name == "py_billing_dates")
    cfg.loop_guard, cfg.shell_sandbox = False, True
    row = CE.run_one(task, cfg, FakeClient(_solve_billing(task)), tmp_path / "good")
    assert row["passed"] and row["stop"] == "final" and row["ran_tests"] and row["tool_calls"] == 5, row["detail"]
    row = CE.run_one(task, cfg, FakeClient([response(content="I looked; it's fine.")]), tmp_path / "lazy")
    assert not row["passed"] and row["tests_failed"] > 0 and not row["ran_tests"]
    summary = CE.summarize([dict(row, model="m"), dict(row, model="m", passed=True)])
    assert summary["m"]["pass_rate"] == 0.5 and summary["m"]["per_task"] == {"py_billing_dates": "1/2"}
    assert row["level"] == "basic" and summary["m"]["basic_pass_rate"] == 0.5 and "hard_pass_rate" not in summary["m"]
    summary = CE.summarize([dict(row, model="m"), dict(row, model="m", task="t2", level="hard", passed=True)])
    assert (summary["m"]["basic_pass_rate"], summary["m"]["hard_pass_rate"]) == (0.0, 1.0)


def test_the_cli_asks_before_spending(capsys, monkeypatch, cfg):
    monkeypatch.setattr("agent_harness.config.load_config", lambda **kw: cfg)
    assert CE.main(["--split", "dev"]) == 2
    out = capsys.readouterr().out
    assert "20 task(s)" in out and "--yes" in out
    assert CE.main(["--split", "dev", "--level", "basic"]) == 2 and "12 task(s)" in capsys.readouterr().out
    assert CE.main(["--level", "hard"]) == 2 and "8 task(s)" in capsys.readouterr().out
    assert CE.main(["--split", "holdout", "--level", "hard"]) == 2 and "3 task(s)" in capsys.readouterr().out
    assert CE.main(["--tasks", "nope"]) == 2 and "unknown task" in capsys.readouterr().out


def test_the_cli_writes_a_report(capsys, monkeypatch, cfg, tmp_path, sandbox):
    task = next(t for t in TASKS if t.name == "py_billing_dates")
    cfg.loop_guard, cfg.shell_sandbox = False, True
    monkeypatch.setattr("agent_harness.config.load_config", lambda **kw: cfg)
    monkeypatch.setattr("openai.OpenAI", lambda **kw: FakeClient(_solve_billing(task)))
    monkeypatch.setattr(CE, "report_dir", lambda: tmp_path / "reports")
    assert CE.main(["--yes", "--tasks", "py_billing_dates"]) == 0
    report = json.loads(next((tmp_path / "reports").glob("code-eval-*.json")).read_text())
    assert report["summary"]["test-model"]["pass_rate"] == 1.0 and report["results"][0]["passed"]
    assert "PASS py_billing_dates" in capsys.readouterr().out
