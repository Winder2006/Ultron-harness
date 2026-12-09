"""Coding-agent safeguards (phase 1): syntax checks on edits, the staleness check, edited-region feedback, the test
toolchain in the sandbox, long and background shell commands, test-before-done and progress-based auto-continue."""
import json
import shutil
import sys
import time
from pathlib import Path

import pytest

from agent_harness import coding
from agent_harness.config import ConfigError, load_config
from agent_harness.loop import AUTO_CONTINUE_MESSAGE, Agent
from agent_harness.tools import build_tools, dispatch, jobs
from agent_harness.tools.base import Tool
from agent_harness.tools.shell import sandbox_works, toolchain_args
from conftest import FakeClient, response, tool_call


@pytest.fixture
def quiet(cfg):
    cfg.approve_file_writes = False  # these tests are about the checks, not the approval prompt
    return cfg


@pytest.fixture
def run(quiet, ctx):
    tools = build_tools(quiet)[0]
    return lambda name, **a: dispatch(tools, name, json.dumps(a), ctx)


# ---- syntax checks -----------------------------------------------------------------------------------------------

def test_an_edit_that_breaks_python_is_refused(run, workspace):
    (workspace / "app.py").write_text("def f(x):\n    return x + 1\n")
    out, ok = run("edit_file", path="app.py", old_text="return x + 1", new_text="return (x + 1")
    assert not ok and "NOT applied" in out and "line 2" in out and "return (x + 1" in out
    assert (workspace / "app.py").read_text() == "def f(x):\n    return x + 1\n"
    out, ok = run("edit_file", path="app.py", old_text="return x + 1", new_text="return x + 2")
    assert ok and "Updated app.py" in out


def test_compile_errors_count_and_warnings_stay_quiet(run, workspace):
    import warnings
    out, ok = run("write_file", path="a.py", content="return 5\n")       # parses, but doesn't compile
    assert not ok and "outside function" in out
    with warnings.catch_warnings(record=True) as caught:                 # a SyntaxWarning would print in the terminal
        warnings.simplefilter("always")
        out, ok = run("write_file", path="b.py", content='import re\nP = re.compile("\\d+")\n')
    assert ok and not [w for w in caught if issubclass(w.category, SyntaxWarning)]


def test_check_syntax_false_and_the_config_switch(run, quiet, workspace, ctx):
    out, ok = run("write_file", path="draft.py", content="def f(:\n", check_syntax=False)
    assert ok and (workspace / "draft.py").exists()
    quiet.check_syntax = False
    out, ok = run("write_file", path="draft2.py", content="def f(:\n")
    assert ok


def test_an_already_broken_file_gets_a_warning_not_a_refusal(run, workspace):
    (workspace / "half.py").write_text("def f(:\n    pass\nx = 1\n")
    out, ok = run("edit_file", path="half.py", old_text="x = 1", new_text="x = 2")
    assert ok and "still doesn't parse" in out and "x = 2" in (workspace / "half.py").read_text()


def test_json_and_toml(run, workspace):
    out, ok = run("write_file", path="package.json", content='{"name": "x",}\n')
    assert not ok and "line 1" in out
    out, ok = run("write_file", path="tsconfig.json", content='{\n  // comments are fine here\n  "a": 1\n}\n')
    assert ok
    out, ok = run("write_file", path="pyproject.toml", content='[project]\nname = "x\n')
    assert not ok and "syntax error" in out
    out, ok = run("write_file", path="pyproject2.toml", content='[project]\nname = "x"\n')
    assert ok


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_javascript(run, workspace):
    out, ok = run("write_file", path="a.js", content="function f( {\n  return 1;\n}\n")
    assert not ok and "SyntaxError" in out and "<file>" in out
    out, ok = run("write_file", path="esm.js", content="import fs from 'node:fs';\nexport const a = 1;\n")
    assert ok                                                          # an ES module in a .js file is fine
    out, ok = run("write_file", path="b.mjs", content="export const a = ;\n")
    assert not ok
    out, ok = run("write_file", path="c.js", content="const A = () => <div>hi</div>;\n")
    assert ok                                                          # JSX in .js: not a syntax error to refuse


def test_edit_files_checks_every_file_before_writing_any(run, workspace):
    (workspace / "a.py").write_text("A = 1\n")
    (workspace / "b.py").write_text("B = 1\n")
    out, ok = run("edit_files", edits=[{"path": "a.py", "old_text": "A = 1", "new_text": "A = 2"},
                                       {"path": "b.py", "old_text": "B = 1", "new_text": "B = (2"}])
    assert not ok and "b.py" in out
    assert (workspace / "a.py").read_text() == "A = 1\n"                 # nothing was written


# ---- staleness ---------------------------------------------------------------------------------------------------

def test_a_file_changed_since_it_was_read_must_be_read_again(run, workspace):
    (workspace / "m.py").write_text("X = 1\nY = 2\n")
    run("read_file", path="m.py")
    (workspace / "m.py").write_text("X = 1\nY = 3\n")                    # changed behind the agent's back
    out, ok = run("edit_file", path="m.py", old_text="X = 1", new_text="X = 9")
    assert not ok and "changed since you last read" in out
    assert (workspace / "m.py").read_text() == "X = 1\nY = 3\n"
    run("read_file", path="m.py")
    out, ok = run("edit_file", path="m.py", old_text="X = 1", new_text="X = 9")
    assert ok
    out, ok = run("edit_file", path="m.py", old_text="X = 9", new_text="X = 8")  # its own write keeps it fresh
    assert ok


def test_write_file_does_not_replace_an_unseen_file(run, workspace):
    (workspace / "keep.txt").write_text("precious\n")
    out, ok = run("write_file", path="keep.txt", content="new\n")
    assert not ok and "haven't read it" in out and (workspace / "keep.txt").read_text() == "precious\n"
    run("read_file", path="keep.txt")
    assert run("write_file", path="keep.txt", content="new\n")[1]
    assert run("write_file", path="keep.txt", content="newer\n")[1]       # its own earlier write counts as seen
    assert run("write_file", path="fresh.txt", content="x\n")[1]          # new files need no read


def test_edit_files_refuses_a_stale_file(run, workspace):
    (workspace / "a.txt").write_text("a\n")
    (workspace / "b.txt").write_text("b\n")
    run("read_file", path="b.txt")
    (workspace / "b.txt").write_text("b changed\n")
    out, ok = run("edit_files", edits=[{"path": "a.txt", "old_text": "a", "new_text": "A"},
                                       {"path": "b.txt", "old_text": "b", "new_text": "B"}])
    assert not ok and "b.txt has changed" in out and (workspace / "a.txt").read_text() == "a\n"


# ---- feedback ----------------------------------------------------------------------------------------------------

def test_edits_return_the_edited_region_with_line_numbers(run, workspace):
    (workspace / "big.py").write_text("".join(f"v{i} = {i}\n" for i in range(1, 51)))
    out, ok = run("edit_file", path="big.py", old_text="v25 = 25\n", new_text="v25 = 25\nextra = True\n")
    assert ok and "Edited region now" in out
    assert "    26\textra = True" in out and "    23\tv23 = 23" in out and "v10 = 10" not in out


def test_changed_snippet_is_bounded():
    from agent_harness.tools.files import changed_snippet
    old = "".join(f"line {i}\n" for i in range(500))
    new = "".join(f"LINE {i}\n" for i in range(500))
    snippet = changed_snippet(old, new)
    assert snippet.count("\n") <= 42 and "more changes" in snippet


# ---- the toolchain inside the sandbox ----------------------------------------------------------------------------

@pytest.fixture
def boxed(quiet, ctx):
    if not sandbox_works(str(quiet.workspace))[0]:
        pytest.skip("bubblewrap sandbox unavailable")
    if not toolchain_args(quiet):
        pytest.skip("not running inside a venv")
    quiet.shell_sandbox = True
    tools = build_tools(quiet)[0]
    return lambda **a: dispatch(tools, "run_shell", json.dumps(a), ctx)


def test_pytest_runs_in_the_sandbox_and_the_toolchain_is_read_only(boxed, workspace):
    (workspace / "test_one.py").write_text("def test_ok():\n    assert 1 + 1 == 2\n")
    out, ok = boxed(command="python3 -m pytest -q test_one.py && pytest -q test_one.py")
    assert out.startswith("exit code 0") and out.count("1 passed") == 2, out
    try:
        out, ok = boxed(command=f"touch {sys.prefix}/planted && echo WROTE || echo read-only")
        assert "read-only" in out and "WROTE" not in out and not (Path(sys.prefix) / "planted").exists()
    finally:
        (Path(sys.prefix) / "planted").unlink(missing_ok=True)


def test_the_toolchain_never_exposes_more_than_a_package_folder(quiet, monkeypatch, tmp_path):
    fake = tmp_path / "venv"
    (fake / "bin").mkdir(parents=True)
    (fake / "bin" / "python").write_text("")
    (fake / "pyvenv.cfg").write_text("home = /usr/bin\n")
    monkeypatch.setattr(sys, "prefix", str(fake))
    assert toolchain_args(quiet)[:3] == ["--ro-bind", str(fake), str(fake)]
    (fake / ".env").write_text("LLM_API_KEY=x\n")                        # a folder with secrets: never mounted
    assert toolchain_args(quiet) == []
    (fake / ".env").unlink()
    quiet.sandbox_toolchain = False
    assert toolchain_args(quiet) == []


def test_without_the_toolchain_pytest_is_not_there(boxed, quiet, workspace, ctx):
    quiet.sandbox_toolchain = False
    out, ok = dispatch(build_tools(quiet)[0], "run_shell", json.dumps({"command": "command -v pytest || echo none"}),
                       ctx)
    assert "none" in out


# ---- long and background commands --------------------------------------------------------------------------------

def test_timeout_argument_and_the_watchdog(boxed, quiet, ctx):
    out, ok = boxed(command="sleep 5; echo late", timeout=1)
    assert "killed after 1s timeout" in out and "late" not in out
    quiet.tool_timeout = 1                                                 # the watchdog allows the asked-for time
    started = time.monotonic()
    out, ok = boxed(command="sleep 2; echo finished", timeout=10)
    assert ok and "finished" in out and time.monotonic() - started < 8


def test_background_jobs(boxed, quiet, ctx):
    out, ok = boxed(command="echo starting; sleep 1; echo all-done", background=True)
    assert ok and "Started background job 1" in out and "sandboxed" in out
    job = lambda **a: dispatch(build_tools(quiet)[0], "job", json.dumps(a), ctx)
    out, ok = job(action="status", id=1, wait=20)
    assert "finished, exit code 0" in out and "all-done" in out
    out, ok = boxed(command="sleep 60", background=True)
    out, ok = job(action="stop", id=2)
    assert "stopped" in out and not ctx.jobs[1].running
    assert "job 1" in job(action="list")[0] and "job 2" in job(action="list")[0]
    out, ok = job(action="status", id=9)
    assert not ok and "no job" in out


def test_background_jobs_are_bounded(boxed, quiet, ctx, monkeypatch):
    monkeypatch.setattr(jobs, "MAX_JOB_SECONDS", 1)
    boxed(command="sleep 30", background=True)
    deadline = time.monotonic() + 10
    while ctx.jobs[0].running and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not ctx.jobs[0].running and "ran longer" in ctx.jobs[0].status()
    monkeypatch.setattr(jobs, "MAX_JOBS", 1)
    boxed(command="sleep 30", background=True)
    out, ok = boxed(command="sleep 30", background=True)
    assert not ok and "already running" in out
    jobs.stop_all(ctx)
    assert not any(j.running for j in ctx.jobs)


def test_background_commands_get_the_same_checks(boxed, quiet, ctx, approver):
    quiet.approval_mode = "auto"
    out, ok = dispatch(build_tools(quiet)[0], "run_shell", json.dumps({"command": "sudo ls", "background": True}), ctx)
    assert "BLOCKED by auto mode" in out and not ctx.jobs
    quiet.approval_mode = "ask"
    out, ok = dispatch(build_tools(quiet)[0], "run_shell",
                       json.dumps({"command": "echo hi", "sandbox": False, "background": True}), ctx)
    assert "DENIED" in out and approver.calls and not ctx.jobs           # still asks first in ask mode


# ---- test-before-done --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("command", ["pytest -q", "python3 -m pytest tests/", "python -m unittest discover",
                                     "npm test", "npm run test", "node --test", "go test ./...", "cargo test",
                                     "make test", "cd app && python3 tests/test_api.py", "npx vitest run"])
def test_test_commands_are_recognised(command):
    assert coding.is_test_command(command)


@pytest.mark.parametrize("command", ["python3 app.py", "ls tests", "cat test_x.py", "npm install", "echo testing"])
def test_other_commands_are_not_test_runs(command):
    assert not coding.is_test_command(command)


def _fake_shell(results):
    it = iter(results)
    return Tool("run_shell", "t", {"type": "object", "properties": {"command": {"type": "string"}}},
                lambda a, c: next(it))


def _coding_agent(cfg, ctx, script, shell_results=()):
    cfg.approve_file_writes, cfg.critic = False, False
    tools = build_tools(cfg)[0]
    tools["run_shell"] = _fake_shell(shell_results)
    client = FakeClient(script)
    return Agent(cfg, client, tools, ctx), client


def _edit_then(*after):
    return [response(tool_calls=[tool_call("edit_file", json.dumps(
        {"path": "pkg/app.py", "old_text": "X = 1", "new_text": "X = 2"}), id="e")])] + list(after)


@pytest.fixture
def project(workspace):
    (workspace / "pkg").mkdir()
    (workspace / "pkg" / "pyproject.toml").write_text('[project]\nname = "pkg"\n')
    (workspace / "pkg" / "app.py").write_text("X = 1\n")
    (workspace / "pkg" / "tests").mkdir()
    (workspace / "pkg" / "tests" / "test_app.py").write_text("def test_x():\n    pass\n")
    return workspace


def test_code_changed_in_a_project_with_tests_means_run_them(cfg, ctx, project):
    script = _edit_then(response(tool_calls=[tool_call("read_file", json.dumps({"path": "pkg/app.py"}), id="r")]),
                        response(content="Done."),                                 # re-read only: not enough
                        response(tool_calls=[tool_call("run_shell", json.dumps({"command": "cd pkg && pytest -q"}),
                                                       id="t")]),
                        response(content="Done, tests pass."))
    agent, client = _coding_agent(cfg, ctx, script, ["exit code 0\n1 passed"])
    result = agent.run_turn("change X")
    assert result.final_text == "Done, tests pass." and len(client.requests) == 5
    nudge = client.requests[3]["messages"][-1]["content"]
    assert "haven't run them" in nudge and "pkg/tests/test_app.py" in nudge and "pytest" in nudge


def test_a_failing_test_run_is_sent_back_once(cfg, ctx, project):
    script = _edit_then(response(tool_calls=[tool_call("run_shell", json.dumps({"command": "pytest"}), id="t")]),
                        response(content="Done."), response(content="They fail for an unrelated reason."))
    agent, client = _coding_agent(cfg, ctx, script, ["exit code 1\n1 failed"])
    result = agent.run_turn("change X")
    assert "FAILED" in client.requests[3]["messages"][-1]["content"]
    assert result.final_text == "They fail for an unrelated reason." and len(client.requests) == 4


def test_no_test_nudge_without_tests_or_for_non_code(cfg, ctx, workspace):
    (workspace / "app.py").write_text("X = 1\n")
    (workspace / "README.md").write_text("old\n")
    script = [response(tool_calls=[tool_call("edit_file", json.dumps(
                  {"path": "README.md", "old_text": "old", "new_text": "new"}), id="e")]),
              response(tool_calls=[tool_call("read_file", json.dumps({"path": "README.md"}), id="r")]),
              response(content="Done.")]
    (workspace / "tests").mkdir()
    (workspace / "tests" / "test_app.py").write_text("def test(): pass\n")
    agent, client = _coding_agent(cfg, ctx, script)
    assert agent.run_turn("fix the readme").final_text == "Done." and len(client.requests) == 3


def test_a_background_test_job_counts_when_it_finishes(cfg, ctx, project):
    state = {"tool_calls": 0, "changed": ["pkg/app.py"], "verified": False, "tested": False}
    Agent._track_changes(state, "job", "{}", "job 1 [finished, exit code 0, 3s, sandboxed]: cd pkg && pytest -q", True)
    assert state["tested"] and state["tests_passed"] and state["verified"]


# ---- step budget and auto-continue -------------------------------------------------------------------------------

def test_call_budget_defaults(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"LLM_API_KEY=k\nWORKSPACE_DIR={tmp_path}/ws\nSCOPE_FILE={tmp_path}/s.toml\n")
    c = load_config(env)
    assert c.max_iterations == 100 and c.subagent_max_iterations == 40
    env.write_text(f"LLM_API_KEY=k\nWORKSPACE_DIR={tmp_path}/ws\nSCOPE_FILE={tmp_path}/s.toml\nMAX_ITERATIONS=1000\n")
    assert load_config(env).max_iterations == 1000
    env.write_text(f"LLM_API_KEY=k\nWORKSPACE_DIR={tmp_path}/ws\nSCOPE_FILE={tmp_path}/s.toml\nMAX_ITERATIONS=1001\n")
    with pytest.raises(ConfigError):
        load_config(env)


def test_auto_continue_counts_file_changes_without_a_plan(cfg, ctx, workspace):
    cfg.max_iterations, cfg.auto_continue, cfg.loop_guard, cfg.approve_file_writes = 2, 2, False, False
    n = {"i": 0}

    def script(_):
        n["i"] += 1
        return response(tool_calls=[tool_call("write_file", json.dumps({"path": f"f{n['i']}.txt", "content": "x"}),
                                              id=f"w{n['i']}")])
    client = FakeClient(script)
    Agent(cfg, client, build_tools(cfg)[0], ctx).run_task("build it")
    assert len(client.requests) == 6                                       # 1 budget + 2 automatic ones


def test_no_auto_continue_without_progress_or_when_the_plan_is_done(cfg, ctx, workspace):
    cfg.max_iterations, cfg.auto_continue, cfg.loop_guard = 2, 2, False
    client = FakeClient(lambda n: response(tool_calls=[tool_call("list_files", "{}", id=f"l{n}")]))
    Agent(cfg, client, build_tools(cfg)[0], ctx).run_task("look around")
    assert len(client.requests) == 2
    cfg.approve_file_writes = False
    client = FakeClient(lambda n: response(tool_calls=[tool_call("write_file", json.dumps(
        {"path": f"g{n}.txt", "content": "x"}), id=f"w{n}")]))
    agent = Agent(cfg, client, build_tools(cfg)[0], ctx)
    ctx.plan = [{"step": "all", "status": "done"}]                         # files change, but the plan says done
    agent.run_task("more")
    assert len(client.requests) == 2 and not any(m.get("content") == AUTO_CONTINUE_MESSAGE for m in agent.messages)
