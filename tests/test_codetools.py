"""Coding tools (phase 2): code_map (repo map and symbol finder), changes (the task's diff), delegate mode=explore,
the critic's view of the diff, and code mode (MODE=code, --mode, /mode)."""
import json
import os

import pytest

from agent_harness.config import ConfigError, load_config
from agent_harness.loop import CRITIC_TOOLS, Agent
from agent_harness.snapshots import Snapshots
from agent_harness.tools import build_tools, dispatch
from agent_harness.tools.agents import EXPLORE_TOOLS
from conftest import LLM_KEY, FakeClient, response, tool_call


@pytest.fixture
def run(cfg, ctx):
    cfg.approve_file_writes = False
    tools = build_tools(cfg)[0]
    return lambda name, **a: dispatch(tools, name, json.dumps(a), ctx)


@pytest.fixture
def project(workspace):
    (workspace / "pkg").mkdir()
    (workspace / "pkg" / "core.py").write_text(
        "MAX_ITEMS = 10\n\n\nclass Store:\n    def __init__(self):\n        self.items = {}\n\n"
        "    def get(self, key,\n            default=None):\n        return self.items.get(key, default)\n\n\n"
        "def make_store():\n    return Store()\n")
    (workspace / "pkg" / "api.py").write_text(
        "from pkg.core import Store, make_store\n\n\ndef handler(request):\n    store = make_store()\n"
        "    other = Store()\n    return store.get(request)\n")
    (workspace / "web").mkdir()
    (workspace / "web" / "app.js").write_text(
        "export function renderPage(state) {\n  return state;\n}\n\nexport class Router {\n  route(path) {\n"
        "    return renderPage(path);\n  }\n}\n\nconst helper = (x) => x + 1;\n")
    (workspace / "main.go").write_text("package main\n\ntype Server struct {}\n\nfunc (s *Server) Serve(port int) {\n}\n")
    (workspace / "node_modules").mkdir()
    (workspace / "node_modules" / "dep.js").write_text("function vendored() {}\n")
    (workspace / "tests").mkdir()
    (workspace / "tests" / "test_core.py").write_text("from pkg.core import Store\n\ndef test_store():\n    Store()\n")
    return workspace


# ---- code_map ----------------------------------------------------------------------------------------------------

def test_map_lists_definitions_ranked_by_use(run, project):
    out, ok = run("code_map")
    assert ok
    assert out.index("pkg/core.py") < out.index("pkg/api.py")                 # core is used elsewhere: first
    assert "     4  class Store:" in out and "def get(self, key, default=None):" in out   # multi-line signature
    assert "MAX_ITEMS = 10" in out and "make_store" in out
    assert "export function renderPage(state) {" in out and "route(path) {" in out and "const helper" in out
    assert "type Server struct {}" in out and "func (s *Server) Serve(port int) {" in out
    assert "vendored" not in out                                                # node_modules is skipped
    assert "class Store:  (4)" in out                                           # 4 uses in other files


def test_ranking_prefers_used_code_over_bulk_and_tests(run, project):
    (project / "pkg" / "bulk.py").write_text("".join(f"def unused_{i}():\n    pass\n" for i in range(15)))
    (project / "pkg" / "lib.py").write_text("def util_fn():\n    pass\n")
    (project / "pkg" / "uses.py").write_text("from pkg.lib import util_fn\nutil_fn()\n")
    (project / "tests" / "helpers.py").write_text("def make_thing():\n    pass\n")
    for i in range(3):
        (project / "tests" / f"test_h{i}.py").write_text("from tests.helpers import make_thing\n")
    out, ok = run("code_map")
    assert out.index("pkg/core.py") < out.index("pkg/bulk.py")         # used code beats lots of unused code
    assert out.index("pkg/lib.py") < out.index("tests/helpers.py")     # test helpers rank below product code


def test_map_path_focus_and_budget(run, project):
    out, ok = run("code_map", path="web")
    assert ok and "web/app.js" in out and "pkg/core.py" not in out
    out, ok = run("code_map", path="pkg/api.py")
    assert ok and "def handler(request):" in out and "core.py" not in out.split("\n", 2)[2]
    out, ok = run("code_map", focus="Router")
    assert out.index("web/app.js") < out.index("pkg/core.py")
    for i in range(80):
        (project / f"mod{i}.py").write_text("".join(f"def function_number_{i}_{j}(a, b):\n    pass\n" for j in range(30)))
    out, ok = run("code_map", max_chars=2000)
    assert ok and len(out) < 2000 + 2000 and "more files" in out               # the rest is listed by name only
    assert "more definitions (path=" in out                                     # compact: fewer details per file


def test_find_shows_definitions_and_uses(run, project):
    out, ok = run("code_map", action="find", symbol="make_store")
    assert ok and "1 definition(s)" in out
    assert "pkg/core.py:13  def make_store():" in out
    assert "pkg/api.py:1: from pkg.core import Store, make_store" in out and "pkg/api.py:5:" in out
    out, ok = run("code_map", action="find", symbol="make_stor")
    assert "No definition" in out and "make_store" in out                       # a close name is suggested
    out, ok = run("code_map", action="find", symbol="a b")
    assert not ok


def test_unparseable_python_still_maps(run, workspace):
    (workspace / "broken.py").write_text("def ok():\n    pass\n\ndef broken(:\n    pass\n")
    out, ok = run("code_map")
    assert ok and "def ok():" in out and "def broken(:" in out


def test_code_map_never_leaves_the_workspace(run, workspace, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    # One outside file per route in, so each protection is tested on its own (a hard link would also raise the link
    # count of a file reached through a symlink, hiding the symlink checks behind the hard-link check).
    (outside / "via_dir.py").write_text("def leaked_via_dir():\n    pass\n")
    (outside / "via_file.py").write_text("def leaked_via_file():\n    pass\n")
    (outside / "via_hardlink.py").write_text("def leaked_via_hardlink():\n    pass\n")
    os.symlink(outside, workspace / "linked_dir")
    os.symlink(outside / "via_file.py", workspace / "linked_file.py")
    os.link(outside / "via_hardlink.py", workspace / "hardlinked.py")
    (workspace / "real.py").write_text("def visible():\n    pass\n")
    out, ok = run("code_map")
    assert ok and "visible" in out and "leaked" not in out
    out, ok = run("code_map", action="find", symbol="leaked_via_dir")
    assert "No definition" in out
    out, ok = run("code_map", path="linked_dir")
    assert not ok and "symlink" in out
    out, ok = run("code_map", path="../outside")
    assert not ok


# ---- changes -----------------------------------------------------------------------------------------------------

@pytest.fixture
def snapped(cfg, ctx, tmp_path):
    snaps = Snapshots(cfg.workspace, tmp_path / "snapstore")
    (cfg.workspace / "keep.py").write_text("A = 1\n")
    (cfg.workspace / "gone.txt").write_text("bye\n")
    snaps.init()
    ctx.snapshots = snaps
    return snaps


def test_changes_shows_every_kind_of_change_since_the_task_started(run, snapped, cfg):
    out, ok = run("changes")
    assert ok and "No changes" in out
    (cfg.workspace / "early.txt").write_text("before the task\n")
    snapped.mark_task()
    run("read_file", path="keep.py")
    run("edit_file", path="keep.py", old_text="A = 1", new_text="A = 2")       # a file tool
    (cfg.workspace / "new.txt").write_text("made by a shell command\n")         # as if by run_shell
    (cfg.workspace / "gone.txt").unlink()
    out, ok = run("changes")
    assert ok and "keep.py" in out and "-A = 1" in out and "+A = 2" in out
    assert "+made by a shell command" in out and "gone.txt" in out and "-bye" in out
    assert "early.txt" not in out                                               # before the task: not included
    out, ok = run("changes", since="session")
    assert "early.txt" in out
    out, ok = run("changes", path="keep.py")
    assert "keep.py" in out and "new.txt" not in out
    out, ok = run("changes", stat_only=True)
    assert "keep.py" in out and "+A = 2" not in out


def test_changes_without_snapshots(run, ctx):
    ctx.snapshots = None
    out, ok = run("changes")
    assert not ok and "snapshots are off" in out


def test_run_task_marks_the_task_start(cfg, ctx, snapped):
    client = FakeClient([response(content="done")])
    Agent(cfg, client, build_tools(cfg)[0], ctx).run_task("hi")
    assert snapped.task_base                                                    # set when the task started


def test_the_task_base_moves_with_each_task(cfg, ctx, snapped):
    agent = Agent(cfg, FakeClient([response(content="a"), response(content="b")]), build_tools(cfg)[0], ctx)
    agent.run_task("one")
    first = snapped.task_base
    (cfg.workspace / "between.txt").write_text("x\n")
    agent.run_task("two")
    assert first and snapped.task_base and snapped.task_base != first


# ---- delegate mode=explore ---------------------------------------------------------------------------------------

def test_explore_mode_runs_a_read_only_sub_agent(cfg, ctx):
    spawned = []
    ctx.spawn = lambda task, tool_names=None, max_iterations=None: spawned.append((task, tool_names)) or (
        "Store is defined at pkg/core.py:4", False, "final")
    tools = build_tools(cfg)[0]
    out, ok = dispatch(tools, "delegate", json.dumps({"task": "where is Store defined?", "mode": "explore"}), ctx)
    assert ok and out.startswith("Explorer finished") and "pkg/core.py:4" in out
    task, names = spawned[-1]
    assert names == EXPLORE_TOOLS and "read-only code explorer" in task and "where is Store defined?" in task
    assert not {"write_file", "edit_file", "run_shell", "fetch_url"} & set(names)
    out, ok = dispatch(tools, "delegate", json.dumps({"task": "x"}), ctx)
    assert spawned[-1] == ("x", None) and out.startswith("Sub-agent finished")
    out, ok = dispatch(tools, "delegate", json.dumps({"task": "x", "mode": "write"}), ctx)
    assert not ok


def test_explore_sub_agent_really_gets_only_read_tools(cfg, ctx, project):
    cfg.enable_subagents = True
    script = [response(tool_calls=[tool_call("delegate", json.dumps({"task": "find Store", "mode": "explore"}), id="d")]),
              response(content="pkg/core.py:4"),                            # the explorer's report
              response(content="Found it.")]
    client = FakeClient(script)
    Agent(cfg, client, build_tools(cfg)[0], ctx).run_turn("where is Store?")
    child = {t["function"]["name"] for t in client.requests[1]["tools"]}
    assert child == set(EXPLORE_TOOLS) & set(build_tools(cfg)[0])
    assert "code_map" in child and "write_file" not in child


def test_the_critic_can_see_the_diff(cfg, ctx):
    assert {"changes", "code_map"} <= set(CRITIC_TOOLS)
    seen = {}
    agent = Agent(cfg, FakeClient([]), build_tools(cfg)[0], ctx)
    agent.current_turn = {"user": "fix it"}
    ctx.spawn = lambda task, tool_names=None, max_iterations=None: seen.update(task=task, names=tool_names) or (
        "LGTM", False, "final")
    assert agent._critic("Done.", ["a.py"]) == ""
    assert "changes" in seen["names"] and "changes tool" in seen["task"]


# ---- code mode ---------------------------------------------------------------------------------------------------

def test_code_mode_tool_set_and_prompt(cfg, ctx):
    cfg.enable_browser = True
    general = build_tools(cfg)[0]
    assert {"site_recon", "decode", "assessment", "browse", "browser_open"} <= set(general)
    cfg.mode = "code"
    code, notes = build_tools(cfg)
    assert not {n for n in code if n.startswith("browse") or n in ("site_recon", "decode", "assessment",
                                                                    "assessment_view", "run_network")}
    assert {"code_map", "changes", "write_file", "edit_file", "run_shell", "job", "fetch_url", "grep"} <= set(code)
    assert any("code mode" in n for n in notes)
    system = Agent(cfg, FakeClient([]), code, ctx).messages[0]["content"]
    assert "CODE MODE is on" in system and "code_map action=find symbol=NAME" in system and "pytest" in system
    cfg.mode = "general"
    assert "CODE MODE" not in Agent(cfg, FakeClient([]), general, ctx).messages[0]["content"]


def test_mode_config(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"LLM_API_KEY=k\nWORKSPACE_DIR={tmp_path}/ws\nSCOPE_FILE={tmp_path}/s.toml\nMODE=code\n")
    assert load_config(env).mode == "code"
    env.write_text(f"LLM_API_KEY=k\nWORKSPACE_DIR={tmp_path}/ws\nSCOPE_FILE={tmp_path}/s.toml\nMODE=hacker\n")
    with pytest.raises(ConfigError, match="MODE"):
        load_config(env)


def _env(tmp_path):
    env = tmp_path / ".env"
    env.write_text("\n".join([f"LLM_API_KEY={LLM_KEY}", "LLM_BASE_URL=https://llm.test/v1", "MODEL=m",
                              f"WORKSPACE_DIR={tmp_path}/ws", f"LOG_DIR={tmp_path}/logs", f"SNAPSHOT_DIR={tmp_path}/snap",
                              f"SESSIONS_DIR={tmp_path}/sessions", f"AGENTS_FILE={tmp_path}/AGENTS.md",
                              f"SCOPE_FILE={tmp_path}/SCOPE.toml", "STREAM=false"]) + "\n")
    env.chmod(0o600)
    return env


def _names(request):
    return {t["function"]["name"] for t in request["tools"]}


def test_mode_flag_and_command(tmp_path, monkeypatch):
    import agent_harness.__main__ as cli
    from rich.console import Console
    env = _env(tmp_path)
    fake = FakeClient([response(content="ok")] * 3)
    monkeypatch.setattr(cli, "OpenAI", lambda **kw: fake)
    assert cli.main(["-p", "hi", "--env-file", str(env), "--no-browser", "--mode", "code"]) == 0
    assert "site_recon" not in _names(fake.requests[0]) and "CODE MODE is on" in fake.requests[0]["messages"][0]["content"]
    lines = iter(["/mode code", "build it", "/mode general", "now research", "/exit"])
    monkeypatch.setattr(Console, "input", lambda self, *a, **k: next(lines))
    monkeypatch.setattr(cli, "refuseless_balance", lambda *a, **k: None)
    assert cli.main(["--env-file", str(env), "--no-browser"]) == 0
    coding, research = fake.requests[1], fake.requests[2]
    assert "site_recon" not in _names(coding) and "code_map" in _names(coding)
    assert "CODE MODE is on" in coding["messages"][0]["content"]
    assert "site_recon" in _names(research) and "CODE MODE" not in research["messages"][0]["content"]
