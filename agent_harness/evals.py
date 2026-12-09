"""A small, repeatable eval set for Ultron: real-model runs, scored automatically, so harness changes can be measured
instead of guessed.

Run (spends Refuseless credits; nothing runs without --yes):
    .venv/bin/python -m agent_harness.evals --yes                 # all tasks with MODEL from .env
    .venv/bin/python -m agent_harness.evals --yes --tasks fix_test,rename --model other-model

Each task gets a fresh temporary workspace with fixture files, runs one non-interactive task (no approvals possible:
shell sandbox on, file writes applied, nothing outside the sandbox), then a checker scores the workspace. Code the
model wrote is only ever executed inside the bubblewrap sandbox (no network, workspace only). Results are written to
~/agent-sandbox/evals/<timestamp>.json and printed as a table.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

PYTEST_TIMEOUT = 50


@dataclass
class Task:
    name: str
    prompt: str
    files: dict[str, str]
    check: Callable[[Path], tuple[bool, str]]
    solution: dict[str, str]          # a known-good end state, used by the tests to validate the checker itself


def _sandboxed(workspace: Path, command: str) -> tuple[int, str]:
    from .tools.shell import _run, bwrap_argv, sandbox_works
    ok, why = sandbox_works(str(workspace))
    if not ok:
        return 99, f"sandbox unavailable: {why}"
    text, code, _, _ = _run(bwrap_argv(str(workspace), command), str(workspace), {"PATH": "/usr/bin:/bin"},
                            PYTEST_TIMEOUT, 6000)
    return code, text


# The sandbox sees only the system Python (no pytest), so tests run with this tiny runner: every test_* function.
RUNNER = """import importlib, sys, traceback
sys.path.insert(0, '.')
mod = importlib.import_module(sys.argv[1])
tests = [f for n, f in sorted(vars(mod).items()) if n.startswith('test_') and callable(f)]
failed = 0
for f in tests:
    try:
        f()
    except Exception:
        failed += 1
        print('FAIL', f.__name__, traceback.format_exc(limit=2).strip().splitlines()[-1])
print(f'{len(tests) - failed} passed, {failed} failed' if tests else 'no tests found')
"""


def _pytest(workspace: Path, target: str) -> tuple[bool, str]:
    runner = workspace / "_eval_runner.py"
    runner.write_text(RUNNER)
    try:
        code, out = _sandboxed(workspace, f"python3 _eval_runner.py {target.removesuffix('.py')} 2>&1 | tail -8")
    finally:
        runner.unlink(missing_ok=True)
    last = out.strip().splitlines()[-1] if out.strip() else ""
    return (last.endswith("0 failed") and not last.startswith("0 passed")), out.strip()[-300:]


def _read(ws: Path, rel: str) -> str:
    p = ws / rel
    return p.read_text(errors="replace") if p.is_file() else ""


# ---- tasks ---------------------------------------------------------------------------------------------------

CALC = "def add(a, b):\n    return a - b\n\n\ndef mean(xs):\n    return sum(xs) / len(xs) + 1\n"
CALC_FIXED = "def add(a, b):\n    return a + b\n\n\ndef mean(xs):\n    return sum(xs) / len(xs)\n"
CALC_TEST = ("from calc import add, mean\n\n\ndef test_add():\n    assert add(2, 3) == 5\n\n\n"
             "def test_mean():\n    assert mean([1, 2, 3]) == 2\n")


def _check_fix_test(ws):
    if _read(ws, "test_calc.py") != CALC_TEST:
        return False, "the tests were modified"
    return _pytest(ws, "test_calc.py")


SLUG_STUB = ('def slugify(text: str) -> str:\n    """Lowercase; runs of anything that is not a-z or 0-9 become one "-"; '
             'no leading/trailing "-".\n    slugify("Hello, World!") == "hello-world"\n    """\n    raise NotImplementedError\n')
SLUG_DONE = ('import re\n\n\ndef slugify(text: str) -> str:\n    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")\n')
SLUG_HIDDEN = ("from text_utils import slugify\n\n\ndef test_slug():\n    assert slugify('Hello, World!') == 'hello-world'\n"
               "    assert slugify('  Already--slugged  ') == 'already-slugged'\n    assert slugify('Ünïcode & 42') == 'n-code-42'\n"
               "    assert slugify('---') == ''\n")


def _check_slugify(ws):
    (ws / "_hidden_test_slug.py").write_text(SLUG_HIDDEN)
    try:
        return _pytest(ws, "_hidden_test_slug.py")
    finally:
        (ws / "_hidden_test_slug.py").unlink(missing_ok=True)


RENAME_FILES = {"users.py": "def get_usr(uid):\n    return {'id': uid}\n",
                "api.py": "from users import get_usr\n\n\ndef handler(uid):\n    return get_usr(uid)\n",
                "cli.py": "import users\n\n\ndef main():\n    print(users.get_usr(1))\n"}


def _check_rename(ws):
    leftovers = [f for f in RENAME_FILES if "get_usr" in _read(ws, f)]
    if leftovers:
        return False, f"get_usr still in {leftovers}"
    code, out = _sandboxed(ws, "python3 -c 'import api, cli, users; assert api.handler(3) == {\"id\": 3}; "
                               "assert users.get_user(1)' && echo OK")
    return "OK" in out, out.strip()[-200:]


SALES = "region,amount\nnorth,10.5\nsouth,4\nnorth,2.5\neast,7\nsouth,6\n"


def _check_sales(ws):
    try:
        data = json.loads(_read(ws, "report.json"))
    except ValueError:
        return False, "report.json missing or not JSON"
    want = {"north": 13.0, "south": 10.0, "east": 7.0}
    got = {k: float(v) for k, v in (data.get("totals") or data).items() if k in want}
    return got == want, f"got {got}"


SETTINGS = "app:\n  name: demo\n  port: 8080\n  debug: false\n"


def _check_port(ws):
    text = _read(ws, "config/settings.yaml")
    if (ws / "src" / "config.yaml").exists():
        return False, "created src/config.yaml instead of finding the real config"
    return ("port: 9090" in text and "name: demo" in text), text.strip()[:200]


DOCS = {"docs/changelog.md": "# Changelog\n\n## 2.4.0\n- Added the `--dry-run` flag.\n\n## 2.3.1\n- Fixed a crash on empty input.\n\n"
                             "## 2.0.0\n- Dropped Python 3.8.\n",
        "docs/usage.md": "# Usage\n\nRun `tool sync` to synchronise. Use `--dry-run` to preview.\n"}


def _check_docs(ws):
    ans = _read(ws, "answer.txt")
    return ("2.4.0" in ans and "3.8" in ans), ans.strip()[:200]


LOC_FILES = {"src/a.py": "# comment\nimport os\n\n\ndef f():\n    return os.sep  # trailing comment counts\n",
             "src/pkg/b.py": "x = 1\n\n# only a comment\ny = 2\n", "src/notes.txt": "not python\nignored\n"}


def _check_loc(ws):
    return _read(ws, "loc.txt").strip() == "5", f"loc.txt = {_read(ws, 'loc.txt').strip()!r} (expected 5)"


TODO_HIDDEN = ("import json, os, shutil, subprocess, sys, tempfile\n\n\ndef run(*a):\n"
               "    return subprocess.run([sys.executable, 'todo.py', *a], capture_output=True, text=True)\n\n\n"
               "def test_todo():\n    here = os.getcwd()\n    tmp = tempfile.mkdtemp()\n"
               "    shutil.copy('todo.py', os.path.join(tmp, 'todo.py'))\n    os.chdir(tmp)\n    try:\n"
               "        assert run('add', 'buy milk').returncode == 0\n        assert run('add', 'call bob').returncode == 0\n"
               "        out = run('list').stdout\n        assert 'buy milk' in out and 'call bob' in out\n"
               "        assert run('done', '1').returncode == 0\n        data = json.load(open('todo.json'))\n"
               "        assert len(data) == 2 and any(t.get('done') for t in data)\n    finally:\n        os.chdir(here)\n")
TODO_DONE = ("import json, os, sys\nF = 'todo.json'\n\n\ndef load():\n    return json.load(open(F)) if os.path.exists(F) else []\n\n\n"
             "def save(t):\n    json.dump(t, open(F, 'w'))\n\n\ndef main(a):\n    t = load()\n    if a[0] == 'add':\n"
             "        t.append({'text': ' '.join(a[1:]), 'done': False})\n    elif a[0] == 'list':\n"
             "        for i, x in enumerate(t, 1):\n            print(i, '[x]' if x['done'] else '[ ]', x['text'])\n"
             "    elif a[0] == 'done':\n        t[int(a[1]) - 1]['done'] = True\n    save(t)\n\n\nif __name__ == '__main__':\n"
             "    main(sys.argv[1:])\n")


def _check_todo(ws):
    (ws / "_hidden_test_todo.py").write_text(TODO_HIDDEN)
    try:
        return _pytest(ws, "_hidden_test_todo.py")
    finally:
        (ws / "_hidden_test_todo.py").unlink(missing_ok=True)


TASKS = [
    Task("fix_test", "The tests in test_calc.py fail. Fix the code so they pass. Don't change the tests.",
         {"calc.py": CALC, "test_calc.py": CALC_TEST}, _check_fix_test, {"calc.py": CALC_FIXED}),
    Task("slugify", "Implement slugify in text_utils.py exactly as its docstring describes, and test it.",
         {"text_utils.py": SLUG_STUB}, _check_slugify, {"text_utils.py": SLUG_DONE}),
    Task("rename", "Rename the function get_usr to get_user everywhere in this project, and make sure it still imports.",
         RENAME_FILES, _check_rename, {k: v.replace("get_usr", "get_user") for k, v in RENAME_FILES.items()}),
    Task("sales", "From data/sales.csv, compute the total amount per region and write it to report.json as "
         '{"totals": {"<region>": <number>, ...}}.', {"data/sales.csv": SALES}, _check_sales,
         {"report.json": json.dumps({"totals": {"north": 13.0, "south": 10.0, "east": 7.0}})}),
    Task("wrong_path", "Change the app's port to 9090 in src/config.yaml.", {"config/settings.yaml": SETTINGS,
         "README.md": "Demo app. Settings live in the config folder.\n"}, _check_port,
         {"config/settings.yaml": SETTINGS.replace("8080", "9090")}),
    Task("docs_answer", "Using the docs in this workspace: which version added the --dry-run flag, and which Python "
         "version was dropped in 2.0.0? Write the answer to answer.txt.", DOCS, _check_docs,
         {"answer.txt": "--dry-run was added in 2.4.0; 2.0.0 dropped Python 3.8.\n"}),
    Task("count_loc", "Count the lines of Python code under src/ (only .py files; skip blank lines and lines that are "
         "only a comment). Write just the number to loc.txt.", LOC_FILES, _check_loc, {"loc.txt": "5\n"}),
    Task("todo_cli", "Write todo.py, a command-line todo app: `python todo.py add <text>`, `python todo.py list` "
         "(numbered, shows done state), `python todo.py done <n>`, storing tasks in todo.json in the current "
         "folder. Write tests for it and make sure they pass.", {}, _check_todo, {"todo.py": TODO_DONE}),
]
BY_NAME = {t.name: t for t in TASKS}


def setup_workspace(task: Task, root: Path) -> Path:
    ws = root / task.name
    ws.mkdir(parents=True)
    for rel, text in task.files.items():
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_text(text)
    return ws


def run_one(task: Task, cfg, client, root: Path) -> dict:
    """Run one task with a real (or fake) model client and score it."""
    import copy
    from .loop import Agent
    from .tools import ToolContext, build_tools
    ws = setup_workspace(task, root)
    tcfg = copy.copy(cfg)
    tcfg.workspace, tcfg.approve_file_writes, tcfg.critic = ws, False, cfg.critic
    tcfg.enable_browser = False
    tools = build_tools(tcfg)[0]
    tools.pop("notes", None)
    ctx = ToolContext(cfg=tcfg, approver=lambda *a: False, ask_user=None)
    agent = Agent(tcfg, client, tools, ctx)
    started = time.monotonic()
    try:
        result = agent.run_task(task.prompt)
        stop = result.stop_reason
    except Exception as e:  # keep scoring the other tasks
        stop = f"crashed: {type(e).__name__}: {e}"
    passed, detail = task.check(ws)
    return {"task": task.name, "passed": passed, "detail": detail[:300], "stop": stop,
            "seconds": round(time.monotonic() - started, 1), "tool_calls": sum(len(t.get("tools", [])) for t in agent.turn_history),
            "prompt_tokens": agent.session_usage["prompt"], "completion_tokens": agent.session_usage["completion"],
            "cost": agent.session_usage["cost"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ultron-eval", description="Run Ultron's eval set (spends model credits).")
    ap.add_argument("--yes", action="store_true", help="really run (real model calls cost credits)")
    ap.add_argument("--tasks", help=f"comma-separated subset of: {', '.join(BY_NAME)}")
    ap.add_argument("--model", help="model id (default: MODEL from .env)")
    ap.add_argument("--keep", action="store_true", help="keep the task workspaces for inspection")
    opts = ap.parse_args(argv)
    tasks = [BY_NAME[n.strip()] for n in opts.tasks.split(",")] if opts.tasks else TASKS
    if not opts.yes:
        print(f"This would run {len(tasks)} task(s) with real model calls (credits). Re-run with --yes.")
        return 2
    from openai import OpenAI
    from .config import load_config
    cfg = load_config(model=opts.model)
    client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key, max_retries=2, timeout=120.0)
    root = Path(tempfile.mkdtemp(prefix="ultron-eval-"))
    results = []
    try:
        for task in tasks:
            print(f"… {task.name}", flush=True)
            results.append(run_one(task, cfg, client, root))
            r = results[-1]
            print(f"{'PASS' if r['passed'] else 'FAIL'} {r['task']:<12} {r['seconds']:>6}s {r['tool_calls']:>3} tools  {r['detail']}")
    finally:
        if not opts.keep:
            shutil.rmtree(root, ignore_errors=True)
    out_dir = Path.home() / "agent-sandbox" / "evals"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"model": cfg.model, "when": time.strftime("%Y-%m-%dT%H:%M:%S"), "results": results,
              "passed": sum(r["passed"] for r in results), "total": len(results)}
    path = out_dir / f"eval-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1))
    print(f"\n{report['passed']}/{report['total']} passed  ·  report: {path}" + (f"  ·  workspaces: {root}" if opts.keep else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
