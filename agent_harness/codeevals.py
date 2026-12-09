"""Coding eval: realistic multi-file tasks scored by HIDDEN tests that the model never sees.

Measure first, then tune: this is how the coding-harness changes are judged. Each task is one file in
agent_harness/codetasks/ (*.task) holding the starting repository, the request, the hidden tests and a reference
solution. tests/test_codeevals.py proves every task is well-formed: its hidden tests fail on the starting repository
and pass on the reference solution, and the repository's own tests pass there too.

Splits: "dev" tasks to look at while improving the harness, and "holdout" tasks that check an improvement
generalises. Don't tune the harness on the holdout tasks.

Levels: "basic" (12 dev + 3 holdout; the first baseline passed all of them) and "hard" (8 dev + 3 holdout: bigger
packages, specs in docs or docstrings with rules the bug report doesn't mention, several causes behind one symptom,
backward compatibility, performance limits, async edge cases). A task without a `level:` header is basic.

Run (real model calls spend credits; nothing runs without --yes):
    .venv/bin/python -m agent_harness.codeevals --yes                       # dev tasks, MODEL from .env, code mode
    .venv/bin/python -m agent_harness.codeevals --yes --level hard --runs 3
    .venv/bin/python -m agent_harness.codeevals --yes --split holdout --runs 3
    .venv/bin/python -m agent_harness.codeevals --yes --tasks py_pagination,js_lru --attempts 3 --models a,b

Scoring: the final workspace is copied, the hidden tests are added, and they run in the bubblewrap sandbox (no
network; the harness venv read-only for pytest). pytest ignores conftest files and pytest settings in the repository
(--noconftest, -c /dev/null) and runs with -I, so the model's files can't change how it is graded. A task passes
when every hidden test passes and the files the task protects are unchanged. Reports go to
~/agent-sandbox/evals/code-eval-<time>.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from . import coding

TASK_DIR = Path(__file__).with_name("codetasks")
HIDDEN_TIMEOUT = 300
SECTION = re.compile(r"^==== (prompt|file|hidden|solution)(?: (\S+))?\s*$")


@dataclass
class CodeTask:
    name: str
    split: str
    lang: str
    kind: str
    prompt: str
    files: dict[str, str]
    hidden: dict[str, str]
    solution: dict[str, str]
    protect: tuple[str, ...] = ()
    level: str = "basic"


LEVELS = ("basic", "hard")


def parse_task(text: str, source: str = "") -> CodeTask:
    """The .task format: `key: value` header lines, then sections that start with `==== <kind> [path]` and run
    until the next section line: prompt, file <path> (starting repo), hidden <path> (hidden tests), solution <path>.
    Headers: name, split (dev/holdout), lang (python/js), kind, and optionally protect (comma-separated paths that
    must stay unchanged) and level (basic/hard, default basic)."""
    header: dict[str, str] = {}
    sections: list[tuple[str, str, list[str]]] = []
    for line in text.splitlines():
        m = SECTION.match(line)
        if m:
            sections.append((m.group(1), m.group(2) or "", []))
        elif sections:
            sections[-1][2].append(line)
        elif line.strip():
            key, _, value = line.partition(":")
            header[key.strip()] = value.strip()
    files, hidden, solution, prompt = {}, {}, {}, ""
    for kind, path, lines in sections:
        body = "\n".join(lines) + ("\n" if lines else "")
        if kind == "prompt":
            prompt = body.strip()
        else:
            if not path:
                raise ValueError(f"{source}: '==== {kind}' needs a path")
            {"file": files, "hidden": hidden, "solution": solution}[kind][path] = body
    missing = [k for k in ("name", "split", "lang", "kind") if not header.get(k)]
    if missing or not prompt or not hidden or not solution:
        raise ValueError(f"{source}: needs name/split/lang/kind headers, a prompt, hidden tests and a solution "
                         f"(missing headers: {missing})")
    if header["split"] not in ("dev", "holdout") or header["lang"] not in ("python", "js"):
        raise ValueError(f"{source}: split must be dev or holdout and lang python or js")
    level = header.get("level", "basic")
    if level not in LEVELS:
        raise ValueError(f"{source}: level must be one of {', '.join(LEVELS)}")
    protect = tuple(p.strip() for p in header.get("protect", "").split(",") if p.strip())
    return CodeTask(header["name"], header["split"], header["lang"], header["kind"], prompt, files, hidden, solution,
                    protect, level)


def load_tasks(split: str = "all", level: str = "all") -> list[CodeTask]:
    tasks = [parse_task(p.read_text(encoding="utf-8"), p.name) for p in sorted(TASK_DIR.glob("*.task"))]
    return [t for t in tasks if (split == "all" or t.split == split) and (level == "all" or t.level == level)]


def write_files(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def setup_workspace(task: CodeTask, root: Path) -> Path:
    ws = root / task.name
    ws.mkdir(parents=True)
    write_files(ws, task.files)
    return ws


def apply_solution(task: CodeTask, ws: Path) -> None:
    write_files(ws, task.solution)


def hidden_command(task: CodeTask) -> str:
    files = " ".join(sorted(task.hidden))
    if task.lang == "python":
        return f"python3 -I -m pytest -q -p no:cacheprovider --noconftest -c /dev/null --rootdir=. {files}"
    return f"node --test --test-reporter=tap {files}"


def run_sandboxed(ws: Path, command: str, timeout: int = HIDDEN_TIMEOUT) -> tuple[int, str]:
    from .tools.shell import _run, bwrap_argv, sandbox_works, toolchain_args
    ok, why = sandbox_works(str(ws))
    if not ok:
        return 99, f"sandbox unavailable: {why}"
    text, code, timed_out, _ = _run(bwrap_argv(str(ws), command, toolchain_args()), str(ws), {"PATH": "/usr/bin:/bin"},
                                    timeout, 200_000)
    return (124 if timed_out else code), text


def score(task: CodeTask, ws: Path) -> dict:
    """Run the hidden tests against a copy of the workspace."""
    changed = [p for p in task.protect if not (ws / p).is_file()
               or (ws / p).read_text(encoding="utf-8", errors="replace") != task.files.get(p)]
    with tempfile.TemporaryDirectory(prefix="ultron-score-") as d:
        target = Path(d) / "repo"
        shutil.copytree(ws, target, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        write_files(target, task.hidden)
        code, out = run_sandboxed(target, hidden_command(task))
    passed, failed = coding.test_counts(out)
    if code != 0 and failed == 0:
        failed = 1  # the run broke without naming failures (import error, crash, timeout)
    ok = code == 0 and failed == 0 and passed > 0 and not changed
    tail = "\n".join(out.strip().splitlines()[-12:])
    detail = (f"changed protected files: {', '.join(changed)}; " if changed else "") + \
        f"{passed} passed, {failed} failed" + ("" if ok else f"\n{tail[-1500:]}")
    return {"passed": ok, "tests_passed": passed, "tests_failed": failed, "protected_changed": changed,
            "detail": detail}


def _ran_tests(turn_history: list) -> bool:
    for turn in turn_history:
        for t in turn.get("tools", []):
            if t.get("name") == "run_shell":
                try:
                    command = json.loads(t.get("arguments") or "{}").get("command", "")
                except (ValueError, AttributeError):
                    command = ""
                if coding.is_test_command(command):
                    return True
    return False


def run_one(task: CodeTask, cfg, client, root: Path, attempts: int = 1, mode: str = "code", run: int = 1) -> dict:
    """Run one task with a model client (real, or FakeClient in tests) and score it with the hidden tests."""
    from .loop import Agent
    from .snapshots import Snapshots
    from .tools import ToolContext, build_tools
    ws = setup_workspace(task, root / f"run{run}")
    tcfg = copy.copy(cfg)
    tcfg.workspace, tcfg.approve_file_writes, tcfg.enable_browser = ws, False, False
    tcfg.mode, tcfg.approval_mode = mode, "ask"   # ask mode with nobody to ask: sandbox=false commands are denied
    tcfg.agents_file, tcfg.notes_file = None, None  # the user's own instructions and notes stay out of the eval
    started = time.monotonic()
    row = {"task": task.name, "split": task.split, "level": task.level, "lang": task.lang, "kind": task.kind,
           "run": run, "model": tcfg.model, "attempts": attempts}
    if attempts > 1:
        from .attempts import best_of_n, cleanup
        try:
            outcome = best_of_n(task.prompt, tcfg, client, attempts)
        except Exception as e:
            outcome = {"winner": None, "attempts": [], "usage": {}, "summary": f"crashed: {type(e).__name__}: {e}"}
        # How good the selection was: would the hidden tests have passed for each attempt?
        oracle = {}
        for index, d in (outcome.get("dirs") or {}).items():
            oracle[index] = score(task, Path(d))["passed"]
        if outcome.get("work"):
            cleanup(outcome)
        usage = outcome.get("usage") or {}
        row.update(stop=outcome.get("summary"), winner=outcome.get("winner"), attempt_rows=outcome.get("attempts"),
                   oracle_passed=oracle, tool_calls=sum(r["tool_calls"] for r in outcome.get("attempts") or []),
                   prompt_tokens=usage.get("prompt_tokens", 0), completion_tokens=usage.get("completion_tokens", 0),
                   cost=usage.get("cost", 0), ran_tests=None)
    else:
        snaps = Snapshots(ws, root / f"run{run}-snapshots")
        snaps.init()
        tools = build_tools(tcfg)[0]
        tools.pop("notes", None)
        ctx = ToolContext(cfg=tcfg, approver=lambda *a: False, ask_user=None, snapshots=snaps)
        agent = Agent(tcfg, client, tools, ctx)
        try:
            stop = agent.run_task(task.prompt).stop_reason
        except Exception as e:  # keep scoring the other tasks
            stop = f"crashed: {type(e).__name__}: {e}"
        row.update(stop=stop, tool_calls=sum(len(t.get("tools", [])) for t in agent.turn_history),
                   prompt_tokens=agent.session_usage["prompt"], completion_tokens=agent.session_usage["completion"],
                   cost=agent.session_usage["cost"], ran_tests=_ran_tests(agent.turn_history))
    result = score(task, ws)
    row.update(result, seconds=round(time.monotonic() - started, 1))
    return row


def summarize(rows: list[dict]) -> dict:
    out: dict = {}
    for model in sorted({r["model"] for r in rows}):
        mine = [r for r in rows if r["model"] == model]
        groups = {s: [r for r in mine if r["split"] == s] for s in ("dev", "holdout")}
        groups.update({lv: [r for r in mine if r.get("level", "basic") == lv] for lv in LEVELS})
        out[model] = {
            "pass_rate": round(sum(r["passed"] for r in mine) / len(mine), 3),
            **{f"{g}_pass_rate": round(sum(r["passed"] for r in rs) / len(rs), 3) for g, rs in groups.items() if rs},
            "hidden_tests_passed": sum(r["tests_passed"] for r in mine),
            "hidden_tests_failed": sum(r["tests_failed"] for r in mine),
            "ran_tests_rate": round(sum(1 for r in mine if r.get("ran_tests")) / len(mine), 3),
            "mean_tool_calls": round(sum(r["tool_calls"] for r in mine) / len(mine), 1),
            "prompt_tokens": sum(r["prompt_tokens"] for r in mine),
            "completion_tokens": sum(r["completion_tokens"] for r in mine),
            "cost": round(sum(r["cost"] or 0 for r in mine), 4),
            "seconds": round(sum(r["seconds"] for r in mine), 1),
            "per_task": {t: f"{sum(r['passed'] for r in mine if r['task'] == t)}/"
                            f"{sum(1 for r in mine if r['task'] == t)}" for t in sorted({r['task'] for r in mine})},
        }
    return out


def report_dir() -> Path:
    from .config import SANDBOX_DIR
    return SANDBOX_DIR / "evals"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ultron-codeeval", description="Run Ultron's coding eval (spends credits).")
    ap.add_argument("--yes", action="store_true", help="really run (real model calls cost credits)")
    ap.add_argument("--split", choices=("dev", "holdout", "all"), default="dev")
    ap.add_argument("--level", choices=(*LEVELS, "all"), default="all", help="task level (default: all)")
    ap.add_argument("--tasks", help="comma-separated task names (default: every task in the split and level)")
    ap.add_argument("--runs", type=int, default=1, help="runs per task (pass rates are averaged)")
    ap.add_argument("--attempts", type=int, default=1, help="best-of-N attempts per run (Phase 3)")
    ap.add_argument("--models", help="comma-separated model ids (default: MODEL from .env)")
    ap.add_argument("--mode", choices=("code", "general"), default="code")
    ap.add_argument("--keep", action="store_true", help="keep the task workspaces for inspection")
    opts = ap.parse_args(argv)
    tasks = load_tasks("all", "all") if opts.tasks else load_tasks(opts.split, opts.level)
    if opts.tasks:
        names = [n.strip() for n in opts.tasks.split(",") if n.strip()]
        unknown = sorted(set(names) - {t.name for t in tasks})
        if unknown:
            print(f"unknown task(s): {', '.join(unknown)}. Known: {', '.join(t.name for t in tasks)}")
            return 2
        tasks = [t for t in tasks if t.name in names]
    from .config import load_config
    cfg = load_config(require_key=opts.yes)
    models = [m.strip() for m in (opts.models or cfg.model or "").split(",") if m.strip()]
    runs, attempts = max(1, opts.runs), max(1, opts.attempts)
    total = len(tasks) * runs * len(models) * attempts
    if not opts.yes:
        print(f"This would run {len(tasks)} task(s) x {runs} run(s) x {len(models)} model(s) x {attempts} attempt(s) "
              f"= {total} agent run(s) with real model calls (credits), in {opts.mode} mode. Re-run with --yes.")
        return 2
    if not models:
        print("No model: set MODEL in .env or pass --models.")
        return 2
    from openai import OpenAI
    client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key, max_retries=2, timeout=120.0)
    root = Path(tempfile.mkdtemp(prefix="ultron-codeeval-"))
    rows: list[dict] = []
    try:
        for model in models:
            mcfg = copy.copy(cfg)
            mcfg.model = model
            for task in tasks:
                for run in range(1, runs + 1):
                    print(f"… {model} · {task.name} · run {run}", flush=True)
                    row = run_one(task, mcfg, client, root / model.replace("/", "_") / task.name, attempts,
                                  opts.mode, run)
                    rows.append(row)
                    print(f"{'PASS' if row['passed'] else 'FAIL'} {task.name:<20} {row['seconds']:>7}s "
                          f"{row['tool_calls']:>4} tools  {row['detail'].splitlines()[0]}", flush=True)
    finally:
        if not opts.keep:
            shutil.rmtree(root, ignore_errors=True)
    out = report_dir()
    out.mkdir(parents=True, exist_ok=True)
    report = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "split": opts.split, "level": opts.level,
              "mode": opts.mode, "runs": runs, "attempts": attempts, "max_iterations": cfg.max_iterations,
              "summary": summarize(rows), "results": rows}
    path = out / f"code-eval-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1, default=str))
    for model, s in report["summary"].items():
        levels = "".join(f", {lv} {s[f'{lv}_pass_rate']:.0%}" for lv in LEVELS if f"{lv}_pass_rate" in s)
        print(f"\n{model}: {s['pass_rate']:.0%} passed{levels} "
              f"({', '.join(f'{k} {v}' for k, v in s['per_task'].items())}); "
              f"{s['mean_tool_calls']} tool calls per run; cost {s['cost']}")
    print(f"report: {path}" + (f"  ·  workspaces: {root}" if opts.keep else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
