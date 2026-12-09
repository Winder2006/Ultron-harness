"""Static check: no blocking call without a bound may be added to the harness unnoticed.

Scans agent_harness/ with the AST for calls that can wait forever (communicate()/wait()/join() with no
timeout, subprocess/httpx/OpenAI without timeout=, raw sockets, long sleeps, reading the terminal, ...).
Each one must either have a timeout or be listed in ALLOWED with the reason it's safe. Browser tools must run
their Playwright work under the browser watchdog (guarded). This is the "never again" net for the bug where an
approved shell command hung the turn: proc.communicate() with no timeout.

The dynamic counterpart is test_liveness.py, and the dispatch/model watchdog (watchdog.py) is the runtime net.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent / "agent_harness"

# (file relative to agent_harness/, enclosing function, rule) -> why it's acceptable
ALLOWED: dict[tuple[str, str, str], str] = {
    ("ui.py", "_ask", "terminal-input"):
        "the approval prompt waits for the human on purpose; the watchdog clock is paused during it",
    ("ui.py", "ask_user", "terminal-input"):
        "a question or browser hand-off waits for the human on purpose; the watchdog clock is paused during it",
    ("__main__.py", "main", "terminal-input"):
        "the interactive prompt (you ›) and `-p -` reading the task from stdin: waiting for the user is the point",
    ("egress.py", "start", "raw-socket"):
        "the browser egress proxy's listening socket: accept() runs on its own daemon thread (never the turn's), "
        "close() shuts it down; every client/upstream socket has HEAD_TIMEOUT_S / CONNECT_TIMEOUT_S / idle timeouts "
        "(test_egress.py)",
    ("labapp.py", "<module>", "wait-no-timeout"):
        "only when the practice lab app is started by hand (python -m agent_harness.labapp); Ctrl+C ends it",
    ("runner_forward.py", "main", "raw-socket"):
        "runs INSIDE the network runner's sandbox, never in the harness; the sandbox is killed with the run "
        "(timeout, Ctrl+C, watchdog)",
    ("tools/shell.py", "_run", "popen"):
        "the one place commands are spawned; bounded by the deadline loop and OUTPUT_GRACE, tested in test_shell.py",
    ("tools/jobs.py", "__init__", "popen"):
        "background jobs (run_shell background=true): output goes to a log file, never a pipe the turn waits on; a "
        "watcher thread kills each job after MAX_JOB_SECONDS or MAX_LOG_BYTES, and all are killed at exit "
        "(test_coding.py)",
}

SUBPROCESS_BLOCKING = {"run", "call", "check_call", "check_output"}
HTTPX_BLOCKING = {"get", "post", "put", "patch", "delete", "head", "request", "stream", "Client"}
MAX_SLEEP_S = 2


def _kw(call: ast.Call, name: str) -> bool:
    return any(k.arg == name for k in call.keywords)


def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _rules(call: ast.Call) -> list[str]:
    """The no-hang rules this call breaks."""
    f = call.func
    name = _dotted(f)
    attr = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
    no_args = not call.args and not call.keywords
    broken = []
    if attr == "communicate" and not _kw(call, "timeout"):
        broken.append("communicate-no-timeout")
    if attr == "wait" and no_args:
        broken.append("wait-no-timeout")
    if attr == "join" and no_args:
        broken.append("join-no-timeout")
    if attr == "acquire" and not call.args and not _kw(call, "timeout") and not _kw(call, "blocking"):
        broken.append("acquire-no-timeout")
    if name.startswith("subprocess.") and attr in SUBPROCESS_BLOCKING and not _kw(call, "timeout"):
        broken.append("subprocess-no-timeout")
    if name in ("subprocess.Popen", "Popen"):
        broken.append("popen")
    if name.startswith("httpx.") and attr in HTTPX_BLOCKING and not _kw(call, "timeout"):
        broken.append("httpx-no-timeout")
    if attr in ("OpenAI", "AsyncOpenAI") and not _kw(call, "timeout"):
        broken.append("openai-no-timeout")
    if attr == "urlopen" and not _kw(call, "timeout"):
        broken.append("urlopen-no-timeout")
    if name == "socket.create_connection" and not _kw(call, "timeout") and len(call.args) < 2:
        broken.append("socket-no-timeout")
    if name == "socket.socket":
        broken.append("raw-socket")
    if name == "time.sleep":
        arg = call.args[0] if call.args else None
        if not (isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)) and arg.value <= MAX_SLEEP_S):
            broken.append("long-sleep")
    if name == "input" or attr == "input" or name in ("sys.stdin.read", "sys.stdin.readline"):
        broken.append("terminal-input")
    return broken


def _scan() -> list[tuple[str, str, str, int, str]]:
    """(file, function, rule, line, source) for every rule-breaking call."""
    found = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)

        def visit(node, func):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func = node.name
            if isinstance(node, ast.Call):
                for rule in _rules(node):
                    found.append((rel, func, rule, node.lineno, ast.get_source_segment(src, node) or ""))
            for child in ast.iter_child_nodes(node):
                visit(child, func)

        visit(tree, "<module>")
    return found


def test_no_unbounded_blocking_calls():
    bad = [f"{rel}:{line} in {func}(): {rule}: {code[:100]}"
           for rel, func, rule, line, code in _scan() if (rel, func, rule) not in ALLOWED]
    assert not bad, ("Calls that can block forever (add a timeout, or list them in ALLOWED with a reason):\n  "
                     + "\n  ".join(bad))


def test_allowlist_has_no_stale_entries():
    used = {(rel, func, rule) for rel, func, rule, _, _ in _scan()}
    stale = [k for k in ALLOWED if k not in used]
    assert not stale, f"ALLOWED entries that no longer match anything (remove them): {stale}"


def _tool_functions(tree: ast.Module) -> dict[str, str]:
    """Tool name -> name of the module-level function passed to Tool(...) (or webintel's _t(..., func))."""
    out = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        maker = _dotted(node.func)
        if maker == "Tool" and len(node.args) >= 4:
            name, func = node.args[0], node.args[3]
        elif maker == "_t" and len(node.args) == 5:
            name, func = node.args[0], node.args[4]
        else:
            continue
        if isinstance(name, ast.Constant) and isinstance(func, ast.Name):
            out[name.value] = func.id
    return out


BROWSER_TOOLS_WITHOUT_PAGE_WORK = {"browser_close"}  # only calls close(), which has its own watchdog


@pytest.mark.parametrize("module", ["tools/browser.py", "tools/webintel.py", "tools/devtools.py", "tools/interact.py",
                                    "tools/appstate.py", "tools/login.py"])
def test_browser_tools_run_under_the_browser_watchdog(module):
    tree = ast.parse((ROOT / module).read_text(encoding="utf-8"))
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    tools = _tool_functions(tree)
    assert tools, f"no Tool(...) definitions found in {module}"
    unguarded = []
    for tool_name, func_name in tools.items():
        if tool_name in BROWSER_TOOLS_WITHOUT_PAGE_WORK:
            continue
        calls = {_dotted(c.func).rsplit(".", 1)[-1] for c in ast.walk(funcs[func_name]) if isinstance(c, ast.Call)}
        if not calls & {"guarded", "_guarded"}:
            unguarded.append(tool_name)
    assert not unguarded, f"browser tools whose page work isn't under the watchdog (guarded): {unguarded}"


def test_the_scanner_catches_the_original_bug():
    """The rules must flag the exact code that caused the hang, and other classic forms."""
    samples = {
        "out, _ = proc.communicate()": "communicate-no-timeout",
        "proc.wait()": "wait-no-timeout",
        "t.join()": "join-no-timeout",
        "subprocess.run(['git', 'status'])": "subprocess-no-timeout",
        "httpx.get(url)": "httpx-no-timeout",
        "OpenAI(base_url=u, api_key=k)": "openai-no-timeout",
        "time.sleep(30)": "long-sleep",
        "lock.acquire()": "acquire-no-timeout",
    }
    def first_call(code: str) -> ast.Call:
        return next(n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call))

    for code, rule in samples.items():
        assert rule in _rules(first_call(code)), code
    for ok in ("proc.communicate(timeout=5)", "proc.wait(timeout=2)", "', '.join(x)", "time.sleep(0.25)",
               "subprocess.run(['ls'], timeout=30)", "httpx.get(u, timeout=5.0)"):
        assert _rules(first_call(ok)) == [], ok
