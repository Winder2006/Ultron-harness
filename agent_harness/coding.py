"""Coding helpers shared by the file tools and the loop: syntax checks on edits, test-suite detection and recognising
test commands.

Syntax checks only PARSE the file (Python compile(), json, tomllib, `node --check`); nothing in it runs.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
import warnings

MAX_CHECK_BYTES = 2_000_000
NODE_CHECK_TIMEOUT = 15
JSONC_NAMES = re.compile(r"(?:^|/)(?:tsconfig[^/]*|jsconfig[^/]*|\.eslintrc|devcontainer|\.vscode/[^/]+)\.json$|\.jsonc$")
CODE_SUFFIXES = (".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".go", ".rs", ".rb", ".java", ".kt", ".c",
                 ".cc", ".cpp", ".h", ".hpp", ".cs", ".php", ".swift", ".scala", ".sh")


def _context(text: str, lineno: int | None, radius: int = 2) -> str:
    if not lineno:
        return ""
    lines = text.splitlines()
    lo, hi = max(1, lineno - radius), min(len(lines), lineno + radius)
    return "\n".join(f"{'>' if n == lineno else ' '}{n:>5}\t{lines[n - 1][:200]}" for n in range(lo, hi + 1))


def _python(rel: str, text: str) -> str:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # SyntaxWarnings (e.g. "\d") must not print to the terminal
            compile(text, rel, "exec", dont_inherit=True)
    except SyntaxError as e:
        where = f"line {e.lineno}" + (f", column {e.offset}" if e.offset else "")
        return f"{where}: {e.msg}\n{_context(text, e.lineno)}"
    except (ValueError, RecursionError, MemoryError, OverflowError):
        return ""  # can't tell (e.g. a NUL byte, absurd nesting): don't block the edit
    return ""


def _json(rel: str, text: str) -> str:
    if JSONC_NAMES.search(rel):
        return ""  # JSON with comments (tsconfig, VS Code settings): not strict JSON
    try:
        json.loads(text)
    except json.JSONDecodeError as e:
        return f"line {e.lineno}, column {e.colno}: {e.msg}\n{_context(text, e.lineno)}"
    except RecursionError:
        return ""
    return ""


def _toml(rel: str, text: str) -> str:
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        m = re.search(r"line (\d+)", str(e))
        return f"{e}\n{_context(text, int(m.group(1)) if m else None)}"
    return ""


def _node_check(text: str, suffix: str) -> str:
    node = shutil.which("node")
    if not node:
        return ""
    with tempfile.TemporaryDirectory(prefix="ultron-syntax-") as d:
        path = os.path.join(d, "check" + suffix)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        try:
            r = subprocess.run([node, "--check", path], capture_output=True, text=True, timeout=NODE_CHECK_TIMEOUT,
                               stdin=subprocess.DEVNULL, env={"PATH": "/usr/bin:/bin"}, cwd=d)
        except (OSError, subprocess.TimeoutExpired):
            return ""
        if r.returncode == 0:
            return ""
        lines = [l for l in (r.stderr or r.stdout).replace(path, "<file>").splitlines()
                 if not l.startswith("    at ") and not l.startswith("Node.js v")]
        return "\n".join(lines).strip()[:800] or "node --check failed"


def _javascript(rel: str, text: str) -> str:
    suffix = os.path.splitext(rel)[1].lower()
    # Node 22 detects ES module syntax in a .js file by itself, so one check covers CommonJS and ESM.
    err = _node_check(text, suffix)
    if err and suffix == ".js" and ("</" in text or "/>" in text):
        return ""  # probably JSX in a .js file: node can't parse it, but that's not an error
    if err:
        m = re.search(r"<file>:(\d+)", err)
        ctx = _context(text, int(m.group(1))) if m else ""
        return err + (f"\n{ctx}" if ctx and ctx not in err else "")
    return ""


CHECKERS = {".py": _python, ".json": _json, ".toml": _toml, ".js": _javascript, ".mjs": _javascript,
            ".cjs": _javascript}


def checkable(rel: str) -> bool:
    return os.path.splitext(rel)[1].lower() in CHECKERS


def syntax_error(rel: str, text: str) -> str:
    """'' if `text` parses as the language its file name says (or that language isn't checked), else the error with
    the lines around it."""
    check = CHECKERS.get(os.path.splitext(rel)[1].lower())
    if check is None or not text.strip() or len(text) > MAX_CHECK_BYTES:
        return ""
    return check(rel, text)


# ---- tests -------------------------------------------------------------------------------------------------------
_SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "env", "__pycache__", "dist", "build", ".tox", ".mypy_cache",
              ".pytest_cache", "target", ".next", "site-packages", ".snapshots"}
_TEST_FILE = re.compile(r"^(?:test_.*\.py|.*_test\.py|.*\.(?:test|spec)\.[cm]?[jt]sx?|.*_test\.go|.*_spec\.rb)$")
_ROOT_MARKERS = ("pyproject.toml", "setup.py", "setup.cfg", "package.json", "Cargo.toml", "go.mod", "Gemfile",
                 "pom.xml", "build.gradle", ".git")
_NPM_DEFAULT_TEST = "no test specified"

TEST_COMMAND = re.compile(
    r"\b(?:py\.?test|unittest|nose2|tox|nox|jest|vitest|mocha|rspec|phpunit|ctest)\b|"
    r"\b(?:npm|yarn|pnpm|bun)\s+(?:run\s+)?test\b|\bnpm\s+t\b|\b(?:node|deno|bun)\s+(?:--\S+\s+)*--?test\b|"
    r"\bdeno\s+test\b|\b(?:go|cargo|mvn|gradlew?|\./gradlew)\s+test\b|\bmake\s+(?:-\S+\s+)*(?:test|check)\b|"
    r"\bpython3?\s+(?:-\S+\s+)*\S*test\S*\.py\b")


def test_counts(output: str) -> tuple[int, int]:
    """(passed, failed) from test runner output: a pytest summary line ("3 failed, 5 passed, 1 error in 0.4s") or
    node --test TAP totals ("# pass 5", "# fail 1", "# cancelled 0"). Errors and cancellations count as failures."""
    text = output or ""
    tap = {k: re.findall(rf"^# {k} (\d+)\s*$", text, re.M) for k in ("pass", "fail", "cancelled")}
    if tap["pass"] or tap["fail"]:
        last = {k: int(v[-1]) if v else 0 for k, v in tap.items()}
        return last["pass"], last["fail"] + last["cancelled"]
    for line in reversed(text.splitlines()):
        if re.search(r"\d+ (?:passed|failed|errors?)\b", line) and not line.lstrip().startswith(("FAILED", "ERROR ")):
            passed = sum(int(x) for x in re.findall(r"(\d+) passed", line))
            failed = sum(int(x) for x in re.findall(r"(\d+) (?:failed|errors?)\b", line))
            return passed, failed
    return 0, 0


def is_test_command(command: str) -> bool:
    return bool(TEST_COMMAND.search(command or ""))


def is_code_file(rel: str) -> bool:
    return rel.lower().endswith(CODE_SUFFIXES)


def project_root(workspace: str, rel: str) -> str:
    """The nearest folder above `rel` with a project marker (pyproject.toml, package.json, .git, ...), else the
    workspace. Returned workspace-relative ('' for the workspace itself)."""
    parts = rel.replace("\\", "/").split("/")[:-1]
    while parts:
        here = os.path.join(workspace, *parts)
        if any(os.path.exists(os.path.join(here, m)) for m in _ROOT_MARKERS):
            return "/".join(parts)
        parts.pop()
    return ""


def find_tests(workspace: str, root: str = "", limit: int = 4000) -> list[str]:
    """Test files (and an npm test script) under workspace/root, workspace-relative, at most a few. Bounded walk
    that never follows symlinks."""
    base = os.path.join(workspace, root) if root else workspace
    found: list[str] = []
    pkg = os.path.join(base, "package.json")
    try:
        if os.path.isfile(pkg) and not os.path.islink(pkg):
            with open(pkg, encoding="utf-8") as f:
                script = (json.load(f).get("scripts") or {}).get("test") or ""
            if script and _NPM_DEFAULT_TEST not in script:
                found.append(f"{root + '/' if root else ''}package.json (npm test: {script[:80]})")
    except (OSError, ValueError, AttributeError):
        pass
    seen = 0
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS and not d.startswith(".")]
        for name in filenames:
            seen += 1
            if _TEST_FILE.match(name):
                found.append(os.path.relpath(os.path.join(dirpath, name), workspace).replace(os.sep, "/"))
                if len(found) >= 5:
                    return found
        if seen > limit:
            break
    return found


def suggest_test_command(tests: list[str]) -> str:
    if any("npm test" in t for t in tests):
        return "npm test"
    if any(t.endswith(".py") for t in tests):
        return "python3 -m pytest -q"
    if any(t.endswith("_test.go") for t in tests):
        return "go test ./..."
    if any(re.search(r"\.(?:test|spec)\.[cm]?js$", t) for t in tests):
        return "node --test"
    return "the project's test command"
