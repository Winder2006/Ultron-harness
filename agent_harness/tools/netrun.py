"""run_network: network commands (curl, wget, python3...) in an isolated sandbox, limited to the assessment scope.

The command runs in the same bubblewrap sandbox as run_shell (its own empty network namespace, only the workspace
visible, no harness files or keys, clean environment). Its ONLY way out is a forwarder inside the sandbox
(runner_forward.py) relaying to a Unix socket where a per-run egress proxy (egress.py) checks every connection:

  - the assessment scope must be active; each destination must be a listed TARGET (resources and lookups are not
    for testing), checked by host and port for HTTPS tunnels and by full URL for plain http,
  - the private-address guard, then a connection to the vetted IP only,
  - a per-run request limit and concurrency limit, on top of the scope's whole-assessment budget,
  - a wall-clock timeout; Ctrl+C or the watchdog kills the whole sandbox.

HTTP(S)_PROXY is set for the command. Tools that ignore it have no route anywhere (no interfaces, no DNS), so the
runner fails closed. HTTPS is not decrypted: inside a tunnel the proxy counts the connection, not each request.
Runs without asking (that is the point: no full-access shell needed); it's shown on screen and logged.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from .. import scope
from ..egress import EgressProxy, RunCA
from ..netguard import BlockedURLError, check_url
from .base import Tool, ToolContext, ToolError, wrap_untrusted
from .shell import _run, bwrap_argv

RUNNER_PORT = 3128
DEFAULT_MAX_REQUESTS, MAX_MAX_REQUESTS = 100, 10_000
DEFAULT_CONCURRENCY, MAX_CONCURRENCY = 8, 32
MAX_TIMEOUT = 600
FORWARDER = Path(__file__).resolve().parent.parent / "runner_forward.py"
WRAPPERS = Path(__file__).resolve().parent.parent / "runner_tools"
FFUF_RATE = 50            # requests per second the ffuf wrapper allows


CREDENTIAL_DENIAL_LIMIT = 3   # after this many refused logins, commands that look like logins are refused up front
# Early warning only (INCOMPLETE: a command can be written many ways); the enforcement is the per-request policy.
_LOOP = re.compile(r"\b(for|while|until|xargs|parallel|seq)\b")
_SECRET_FIELD = re.compile(r"(pass(word|wd)?|pwd|secret|credential)s?\s*[=:\"']", re.IGNORECASE)
_FUZZED_SECRET = re.compile(r"(pass(word|wd)?|pwd)\w*\s*[=:]\s*[\"']?\s*FUZZ", re.IGNORECASE)


def looks_like_credential_guessing(command: str) -> bool:
    """A heuristic early warning: a loop that sends a password-like field, or ffuf with FUZZ in one."""
    return bool(_FUZZED_SECRET.search(command) or (_LOOP.search(command) and _SECRET_FIELD.search(command)))


def verification_reserve(max_requests: int) -> int:
    """Requests at the end of the assessment budget that the runner may not use, so leads it finds can still be
    verified with the assessment tool (seen in a paid eval: ffuf found the issue, then the budget ran out)."""
    return max(10, max_requests // 10) if max_requests else 0
# Reviewed, pinned extra tools (TOOLS_DIR; see its MANIFEST.txt and SECURITY_REVIEW.md). A file whose hash doesn't
# match is NOT offered: updating a tool or template is a reviewed change to these pins.
PINNED_TOOLS = {"bin/ffuf": "4b52c335d166cfb9a7ed0f1d8c5626f00d0c8510c3aeb4097bd60acba94ea52f"}
PINNED_WORDLISTS = {"wordlists/common.txt": "47fb86ca6fb3f97e5491161581900d6d99851fb16764eacddf16aa85617c956a"}
_HASHES: dict = {}


def _sha256(path: Path) -> str:
    import hashlib
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _HASHES:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _HASHES[key] = h.hexdigest()
    return _HASHES[key]


def pinned_tool_binds(tools_dir, bin_dir: str | None = None) -> tuple[list[str], list[str], list[str]]:
    """(bubblewrap args, available tools/wordlists, problems) for the pinned extras in tools_dir. Wrappers are
    written executable into bin_dir (the run's private folder), which is bound at /opt/ultron/bin."""
    extra, available, problems = [], [], []
    if not tools_dir:
        return extra, available, problems
    base = Path(tools_dir)
    for rel, digest in {**PINNED_TOOLS, **PINNED_WORDLISTS}.items():
        path = base / rel
        name = path.name
        if not path.is_file() or path.is_symlink():
            continue  # not installed: simply not offered
        if _sha256(path) != digest:
            problems.append(f"{name} not offered: its hash doesn't match the reviewed pin (reinstall or re-review it)")
            continue
        if rel in PINNED_TOOLS:
            extra += ["--ro-bind", str(path), f"/opt/ultron/tools/{name}"]
            wrapper = WRAPPERS / name
            if wrapper.is_file() and bin_dir:
                os.makedirs(bin_dir, mode=0o700, exist_ok=True)
                dest = os.path.join(bin_dir, name)
                with open(dest, "w", encoding="utf-8") as f:
                    f.write(wrapper.read_text(encoding="utf-8"))
                os.chmod(dest, 0o755)
        else:
            extra += ["--ro-bind", str(path), f"/opt/wordlists/{name}"]
        available.append(name if rel in PINNED_TOOLS else f"/opt/wordlists/{name}")
    if bin_dir and os.path.isdir(bin_dir):
        extra += ["--ro-bind", bin_dir, "/opt/ultron/bin"]
    return extra, available, problems
SCRIPT = """python3 /opt/ultron/forward.py /run/egress/proxy.sock %d /tmp/.egress-ready >/dev/null 2>&1 &
__fwd=$!
trap 'kill $__fwd 2>/dev/null' EXIT
for __i in $(seq 1 100); do [ -e /tmp/.egress-ready ] && break; sleep 0.05; done
eval "$ULTRON_CMD"
""" % RUNNER_PORT


def _clamp(value, default: int, lo: int, hi: int, name: str) -> int:
    if value is None:
        return default
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ToolError(f"{name} must be a whole number")
    return max(lo, min(n, hi))


class RunEgress:
    """The checks for one run, plus what happened (for the report)."""

    def __init__(self, max_requests: int, discovery: bool = True, intercept: bool = False):
        self.max_requests = max_requests
        self.discovery = discovery      # a run without hypothesis= spends the discovery share
        self.intercept = intercept      # HTTPS is terminated per request (CONNECT is only an origin check)
        self.used = 0
        self.allowed: Counter = Counter()
        self.refused: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def check_request(self, method: str, url: str) -> tuple[bool, str]:
        """Per-request policy (plain http, and each decrypted HTTPS request): credential submissions."""
        try:
            active = scope.active()
            if active is not None:
                active.check_credential(method, url)
        except scope.ScopeError as e:
            return False, str(e)
        return True, ""

    def vet(self, url: str, tunnel: bool) -> tuple[bool, str, str | None]:
        if tunnel and self.intercept:
            # Only the origin here: every request inside is decrypted and checked (and counted) on its own.
            try:
                scope.enforce(url, "agent", count=False, origin_only=True)
                checked = check_url(url)
            except (scope.ScopeError, BlockedURLError) as e:
                return False, str(e), None
            return True, "", getattr(checked, "ip", None)
        if tunnel and not self.intercept:
            return False, ("HTTPS needs the runner's per-request interception, which is unavailable (openssl); "
                           "the connection was refused"), None
        with self._lock:
            if self.used >= self.max_requests:
                return False, f"this run's request limit is used up ({self.max_requests})", None
        active = scope.active()
        if active is not None and active.max_requests:
            keep = verification_reserve(active.max_requests)
            if active.requests >= active.max_requests - keep:
                return False, (f"the last {keep} requests of the assessment budget are kept for verification with "
                               "the assessment tool; stop discovering and verify your leads"), None
        try:
            if self.discovery and active is not None:
                active.check_discovery(count=False)
            # Targets only (the runner is for testing them); spends the scope budget.
            scope.enforce(url, "agent", count=True)
            checked = check_url(url)
            if self.discovery and active is not None:
                active.check_discovery(count=True)
        except (scope.ScopeError, BlockedURLError) as e:
            return False, str(e), None
        parts = urlsplit(url)
        with self._lock:
            self.used += 1
            self.allowed[f"{parts.scheme}://{parts.netloc}" if not tunnel else f"{parts.hostname}:{parts.port}"] += 1
        return True, "", getattr(checked, "ip", None)

    def blocked(self, target: str, why: str) -> None:
        with self._lock:
            self.refused.append((target, why))

    def report(self) -> str:
        lines = [f"--- Egress (via the scope proxy): {self.used} of {self.max_requests} connection(s)/request(s) "
                 "allowed this run ---"]
        lines += [f"  {n}x {dest}" for dest, n in self.allowed.most_common(20)] or ["  (none)"]
        if self.refused:
            lines.append(f"--- Refused by the harness ({len(self.refused)}) ---")
            lines += [f"  {t[:200]}  <- {w[:300]}" for t, w in self.refused[:20]]
        active = scope.active()
        if active is not None:
            lines.append(f"Assessment budget: {active.usage()}")
        return "\n".join(lines)


def _identity_env(ctx: ToolContext, identity: str) -> tuple[list[str], list[str]]:
    """(bubblewrap --setenv args, secret values) giving the command `identity`'s session cookies for the scope's
    first target as $ULTRON_COOKIE (use: curl -H "Cookie: $ULTRON_COOKIE", ffuf -H "Cookie: $ULTRON_COOKIE")."""
    from ..assessment import AssessmentError, identity_cookies
    active = scope.active()
    if not identity or identity == "anonymous" or active is None or not active.targets:
        return [], []
    rule = active.targets[0]
    url = f"{rule.scheme}://{rule.host}:{rule.port}/" + "/".join(rule.path)
    try:
        headers, secrets = identity_cookies(ctx.cfg, identity, url)
    except AssessmentError as e:
        raise ToolError(str(e))
    if not headers:
        raise ToolError(f"identity {identity!r} has no cookies for {url}")
    if secrets and ctx.log is not None and hasattr(ctx.log, "add_secrets"):
        ctx.log.add_secrets(secrets)
    return ["--setenv", "ULTRON_COOKIE", headers["Cookie"], "--setenv", "ULTRON_IDENTITY", identity], secrets


def execute(ctx: ToolContext, command: str, *, max_requests: int, concurrency: int, timeout: int,
            identity: str = "", label: str = "run_network", discovery: bool = True,
            identities: list | None = None) -> dict:
    """Run `command` in the isolated runner. Returns {text, code, timed_out, held_open, egress, available,
    problems}. Used by run_network and by the assessment tool's discover action."""
    if scope.active() is None:
        raise ToolError(f"{label} needs an active assessment scope (SCOPE.toml, /scope) so its targets and budget "
                        "are defined. Ask the user to set one up.")
    if not ctx.cfg.shell_sandbox:
        raise ToolError("the shell sandbox (bubblewrap) is unavailable, so the isolated network runner can't start")
    cwd = str(ctx.cfg.workspace)
    warnings = [f"Isolated network runner: only scope targets, through the harness proxy; at most {max_requests} "
                f"connection(s)/request(s), {concurrency} at once, {timeout}s."]
    if ctx.display:
        try:
            ctx.display("shell_sandboxed", cwd, command, warnings)
        except Exception:
            pass
    if ctx.log:
        ctx.log.event(label, command=command, max_requests=max_requests, concurrency=concurrency,
                      timeout=timeout, identity=identity or "anonymous", scope=scope.active().name)
    if ctx.snapshots is not None:
        try:
            ctx.snapshots.snapshot(f"{label}: {command[:80]}")
        except Exception as e:
            raise ToolError(f"workspace snapshot failed, so the command was NOT run: {e}")

    identity_args, identity_secrets = _identity_env(ctx, identity)
    for name in identities or []:  # several sessions at once (proofs of concept): ULTRON_COOKIE_<NAME>
        args, secrets = _identity_env(ctx, name)
        if args:  # ["--setenv", "ULTRON_COOKIE", <cookie header>, ...]
            identity_args += ["--setenv", "ULTRON_COOKIE_" + re.sub(r"\W", "_", name).upper(), args[2]]
        identity_secrets += secrets
    sock_dir = tempfile.mkdtemp(prefix="ultron-runner-")
    os.chmod(sock_dir, 0o700)
    # The CA lives in its OWN folder, never mounted into the sandbox (sock_dir is mounted read-write for the
    # proxy socket); only the certificate bundle goes in, read-only. Found by test_the_run_ca_key_never_enters...
    ca_dir = tempfile.mkdtemp(prefix="ultron-runner-ca-")
    os.chmod(ca_dir, 0o700)
    ca, ca_problem = None, ""
    try:
        ca = RunCA(os.path.join(ca_dir, "ca"))
    except (OSError, subprocess.SubprocessError) as e:
        ca_problem = f"HTTPS unavailable in this run: {e}"
    egress = RunEgress(max_requests, discovery=discovery, intercept=ca is not None)
    proxy = EgressProxy(egress.vet, egress.blocked, max_connections=concurrency, check_request=egress.check_request,
                        intercept=ca)
    try:
        proxy.start(unix_path=os.path.join(sock_dir, "proxy.sock"))
        proxy_url = f"http://{proxy.username}:{proxy.password}@127.0.0.1:{RUNNER_PORT}"
        extra = ["--ro-bind", str(FORWARDER), "/opt/ultron/forward.py", "--bind", sock_dir, "/run/egress",
                 "--setenv", "ULTRON_CMD", command]
        if ca is not None:  # only the certificate bundle enters the sandbox, never the CA key
            bundle = ca.bundle()
            extra += ["--ro-bind", bundle, "/opt/ultron/ca-bundle.pem"]
            for name in ("SSL_CERT_FILE", "CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE"):
                extra += ["--setenv", name, "/opt/ultron/ca-bundle.pem"]
        tool_args, available, problems = pinned_tool_binds(getattr(ctx.cfg, "tools_dir", None),
                                                           os.path.join(sock_dir, "bin"))
        extra += identity_args + tool_args + ["--setenv", "PATH", "/opt/ultron/bin:/usr/local/bin:/usr/bin:/bin",
                                              "--setenv", "XDG_CONFIG_HOME", "/tmp/xdg",
                                              "--setenv", "ULTRON_FFUF_THREADS", str(concurrency),
                                              "--setenv", "ULTRON_FFUF_RATE", str(FFUF_RATE),
                                              "--setenv", "ULTRON_FFUF_MAXTIME", str(max(5, timeout - 5))]
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            extra += ["--setenv", name, proxy_url]
        extra += ["--setenv", "NO_PROXY", "", "--setenv", "no_proxy", ""]
        text, code, timed_out, held_open = _run(bwrap_argv(cwd, SCRIPT, extra), cwd, {"PATH": "/usr/bin:/bin"},
                                                timeout, ctx.cfg.shell_output_chars)
    finally:
        proxy.close()
        shutil.rmtree(sock_dir, ignore_errors=True)
        shutil.rmtree(ca_dir, ignore_errors=True)
    text = text.replace(proxy.password, "[runner proxy password]")
    for secret in sorted(identity_secrets, key=len, reverse=True):
        text = text.replace(secret, "[identity cookie hidden]")
    return {"text": text, "code": code, "timed_out": timed_out, "held_open": held_open, "egress": egress,
            "available": available, "problems": problems + ([ca_problem] if ca_problem else [])}


def _preflight(ctx: ToolContext, command: str, hypothesis: str, expect: str) -> bool:
    """Policy checks before a run starts. Returns True for a discovery run (no hypothesis)."""
    active = scope.active()
    if hypothesis:
        if not expect.strip():
            raise ToolError("a run for a hypothesis needs expect: the observable result that would support it "
                            "(e.g. 'bob gets 200 with alice's order')")
        from ..assessment import AssessmentError, Store
        try:
            Store.open(ctx.cfg).hypothesis(hypothesis)
        except AssessmentError as e:
            raise ToolError(f"{e}. Record the hypothesis first (assessment action=hypothesis).")
    elif ctx.confirm_phase:
        raise ToolError("confirmation phase: the remaining steps are reserved for testing and concluding recorded "
                        "hypotheses. Run this for a hypothesis (hypothesis=H.., expect=...) or conclude what you have.")
    if active is not None and not active.credential_guessing:
        hint = active.identity_hint()
        if active.denials["credential"] >= CREDENTIAL_DENIAL_LIMIT and _SECRET_FIELD.search(command):
            raise ToolError(f"refused before running: {active.denials['credential']} credential submissions have "
                            f"already been refused and credential guessing is disabled in this assessment. {hint} "
                            "Replan without logging in, or report that the identities need a browser_handoff.")
        if looks_like_credential_guessing(command):
            active.denials["credential"] += 1
            raise ToolError("refused before running: this command looks like password guessing, and credential "
                            f"guessing is disabled in this assessment. {hint}")
    return not hypothesis


def run_network(args: dict, ctx: ToolContext) -> str:
    command = (args.get("command") or "").strip()
    if not command:
        raise ToolError("command is empty")
    discovery = _preflight(ctx, command, str(args.get("hypothesis") or "").strip(), str(args.get("expect") or ""))
    max_requests = _clamp(args.get("max_requests"), DEFAULT_MAX_REQUESTS, 1, MAX_MAX_REQUESTS, "max_requests")
    concurrency = _clamp(args.get("concurrency"), DEFAULT_CONCURRENCY, 1, MAX_CONCURRENCY, "concurrency")
    timeout = _clamp(args.get("timeout"), ctx.cfg.shell_timeout, 5, MAX_TIMEOUT, "timeout")
    r = execute(ctx, command, max_requests=max_requests, concurrency=concurrency, timeout=timeout,
                identity=str(args.get("identity") or ""), discovery=discovery)
    text, egress = r["text"], r["egress"]
    status = f"exit code {r['code']}" + (f" (killed after {timeout}s timeout)" if r["timed_out"] else "")
    if r["held_open"]:
        status += " [a detached process kept the output open; later output was not captured]"
    status += " [isolated network runner: scope targets only, through the harness proxy]"
    status += f" [{'discovery run' if discovery else 'test run for ' + str(args.get('hypothesis'))}]"
    if r["available"] or r["problems"]:
        status += "\n" + "; ".join((["extra tools: " + ", ".join(r["available"])] if r["available"] else [])
                                   + r["problems"])
    text = _keep_outside_conversation(ctx, command, text)
    body = f"{status}\n{text}\n\n{egress.report()}" if text else f"{status}\n\n{egress.report()}"
    targets = ", ".join(sorted({d for d in egress.allowed})) or "no destinations"
    return wrap_untrusted(f"run_network: {targets}", "run_network", body)


SHOWN_OUTPUT_CHARS = 2500


def _keep_outside_conversation(ctx: ToolContext, command: str, text: str) -> str:
    """During an assessment: feed the discovery inventory from the output, keep the full output in the record as an
    artifact, and return only an excerpt (the conversation is re-sent on every model call)."""
    active = scope.active()
    if active is None or not text:
        return text
    try:
        from ..assessment import Store
        from .assess import note_candidates
        store = Store.open(ctx.cfg)
        if active.targets:
            rule = active.targets[0]
            note_candidates(store, f"{rule.scheme}://{rule.host}:{rule.port}/", text)
        if len(text) <= SHOWN_OUTPUT_CHARS:
            store.save()
            return text
        art = store.add_artifact("run_network output", command, text)
        store.save()
    except Exception:
        return text
    head, tail = text[:1600], text[-700:]
    return (f"{head}\n... [{len(text) - 2300} characters not shown; the full output is {art['id']}: "
            f"assessment_view action=show id={art['id']} (offset to page)] ...\n{tail}")


NETWORK_TOOL = Tool(
    "run_network", "Run a network command (curl, wget, python3 urllib, openssl via proxy...) in an isolated sandbox "
    "that can reach ONLY the assessment scope's targets, through the harness proxy (HTTP_PROXY/HTTPS_PROXY are "
    "set; tools that ignore them can't connect; there is no DNS inside, so let the proxy resolve names). Same "
    "workspace and isolation as the sandboxed shell, no harness files or keys. Needs an active assessment scope. "
    "Each run has a request limit, a concurrency limit and a timeout; every request (HTTPS included: the runner "
    "decrypts it with a per-run CA it trusts) is checked and spends the assessment budget. Logins are credential "
    "submissions: refused unless the scope allows credential guessing; act as a saved identity with identity=<name> "
    "instead. A run without hypothesis= is discovery and uses the discovery share of the budget. Use it for request replay, response comparison and auth tests with curl or Python. "
    "When installed (pinned, reviewed): ffuf for bounded path/parameter discovery (e.g. ffuf -u https://t/admin/FUZZ "
    "-w /opt/wordlists/common.txt -s); it always goes through the scope proxy with the run's thread, rate and time "
    "limits. Raise max_requests and timeout for a wordlist run (common.txt is ~4,750 requests). Discovery hits are "
    "leads: test them with the assessment tool.",
    {"type": "object", "properties": {
        "command": {"type": "string", "description": "The bash command, e.g. curl -si https://target/api/x"},
        "max_requests": {"type": "integer", "description": f"Connections/requests allowed this run (default "
                                                           f"{DEFAULT_MAX_REQUESTS}, max {MAX_MAX_REQUESTS})"},
        "concurrency": {"type": "integer", "description": f"Simultaneous connections (default {DEFAULT_CONCURRENCY}, "
                                                          f"max {MAX_CONCURRENCY})"},
        "timeout": {"type": "integer", "description": f"Seconds before the run is killed (default: shell timeout, "
                                                      f"max {MAX_TIMEOUT})"},
        "hypothesis": {"type": "string", "description": "The recorded hypothesis this run tests (H..). Without "
                                                        "it the run counts as discovery (limited share of the budget)"},
        "expect": {"type": "string", "description": "With hypothesis: the observable result that would support it"},
        "identity": {"type": "string", "description": "Saved login to act as: its session cookies for the scope's "
                                                      "first target are in $ULTRON_COOKIE (values hidden in output), "
                                                      "e.g. curl -H \"Cookie: $ULTRON_COOKIE\" ..."}},
     "required": ["command"]}, run_network, returns_web_content=True)
