"""The isolated network runner (tools/netrun.py) with real bubblewrap and curl, against local servers: TARGET is
in scope, OTHER is not and records every request it receives. The address guard is told both are public, so
whatever keeps OTHER untouched here is the scope, the per-run limit or the sandbox's isolation."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent_harness import scope as S
from agent_harness.config import HARNESS_DIR
from agent_harness.tools import build_tools, dispatch
from agent_harness.tools import netrun as N
from agent_harness.tools.shell import sandbox_works
from conftest import local_checked

HITS = {"target": [], "other": []}


def _handler(name):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            HITS[name].append(self.path)
            body = f"{name.upper()} says hi from {self.path}".encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    return H


@pytest.fixture(scope="module")
def servers():
    out = {}
    for name in ("target", "other"):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _handler(name))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        out[name] = (srv, f"http://127.0.0.1:{srv.server_address[1]}")
    yield {k: v[1] for k, v in out.items()}
    for srv, _ in out.values():
        srv.shutdown()


@pytest.fixture
def run(cfg, ctx, servers, monkeypatch):
    if not sandbox_works(str(cfg.workspace))[0]:
        pytest.skip("bubblewrap sandbox unavailable")
    cfg.shell_sandbox = True
    monkeypatch.setattr(N, "check_url", lambda url, resolver=None: local_checked(url))
    S.activate(S.from_dict({"active": True, "name": "runner test", "targets": [servers["target"]],
                            "max_requests": 50}))
    tools = build_tools(cfg)[0]
    return lambda **a: dispatch(tools, "run_network", json.dumps(a), ctx)


def test_needs_an_active_scope(cfg, ctx):
    S.activate(None)
    out, ok = dispatch(build_tools(cfg)[0], "run_network", json.dumps({"command": "true"}), ctx)
    assert not ok and "needs an active assessment scope" in out


def test_reaches_scope_targets_only_through_the_proxy(run, servers):
    t, o = servers["target"], servers["other"]
    before = len(HITS["other"])
    out, ok = run(command=f"curl -s {t}/hello; echo; curl -s -o /dev/null -w 'other:%{{http_code}}' {o}/nope; echo; "
                          f"curl -s -p -o /dev/null -w 'tunnel:%{{http_code}}' {o}/via-tunnel; echo")
    assert ok and "TARGET says hi from /hello" in out, out
    assert HITS["other"][before:] == []
    assert "outside the assessment scope" in out and "Refused by the harness" in out
    assert "<untrusted_web_content" in out                                    # site output is untrusted
    assert S.active().requests >= 1                                          # spent the assessment budget


def test_direct_connections_have_no_route(run, servers):
    t, o = servers["target"], servers["other"]
    port = o.rsplit(":", 1)[1]
    before = {k: len(v) for k, v in HITS.items()}
    out, ok = run(command=f"curl -s -m 3 --noproxy '*' {o}/direct || echo CURL-FAILED; "
                          f"python3 -c \"import socket; s=socket.socket(); s.settimeout(3); "
                          f"s.connect(('127.0.0.1', {port})); print('CONNECTED')\" 2>/dev/null || echo PY-FAILED; "
                          "python3 -c \"import socket; socket.getaddrinfo('example.com', 443)\" 2>/dev/null "
                          "|| echo NO-DNS")
    assert "CURL-FAILED" in out and "PY-FAILED" in out and "NO-DNS" in out and "CONNECTED" not in out, out
    assert {k: len(v) for k, v in HITS.items()} == before


def test_no_harness_files_keys_or_proxy_password_inside(run):
    out, ok = run(command=f"test -e {HARNESS_DIR}/.env && echo ENV-VISIBLE; test -e {HARNESS_DIR} && echo "
                          "HARNESS-VISIBLE; env | grep -c LLM_API_KEY; env | grep -i '^http_proxy'")
    assert "ENV-VISIBLE" not in out and "HARNESS-VISIBLE" not in out
    assert "[runner proxy password]" in out                                  # shown masked, never in clear


def test_per_run_request_limit(run, servers):
    t = servers["target"]
    out, ok = run(command=f"for i in 1 2 3; do curl -s -o /dev/null -w '%{{http_code}} ' {t}/n$i; done",
                  max_requests=2)
    assert "this run's request limit is used up (2)" in out, out
    assert "2 of 2 connection(s)/request(s) allowed" in out


def test_timeout_kills_the_run(run):
    out, ok = run(command="sleep 30", timeout=5)
    assert "killed after 5s timeout" in out


def test_address_guard_still_applies_inside_the_scope(run, servers, monkeypatch):
    from agent_harness.netguard import BlockedURLError

    def private(url, resolver=None):
        raise BlockedURLError("resolves to a private or internal address; blocked")

    monkeypatch.setattr(N, "check_url", private)
    before = len(HITS["target"])
    out, ok = run(command=f"curl -s {servers['target']}/x")
    assert "private or internal address" in out and len(HITS["target"]) == before


# ---- pinned extra tools (ffuf + wordlist from TOOLS_DIR) ----------------------------------------------------------

@pytest.fixture
def ffuf_lab(cfg, ctx):
    from agent_harness.config import SANDBOX_DIR
    from agent_harness.labapp import LabApp
    if not sandbox_works(str(cfg.workspace))[0]:
        pytest.skip("bubblewrap sandbox unavailable")
    from pathlib import Path
    tools_dir = next((d for d in (SANDBOX_DIR / "tools", Path.home() / "agent-sandbox" / "tools")
                      if (d / "bin" / "ffuf").is_file()), SANDBOX_DIR / "tools")
    if not (tools_dir / "bin" / "ffuf").is_file():
        pytest.skip("ffuf is not installed in TOOLS_DIR")
    cfg.shell_sandbox, cfg.tools_dir = True, tools_dir
    cfg.profiles_dir = cfg.workspace.parent / "profiles"
    cfg.assessments_dir = cfg.workspace.parent / "assessments"
    lab = LabApp().start()
    S.activate(S.from_dict({"active": True, "name": "ffuf lab", "labs": [lab.url], "max_requests": 500}))
    tools = build_tools(cfg)[0]
    yield lab, (lambda **a: dispatch(tools, "run_network", json.dumps(a), ctx))
    lab.stop()


def test_ffuf_discovers_unlinked_paths_through_the_scope_proxy(ffuf_lab, cfg):
    lab, run = ffuf_lab
    from agent_harness import profiles
    profiles.save(cfg.profiles_dir, "alice", lab.storage_state("alice"), None)
    (cfg.workspace / "words.txt").write_text("nothing\nexport\nusers\nzzz-none\n")
    # Anonymous, every protected path answers 401, so discovery needs a session: act as alice.
    out, ok = run(command=f"ffuf -u {lab.url}/admin/FUZZ -w words.txt -s -H \"Cookie: $ULTRON_COOKIE\"; "
                          "wc -l < /opt/wordlists/common.txt; echo \"cookie=$ULTRON_COOKIE\"",
                  max_requests=20, identity="alice")
    assert "extra tools: ffuf, /opt/wordlists/common.txt" in out, out
    found = [l.strip() for l in out.splitlines() if l.strip() in ("export", "users", "nothing", "zzz-none")]
    assert sorted(found) == ["export", "users"], out          # 200 and 403 count as found; 404s don't
    assert "cookie=sid=[identity cookie hidden]" in out         # the session value never appears
    assert all(sid not in out for sid in lab.sessions)
    assert "4751" in out                                       # the pinned wordlist is mounted
    paths = [p for m, p, _ in lab.requests if p.startswith("/admin/")]
    assert sorted(paths) == ["/admin/export", "/admin/nothing", "/admin/users", "/admin/zzz-none"]
    assert "4 of 20 connection(s)/request(s) allowed" in out   # every request went through the proxy


def test_ffuf_cannot_leave_the_scope_or_exceed_the_run_limit(ffuf_lab, cfg):
    lab, run = ffuf_lab
    (cfg.workspace / "words.txt").write_text("\n".join(f"w{i}" for i in range(30)) + "\n")
    before = len(lab.requests)
    out, ok = run(command=f"ffuf -u http://127.0.0.1:{lab.port + 1}/FUZZ -w words.txt -s", max_requests=50)
    assert "outside the assessment scope" in out and len(lab.requests) == before
    out, ok = run(command=f"ffuf -u {lab.url}/FUZZ -w words.txt -s -t 200 -rate 0", max_requests=10)
    assert "this run's request limit is used up (10)" in out
    assert len(lab.requests) - before <= 10


def test_a_tool_that_does_not_match_its_pin_is_not_offered(ffuf_lab, monkeypatch):
    lab, run = ffuf_lab
    monkeypatch.setitem(N.PINNED_TOOLS, "bin/ffuf", "0" * 64)
    out, ok = run(command="command -v ffuf || echo NO-FFUF; test -e /opt/ultron/tools/ffuf || echo NOT-MOUNTED")
    assert "NO-FFUF" in out and "NOT-MOUNTED" in out and "doesn't match the reviewed pin" in out



def test_runner_leaves_budget_for_verification(ffuf_lab, cfg, ctx):
    """The runner stops before the last 10% (at least 10) of the assessment budget; the harness's own test requests
    can still use it, so a lead found by discovery can be verified."""
    lab, run = ffuf_lab
    S.active().max_requests = 40                              # reserve: 10
    S.active().discovery_percent = 100                        # (the discovery share is tested on its own)
    (cfg.workspace / "words.txt").write_text("\n".join(f"w{i}" for i in range(60)) + "\n")
    out, ok = run(command=f"ffuf -u {lab.url}/FUZZ -w words.txt -s", max_requests=100)
    assert "kept for verification" in out and S.active().requests == 30, out
    out, ok = dispatch(build_tools(cfg)[0], "assessment", json.dumps(
        {"action": "hypothesis", "title": "x"}), ctx)
    out, ok = dispatch(build_tools(cfg)[0], "assessment", json.dumps(
        {"action": "test", "hypothesis": "H1", "identity": "anonymous", "request": {"url": lab.url + "/robots.txt"},
         "expect": {"status": 200}}), ctx)
    assert ok and "expectation met" in out and S.active().requests == 31


def test_prompt_steers_discovery_and_forbids_credential_guessing():
    from agent_harness.prompts import system_prompt
    text = system_prompt(["run_network"])
    assert "one prefix per run" in text and "Don't guess passwords" in text
