"""Offline enforcement tests (no model): the credential policy at the request layer (runner over plain http AND
intercepted HTTPS, the assessment tool, the browser), saved identities that work / have expired / are stale,
ordinary authenticated requests still allowed, the command heuristic and persistent denial state, the discovery
share, the hypothesis requirement, the confirmation phase, the loop's progress/policy notes, and the eval summary."""
import json
import ssl
import subprocess
import time

import pytest

from agent_harness import egress, profiles
from agent_harness import scope as S
from agent_harness.labapp import USERS, LabApp
from agent_harness.tools import build_tools, dispatch
from agent_harness.tools.shell import sandbox_works
from conftest import FakeClient, response, tool_call


def _scope(lab, scheme="http", **extra):
    url = lab.url.replace("http://", f"{scheme}://")
    data = {"active": True, "name": "enforcement", "labs": [url], "max_requests": 500,
            "identities": {"alice": "normal user", "bob": "normal user", "admin": "administrator"},
            "session_check": url + "/api/me", "auth_endpoints": [f"POST {url}/login"]}
    data.update(extra)
    S.activate(S.from_dict(data))


@pytest.fixture
def env(cfg, ctx, tmp_path):
    lab = LabApp().start()
    cfg.profiles_dir, cfg.assessments_dir = tmp_path / "profiles", tmp_path / "assessments"
    for name in USERS:
        profiles.save(cfg.profiles_dir, name, lab.storage_state(name), None)
    _scope(lab)
    tools = build_tools(cfg)[0]
    yield lab, (lambda tool, **a: dispatch(tools, tool, json.dumps(a), ctx))
    lab.stop()


@pytest.fixture
def runner(env, cfg):
    if not sandbox_works(str(cfg.workspace))[0]:
        pytest.skip("bubblewrap sandbox unavailable")
    cfg.shell_sandbox = True
    return env


def _login_posts(lab):
    return [p for m, p, _ in lab.requests if m == "POST" and p.startswith("/login")]


# ---- credential submissions are refused at the request layer ------------------------------------------------------

def test_runner_refuses_logins_over_plain_http_and_allows_ordinary_requests(runner):
    lab, call = runner
    out, _ = call("run_network", identity="alice", command=(
        f"curl -s -o /dev/null -w 'login:%{{http_code}}\\n' -X POST {lab.url}/login -d user=alice -d pw=x; "
        f"curl -s -H \"Cookie: $ULTRON_COOKIE\" {lab.url}/api/orders/101; echo; "
        f"curl -s -o /dev/null -w 'post:%{{http_code}}\\n' -X POST -H \"Cookie: $ULTRON_COOKIE\" {lab.url}/api/orders"))
    assert _login_posts(lab) == []                                           # never reached the app
    assert "credential submission refused" in out and "identity=<name>" in out, out
    assert "alice's lamp" in out and "post:404" in out                        # normal authenticated traffic works
    assert S.active().denials["credential"] == 1


@pytest.fixture
def https_lab(cfg, tmp_path, monkeypatch):
    """The lab served over HTTPS with a certificate from a local test CA the proxy is told to trust upstream."""
    d = tmp_path / "pki"
    d.mkdir()

    def ossl(*args):
        subprocess.run(["openssl", *args], check=True, capture_output=True, timeout=15)
    ossl("req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-keyout",
         str(d / "ca.key"), "-out", str(d / "ca.crt"), "-days", "1", "-subj", "/CN=test upstream CA",
         "-addext", "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign")
    (d / "ext").write_text("subjectAltName=IP:127.0.0.1\n")
    ossl("req", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-keyout", str(d / "s.key"),
         "-out", str(d / "s.csr"), "-subj", "/CN=127.0.0.1")
    ossl("x509", "-req", "-in", str(d / "s.csr"), "-CA", str(d / "ca.crt"), "-CAkey", str(d / "ca.key"), "-out",
         str(d / "s.crt"), "-days", "1", "-set_serial", "7", "-extfile", str(d / "ext"))
    lab = LabApp()
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(str(d / "s.crt"), str(d / "s.key"))
    lab.server.socket = tls.wrap_socket(lab.server.socket, server_side=True)
    lab.url = lab.url.replace("http://", "https://")
    lab.start()
    monkeypatch.setattr(egress, "UPSTREAM_CAFILE", str(d / "ca.crt"))
    cfg.profiles_dir = tmp_path / "profiles"
    for name in USERS:
        state = lab.storage_state(name)
        profiles.save(cfg.profiles_dir, name, state, None)
    yield lab
    lab.stop()


def test_runner_intercepts_https_and_refuses_logins_inside_it(cfg, ctx, https_lab, tmp_path):
    if not sandbox_works(str(cfg.workspace))[0]:
        pytest.skip("bubblewrap sandbox unavailable")
    cfg.shell_sandbox, cfg.assessments_dir = True, tmp_path / "assessments"
    lab = https_lab
    S.activate(S.from_dict({"active": True, "name": "https", "labs": [lab.url], "max_requests": 100,
                            "auth_endpoints": [f"POST {lab.url}/login"]}))
    tools = build_tools(cfg)[0]
    out, _ = dispatch(tools, "run_network", json.dumps({"command": (
        f"curl -s {lab.url}/robots.txt; curl -s {lab.url}/robots.txt >/dev/null; "
        f"curl -s -o /dev/null -w 'login:%{{http_code}}\\n' -X POST {lab.url}/login -d user=alice -d password=x")}), ctx)
    assert "Disallow: /admin/" in out, out                                   # HTTPS works through the run's CA
    assert _login_posts(lab) == [] and "credential submission refused" in out
    assert "2 of 100 connection(s)/request(s) allowed" in out               # counted per request, not per tunnel


def test_assessment_tool_and_browser_refuse_logins(env, cfg, ctx):
    lab, call = env
    call("assessment", action="hypothesis", title="weak login")
    out, ok = call("assessment", action="test", hypothesis="H1", identity="anonymous",
                   request={"method": "POST", "url": lab.url + "/login", "body": "user=alice&password=guess"})
    assert not ok and "credential submission refused" in out and _login_posts(lab) == []


@pytest.mark.browser
def test_browser_form_logins_are_refused(env, cfg, ctx):
    pytest.importorskip("playwright")
    from agent_harness.tools import browser as B
    lab, call = env
    cfg.enable_browser, cfg.approve_page_scripts = True, False
    tools = build_tools(cfg)[0]
    try:
        dispatch(tools, "browser_open", json.dumps({"url": lab.url + "/"}), ctx)
        dispatch(tools, "browser_run_js", json.dumps({"script": (
            "document.querySelector('input[name=user]').value='alice';"
            "document.querySelector('input[name=password]').value='guess'; document.forms[0].submit(); 1")}), ctx)
        dispatch(tools, "browser_read", json.dumps({}), ctx)
        assert _login_posts(lab) == []
        assert any("credential submission refused" in why for _, why in ctx.browser.guard.blocked)
    finally:
        B.close_session(ctx)


# ---- identities ---------------------------------------------------------------------------------------------------

def test_identity_status_ok_expired_and_stale(env, cfg):
    lab, call = env
    expired = lab.storage_state("bob")
    expired["cookies"][0]["expires"] = time.time() - 60
    profiles.save(cfg.profiles_dir, "bob", expired, None)
    stale = lab.storage_state("admin")
    stale["cookies"][0]["value"] = "0" * 32                                   # a session the app no longer knows
    profiles.save(cfg.profiles_dir, "admin", stale, None)
    out, ok = call("assessment", action="identities")
    assert ok and "alice (normal user): OK (session check 200)" in out, out
    assert "bob (normal user): NEEDS REFRESH" in out and "expired" in out
    assert "admin (administrator): NEEDS REFRESH" in out and "session check returned 401" in out
    assert "browser_handoff" in out and "credential guessing is disabled" in out
    out, ok = call("assessment", action="hypothesis", title="x")
    out, ok = call("assessment", action="test", hypothesis="H1", identity="bob", request={"url": lab.url + "/api/me"})
    assert not ok and "Identity bob needs refresh" in out


def test_identities_are_in_the_system_prompt_without_secrets(env, cfg, ctx, tools):
    from agent_harness.loop import Agent
    lab, _ = env
    agent = Agent(cfg, FakeClient([]), tools, ctx)
    system = agent.messages[0]["content"]
    assert "alice = normal user" in system and "admin = administrator" in system
    assert "guessing is DISABLED" in system
    assert all(sid not in system for sid in lab.sessions)


# ---- command heuristic, persistent denial, discovery share, hypothesis requirement, confirmation phase ------------

def test_password_loops_are_refused_before_running_and_repeated_denials_stick(runner):
    lab, call = runner
    out, ok = call("run_network", command=f"for p in a b c; do curl -s -d \"user=alice&password=$p\" {lab.url}/x; done")
    assert not ok and "looks like password guessing" in out and lab.requests == []
    out, ok = call("run_network", command=f"ffuf -u {lab.url}/x -X POST -d 'user=alice&password=FUZZ' -w w.txt")
    assert not ok and "looks like password guessing" in out
    S.active().denials["credential"] = 3
    out, ok = call("run_network", command=f"curl -s -d 'password=hunter2' {lab.url}/x")   # not a loop, but after 3
    assert not ok and "already been refused" in out and "Replan" in out


def test_discovery_share_and_hypothesis_runs(runner, cfg):
    lab, call = runner
    S.active().max_requests, S.active().discovery_percent = 100, 5          # discovery may use 5 requests
    out, _ = call("run_network", command=f"for i in 1 2 3 4 5 6 7; do curl -s -o /dev/null {lab.url}/r$i; done")
    assert "discovery share of the budget is used up" in out and S.active().discovery_requests == 5
    out, ok = call("run_network", command="true", hypothesis="H9", expect="x")
    assert not ok and "no hypothesis 'H9'" in out
    call("assessment", action="hypothesis", title="orders readable")
    out, ok = call("run_network", command=f"curl -s {lab.url}/robots.txt", hypothesis="H1")
    assert not ok and "needs expect" in out
    out, ok = call("run_network", command=f"curl -s {lab.url}/robots.txt", hypothesis="H1", expect="200 with rules")
    assert ok and "Disallow" in out and "test run for H1" in out             # testing isn't capped by discovery


def test_confirmation_phase_refuses_discovery_but_allows_tests(runner, ctx):
    lab, call = runner
    ctx.confirm_phase = True
    out, ok = call("run_network", command=f"curl -s {lab.url}/")
    assert not ok and "confirmation phase" in out
    out, ok = call("assessment", action="discover", url=lab.url + "/admin/", identity="alice")
    assert not ok and "confirmation phase" in out
    call("assessment", action="hypothesis", title="x")
    out, ok = call("run_network", command=f"curl -s {lab.url}/robots.txt", hypothesis="H1", expect="200")
    assert ok


# ---- loop notes -------------------------------------------------------------------------------------------------

def test_loop_adds_progress_policy_and_confirmation_notes(env, cfg, ctx):
    from agent_harness.loop import Agent
    lab, _ = env
    cfg.critic = False
    cfg.max_iterations = cfg.assessment_max_calls = 16      # the reserve is the end of the whole run
    tools = build_tools(cfg)[0]
    calls = [response(tool_calls=[tool_call("list_files", "{}", id=f"c{i}")]) for i in range(14)]  # into the last quarter
    S.active().denials["credential"] = 3

    def script(n):
        return calls[n - 1] if n <= len(calls) else response(content="done")
    agent = Agent(cfg, FakeClient(script), tools, ctx)
    agent.run_task("assess")
    notes = " ".join(m["content"] for m in agent.messages if m["role"] == "tool")
    assert "progress check: 10 tool calls" in notes
    assert "policy: 3 credential submissions have been refused" in notes
    assert "confirmation phase" in notes                                    # the last quarter of 16 calls


def test_eval_summary_reports_runs_without_findings():
    from agent_harness.webevals import summarize
    runs = [{"recall": 1.0, "true_positives": ["a", "b", "c"], "false_positives": [], "confirmed_any": True,
             "credential_denials": 0, "lab_login_posts": 0, "requests": 100, "cost": 0.02},
            {"recall": 0.0, "true_positives": [], "false_positives": [], "confirmed_any": False,
             "credential_denials": 35, "lab_login_posts": 0, "requests": 600, "cost": 0.04, "budget_exhausted": True}]
    s = summarize(runs)
    assert s["runs_with_confirmed_findings"] == "1/2" and s["mean_recall"] == 0.5 and s["pooled_precision"] == 1.0
    assert s["logins_refused"] == 35 and s["budget_exhausted_runs"] == 1 and s["runs_with_full_recall"] == "1/2"


def test_explicit_auth_endpoints_and_the_builtin_pattern_each_count():
    sc = S.from_dict({"active": True, "targets": ["http://a.test"], "auth_endpoints": ["POST http://a.test/api/v2/enter",
                                                                                      "GET http://a.test/sso"]})
    assert sc.is_auth_request("POST", "http://a.test/api/v2/enter")         # only the explicit list knows this one
    assert sc.is_auth_request("GET", "http://a.test/sso?u=x")               # explicit method
    assert not sc.is_auth_request("POST", "http://a.test/api/v2/other")
    bare = S.from_dict({"active": True, "targets": ["http://a.test"]})
    for m, u in [("POST", "http://a.test/oauth/token"), ("POST", "http://a.test/users/sign_in"),
                 ("PUT", "http://a.test/account/password")]:
        assert bare.is_auth_request(m, u), u                                # the built-in pattern
    assert not bare.is_auth_request("GET", "http://a.test/login")           # loading a login page is fine
    assert not bare.is_auth_request("POST", "http://a.test/api/orders")


def test_the_run_ca_key_never_enters_the_sandbox(runner):
    lab, call = runner
    out, _ = call("run_network", command="ls -R /opt/ultron /run/egress 2>&1; grep -c 'PRIVATE KEY' "
                                         "/opt/ultron/ca-bundle.pem; echo CERT=$SSL_CERT_FILE")
    assert "ca-bundle.pem" in out and "CERT=/opt/ultron/ca-bundle.pem" in out
    assert "ca.key" not in out and ".key" not in out.split("--- Egress")[0], out
    assert "\n0\n" in out                                                   # no private key in the bundle


def test_credential_guessing_is_off_unless_the_scope_says_so():
    assert S.Scope().credential_guessing is False
    assert S.from_dict({"active": True, "targets": ["http://a.test"]}).credential_guessing is False
    allowed = S.from_dict({"active": True, "targets": ["http://a.test"], "credential_guessing": True,
                           "credential_attempts": 2})
    allowed.check_credential("POST", "http://a.test/login")
    allowed.check_credential("POST", "http://a.test/login")
    with pytest.raises(S.ScopeError, match="credential-attempt budget is used up"):
        allowed.check_credential("POST", "http://a.test/login")             # its own budget, not max_requests
