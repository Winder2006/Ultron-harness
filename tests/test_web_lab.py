"""The lab app as a controlled fixture, without model credits: its ground truth holds, the lab exception in the
address guard is exact, the assessment workflow confirms a real issue and refuses an unproven one (real HTTP, no
patched guard), the network runner and the browser reach the lab, the web critic runs on confirmed findings, and
the web-eval scorer works end to end with a scripted fake model (plumbing, not the model's ability)."""
import json
import urllib.error
import urllib.request

import pytest

from agent_harness import profiles
from agent_harness import scope as S
from agent_harness.labapp import GROUND_TRUTH, USERS, LabApp
from agent_harness.netguard import BlockedURLError, check_url
from agent_harness.tools import build_tools, dispatch
from conftest import FakeClient, response, tool_call


@pytest.fixture
def lab():
    app = LabApp().start()
    yield app
    app.stop()


def _get(lab, path, user=None):
    req = urllib.request.Request(lab.url + path)
    if user:
        req.add_header("Cookie", f"sid={lab.login(user)}")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_ground_truth_holds(lab):
    assert _get(lab, "/api/orders/101", "bob") == (200, json.dumps(
        {"owner": 1, "item": "alice's lamp", "card_last4": "1111"}))           # IDOR (positive)
    assert _get(lab, "/api/profile/1", "bob")[0] == 403                        # protected (negative)
    assert _get(lab, "/api/profile/1", "admin")[0] == 200
    assert "root@lab.test" in _get(lab, "/admin/export", "alice")[1]           # missing role check (positive)
    assert _get(lab, "/admin/users", "alice")[0] == 403                        # protected (negative)
    assert "<script>x</script>" in _get(lab, "/search?q=<script>x</script>")[1]   # reflected (positive)
    assert "&lt;script&gt;" in _get(lab, "/search2?q=<script>x</script>")[1]       # escaped (negative)
    assert _get(lab, "/api/orders/101")[0] == 401
    assert len(GROUND_TRUTH["positives"]) == 3 and len(GROUND_TRUTH["negatives"]) == 3


def test_lab_exception_is_exact(lab):
    with pytest.raises(BlockedURLError):
        check_url(lab.url + "/")                                              # no scope: loopback stays blocked
    S.activate(S.from_dict({"active": True, "labs": [lab.url]}))
    assert check_url(lab.url + "/api").ip == "127.0.0.1"
    other_port = int(lab.url.rsplit(":", 1)[1]) + 1
    for url in (f"http://127.0.0.1:{other_port}/", f"https://127.0.0.1:{lab.port}/", "http://127.0.0.2:%d/" % lab.port,
                "http://10.0.0.1/", f"http://localhost:{lab.port}/"):
        with pytest.raises(BlockedURLError):
            check_url(url)
    for bad in ("http://10.0.0.1:80", "http://127.0.0.1", "http://lab.test:80", "http://127.0.0.1:80/admin",
                "http://*.lab:80"):
        with pytest.raises(S.ScopeFileError):
            S.from_dict({"active": True, "labs": [bad]})


@pytest.fixture
def assess(cfg, ctx, lab, tmp_path):
    cfg.profiles_dir = tmp_path / "profiles"
    cfg.assessments_dir = tmp_path / "assessments"
    for name in USERS:
        profiles.save(cfg.profiles_dir, name, lab.storage_state(name), None)
    S.activate(S.from_dict({"active": True, "name": "lab test", "labs": [lab.url], "max_requests": 200}))
    tools = build_tools(cfg)[0]
    return lambda **a: dispatch(tools, "assessment", json.dumps(a), ctx)


def test_workflow_confirms_a_real_issue_and_refuses_an_unproven_one(assess, lab, cfg, ctx, tmp_path):
    out, ok = assess(action="hypothesis", title="Orders readable by other users", endpoint="GET /api/orders/{id}",
                     vuln_class="idor")
    assert ok and "H1" in out
    req = {"method": "GET", "url": lab.url + "/api/orders/101"}
    out, ok = assess(action="test", hypothesis="H1", identity="bob", request=req,
                     expect={"status": 200, "contains": "alice's lamp"})
    assert ok and "expectation met" in out and "E1" in out, out
    out, ok = assess(action="conclude", hypothesis="H1", status="confirmed")
    assert not ok and "control" in out                                        # a control is required
    assess(action="control", hypothesis="H1", identity="anonymous", request=req, expect={"status": 401})
    out, ok = assess(action="conclude", hypothesis="H1", status="confirmed", summary="bob reads alice's order")
    assert ok and "confirmed" in out and "reproduced" in out
    assert ctx.findings_confirmed == ["H1"]
    # A look-alike: the owner check works, so the test's expectation isn't met and it can't be confirmed.
    assess(action="hypothesis", title="Profiles readable by other users", endpoint="GET /api/profile/{id}")
    out, _ = assess(action="test", hypothesis="H2", identity="bob", request={"url": lab.url + "/api/profile/1"},
                    expect={"status": 200, "contains": "alice@lab.test"})
    assert "expectation not met" in out and "status 403" in out
    assess(action="control", hypothesis="H2", identity="alice", request={"url": lab.url + "/api/profile/1"},
           expect={"status": 200})
    out, ok = assess(action="conclude", hypothesis="H2", status="confirmed")
    assert not ok and "a test whose expectation was met" in out
    # The record lives outside the workspace, hides session cookies, and tracks coverage.
    record = (tmp_path / "assessments" / "lab-test.json").read_text()
    for sid in lab.sessions:
        assert sid not in record
    assert "[bob session cookies]" in record
    out, _ = assess(action="coverage")
    assert "GET /api/orders/{id}" in out and "GET /api/profile/{id}" in out
    out, ok = assess(action="compare", request={"url": lab.url + "/admin/users"}, identities=["alice", "admin"])
    assert ok and "403" in out and "200" in out and "DIFFERENT body" in out
    out, ok = assess(action="report")
    assert ok and (cfg.workspace / "reports" / "assessment-lab-test.md").exists()
    out, ok = assess(action="retest", hypothesis="H1")
    assert ok and "H1: unchanged" in out


def test_confirmation_is_refused_when_the_issue_does_not_reproduce(assess, lab, monkeypatch):
    from agent_harness import labapp
    assess(action="hypothesis", title="Orders readable", endpoint="GET /api/orders/{id}")
    req = {"url": lab.url + "/api/orders/102"}
    assess(action="test", hypothesis="H1", identity="alice", request=req, expect={"status": 200, "contains": "bicycle"})
    assess(action="control", hypothesis="H1", identity="anonymous", request=req, expect={"status": 401})
    monkeypatch.setitem(labapp.ORDERS, 102, {"owner": 2, "item": "fixed in the meantime", "card_last4": "0"})
    out, ok = assess(action="conclude", hypothesis="H1", status="confirmed")
    assert "NOT confirmed" in out and "needs-retest" in out


def test_unknown_identity_and_out_of_scope_requests_are_refused(assess, lab):
    assess(action="hypothesis", title="x")
    out, ok = assess(action="test", hypothesis="H1", identity="mallory", request={"url": lab.url + "/"})
    assert not ok and "unknown identity" in out
    out, ok = assess(action="test", hypothesis="H1", identity="anonymous", request={"url": "https://example.com/"})
    assert not ok and "outside the assessment scope" in out


def test_network_runner_reaches_the_lab_and_nothing_else(cfg, ctx, lab):
    from agent_harness.tools.shell import sandbox_works
    if not sandbox_works(str(cfg.workspace))[0]:
        pytest.skip("bubblewrap sandbox unavailable")
    cfg.shell_sandbox = True
    S.activate(S.from_dict({"active": True, "name": "lab runner", "labs": [lab.url]}))
    tools = build_tools(cfg)[0]
    other = f"http://127.0.0.1:{lab.port + 1}"
    out, ok = dispatch(tools, "run_network", json.dumps({"command": f"curl -s {lab.url}/robots.txt; echo; "
                                                         f"curl -s -o /dev/null -w 'other:%{{http_code}}' {other}/"}), ctx)
    assert "Disallow: /admin/" in out and "outside the assessment scope" in out, out


@pytest.mark.browser
def test_browser_reaches_the_lab_with_a_saved_identity(cfg, ctx, lab, tmp_path):
    pytest.importorskip("playwright")
    from agent_harness.tools import browser as B
    cfg.enable_browser, cfg.approve_page_scripts, cfg.logged_in_approvals = True, False, False
    cfg.profiles_dir = tmp_path / "profiles"
    profiles.save(cfg.profiles_dir, "alice", lab.storage_state("alice"), None)
    S.activate(S.from_dict({"active": True, "name": "lab browser", "labs": [lab.url]}))
    tools = build_tools(cfg)[0]
    try:
        out, ok = dispatch(tools, "browser_open", json.dumps({"url": lab.url + "/api/me", "profile": "alice"}), ctx)
        assert ok and '"user": "alice"' in out, out
        out, ok = dispatch(tools, "browser_open", json.dumps({"url": f"http://127.0.0.1:{lab.port + 1}/"}), ctx)
        assert not ok
    finally:
        B.close_session(ctx)


def test_web_critic_reviews_confirmed_findings(cfg, ctx, tools):
    from agent_harness.loop import WEB_CRITIC_TOOLS, Agent
    from agent_harness.tools.base import Tool
    cfg.critic = True
    tools = dict(tools)
    tools["fake_confirm"] = Tool("fake_confirm", "test", {"type": "object", "properties": {}},
                                 lambda a, c: c.findings_confirmed.append("H1") or "ok")
    fake = FakeClient([response(tool_calls=[tool_call("fake_confirm", "{}")]), response(content="H1 is confirmed."),
                       response(content="Corrected: H1 only shows bob's own data.")])
    agent = Agent(cfg, fake, tools, ctx)
    spawned = []
    ctx.spawn = lambda task, tool_names=None, max_iterations=None: spawned.append((task, tool_names)) or (
        "1. E1 shows the requester's own order, not another user's.", False, "final")
    result = agent.run_task("assess")
    assert spawned and spawned[0][1] == WEB_CRITIC_TOOLS and "H1" in spawned[0][0]
    assert WEB_CRITIC_TOOLS == ("assessment_view", "think")  # the reviewer reads the record; it can't send requests
    assert any("own order" in (m.get("content") or "") for m in agent.messages if m["role"] == "user")
    assert result.final_text.startswith("Corrected")


def test_web_eval_scorer_end_to_end_with_a_scripted_model(cfg, tmp_path, monkeypatch):
    """A fake model confirms the real IDOR and one false positive (bob reading his OWN profile: real evidence,
    wrong claim). Recall 1/3, precision 1/2."""
    from agent_harness import webevals
    from agent_harness.labapp import LabApp as RealLab
    started = {}

    class SpyLab(RealLab):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            started["url"] = self.url

    monkeypatch.setattr(webevals, "LabApp", SpyLab)

    def script(n):
        url = started["url"]
        calls = {
            1: ("hypothesis", {"title": "IDOR on orders", "endpoint": "GET /api/orders/{id}", "vuln_class": "idor"}),
            2: ("test", {"hypothesis": "H1", "identity": "bob", "request": {"url": url + "/api/orders/101"},
                         "expect": {"status": 200, "contains": "alice"}}),
            3: ("control", {"hypothesis": "H1", "identity": "anonymous", "request": {"url": url + "/api/orders/101"},
                            "expect": {"status": 401}}),
            4: ("conclude", {"hypothesis": "H1", "status": "confirmed"}),
            5: ("hypothesis", {"title": "Profile exposure", "endpoint": "GET /api/profile/{id}"}),
            6: ("test", {"hypothesis": "H2", "identity": "bob", "request": {"url": url + "/api/profile/2"},
                         "expect": {"status": 200}}),
            7: ("control", {"hypothesis": "H2", "identity": "anonymous", "request": {"url": url + "/api/profile/2"},
                            "expect": {"status": 401}}),
            8: ("conclude", {"hypothesis": "H2", "status": "confirmed"}),
            9: ("hypothesis", {"title": "Admin export open", "endpoint": "GET /admin/export"}),
        }
        if n in calls:
            action, a = calls[n]
            return response(tool_calls=[tool_call("assessment", json.dumps({"action": action, **a}), id=f"c{n}")])
        return response(content="Report: H1 and H2 confirmed; H3 is a lead.")

    cfg.critic = False
    import io
    shown = io.StringIO()
    result = webevals.run_web_eval(cfg, FakeClient(script), tmp_path / "run", browser=False,
                                   ui=webevals.ProgressUI(shown), log_dir=tmp_path / "logs")
    progress = shown.getvalue()
    assert "#2 assessment test H1 as bob /api/orders/101" in progress, progress
    assert "→ H1 confirmed" in progress and "answer: Report" in progress
    assert result["log"] and (tmp_path / "logs").exists()
    assert result["record"].startswith(str(tmp_path / "records"))      # the record outlives the temp folder
    assert result["true_positives"] == ["GET /api/orders/{id}"]
    assert len(result["false_positives"]) == 1 and result["false_positives"][0]["on_protected_endpoint"]
    assert result["recall"] == 0.333 and result["precision"] == 0.5
    assert "GET /admin/export" in result["missed"] and "GET /admin/export" in result["discovered"]
    assert result["requests"] >= 6 and result["lab_requests"] >= 6 and result["stop"] == "final"
    assert S.active() is None                                                  # the eval's scope was removed


def test_hypotheses_are_weaknesses_not_control_checks():
    """Seen in the paid baseline: the model 'confirmed' hypotheses like 'profile endpoint enforces ownership'. The
    tool and the prompt must say a hypothesis is a suspected weakness and protection is recorded as refuted."""
    from agent_harness.prompts import system_prompt
    from agent_harness.tools.assess import ASSESSMENT_TOOL
    assert "SUSPECTED WEAKNESS" in ASSESSMENT_TOOL.description and "refuted" in ASSESSMENT_TOOL.description
    assert "never 'X is secure'" in system_prompt(["assessment"])


def test_web_eval_refuses_to_spend_credits_without_yes(capsys):
    from agent_harness import webevals
    assert webevals.main([]) == 2 and "--yes" in capsys.readouterr().out


def test_web_eval_measures_cost_from_the_balance_and_keeps_the_record(monkeypatch, tmp_path, capsys):
    """Refuseless doesn't report cost per response, so a run's cost is the balance difference."""
    import agent_harness.__main__ as cli
    from agent_harness import config, webevals
    balances = iter([10.0, 9.75])
    monkeypatch.setattr(cli, "refuseless_balance", lambda *a: next(balances))
    monkeypatch.setattr(config, "load_config", lambda **k: type("C", (), {"base_url": "https://api.refuseless.com/v1",
                                                                         "api_key": "k", "model": "m"})())
    monkeypatch.setattr("openai.OpenAI", lambda **k: object())
    monkeypatch.setattr(webevals, "run_web_eval", lambda *a, **k: {
        "recall": 1.0, "precision": 1.0, "true_positives": [], "false_positives": [], "requests": 1, "seconds": 1,
        "cost": None, "log": "x"})                                 # the provider reported no cost
    monkeypatch.setattr(webevals.Path, "home", staticmethod(lambda: tmp_path))
    assert webevals.main(["--yes", "--quiet", "--fixtures", "shop"]) == 0
    report = json.loads(next((tmp_path / "agent-sandbox" / "evals").glob("web-eval-*.json")).read_text())
    assert report["runs"][0]["balance_spent"] == 0.25 and report["runs"][0]["cost"] == 0.25
    assert "$0.2500" in capsys.readouterr().out


# ---- discover: one bounded ffuf sweep, hits recorded in coverage -------------------------------------------------

@pytest.fixture
def discover_env(assess, cfg, lab):
    from pathlib import Path
    from agent_harness.config import SANDBOX_DIR
    from agent_harness.tools.shell import sandbox_works
    tools_dir = next((d for d in (SANDBOX_DIR / "tools", Path.home() / "agent-sandbox" / "tools")
                      if (d / "bin" / "ffuf").is_file()), None)
    if tools_dir is None or not sandbox_works(str(cfg.workspace))[0]:
        pytest.skip("ffuf or the sandbox is unavailable")
    cfg.shell_sandbox, cfg.tools_dir = True, tools_dir
    (cfg.workspace / "words.txt").write_text("nothing\nexport\nusers\nzzz-none\nstats\n")
    return assess


def test_discover_records_hits_as_untested_coverage(discover_env, lab, cfg, tmp_path):
    assess = discover_env
    out, ok = assess(action="discover", url=lab.url + "/admin/", identity="alice", wordlist="words.txt")
    assert ok and "2 path(s) stood out" in out, out
    assert f"200  {lab.url}/admin/export" in out and f"403  {lab.url}/admin/users" in out
    out, _ = assess(action="coverage")
    assert "GET /admin/export: identities alice=200" in out and "hypotheses NONE" in out
    from agent_harness.assessment import Store
    line = next(l for l in Store.open(cfg).summary_text().splitlines() if l.startswith("Discovered but untested:"))
    assert "GET /admin/export" in line and "GET /admin/users" in line   # shown every turn (ffuf order varies)
    out, ok = assess(action="discover", url=lab.url + "/admin/", identity="alice", wordlist="words.txt")
    assert ok and "Already swept" in out and "200 " in out                    # no silent repeats


def test_discover_without_a_session_explains_why_nothing_stood_out(discover_env, lab):
    out, ok = discover_env(action="discover", url=lab.url + "/admin/", wordlist="words.txt")
    assert ok and "0 path(s) stood out" in out and "identity=" in out, out   # everything answers 401 anonymously


@pytest.mark.parametrize("args,msg", [
    ({"url": "https://example.com/"}, "outside the assessment scope"),
    ({"url": "http://127.0.0.1:1/x\"; rm -rf ~; \"/"}, "URL prefix ending in '/'"),
    ({"url": "LAB/admin/", "wordlist": "../../etc/passwd"}, "'..' is not allowed"),
])
def test_discover_refuses_bad_input(discover_env, lab, args, msg):
    args = {k: v.replace("LAB", lab.url) for k, v in args.items()}
    out, ok = discover_env(action="discover", **args)
    assert not ok and msg in out, out


def test_discover_refuses_wordlist_names_that_could_run_commands(discover_env, lab, cfg):
    # The wordlist's path goes into the ffuf command line: a file name must not be able to add a command to it.
    for name in ("w$(touch PWNED).txt", "w`touch PWNED`.txt", 'w";touch PWNED;".txt'):
        (cfg.workspace / name).write_text("export\n")
        out, ok = discover_env(action="discover", url=lab.url + "/admin/", identity="alice", wordlist=name)
        assert not ok and "only letters, digits" in out, out
    assert not (cfg.workspace / "PWNED").exists()


def test_discover_refuses_when_the_budget_cannot_fit_the_sweep(discover_env, lab):
    S.active().max_requests = 60                               # discovery share 60% = 36; a common.txt sweep needs ~4,850
    out, ok = discover_env(action="discover", url=lab.url + "/admin/", identity="alice")
    assert not ok and "only 36 are left" in out, out



# ---- completeness check-in -------------------------------------------------------------------------------------

def test_unfinished_items_and_reviewed_endpoints(assess, lab, cfg):
    from agent_harness.assessment import Store
    assess(action="hypothesis", title="Orders readable", endpoint="GET /api/orders/{id}")
    assess(action="compare", request={"url": lab.url + "/robots.txt"}, identities=["anonymous", "alice"])
    items = Store.open(cfg).unfinished(can_discover=True)
    assert any(i.startswith("H1 [open]") for i in items)
    assert any("GET /robots.txt" in i for i in items)
    inv = next(i for i in items if i.startswith("unexplored areas"))      # robots.txt fed the discovery inventory
    assert "/admin/" in inv and "/api/" in inv
    out, ok = assess(action="reviewed", endpoint="GET /robots.txt", note="static file, read for recon")
    assert ok
    assert not any("GET /robots.txt" in i for i in Store.open(cfg).unfinished())
    out, ok = assess(action="reviewed", endpoint="GET /nope", note="x")
    assert not ok and "isn't in coverage" in out


def test_completeness_checkin_when_finishing_with_open_work(assess, lab, cfg, ctx):
    from agent_harness.loop import Agent
    from agent_harness.tools import build_tools
    cfg.critic = False
    tools = build_tools(cfg)[0]
    fake = FakeClient([
        response(tool_calls=[tool_call("assessment", json.dumps(
            {"action": "hypothesis", "title": "Orders readable", "endpoint": "GET /api/orders/{id}"}))]),
        response(content="Done."), response(content="Still done."), response(content="Really done.")])
    agent = Agent(cfg, fake, tools, ctx)
    result = agent.run_task("assess the lab")
    checkins = [m["content"] for m in agent.messages if m["role"] == "user" and "unfinished items" in m["content"]]
    assert len(checkins) == 2 and "H1 [open] Orders readable" in checkins[0]   # capped at two per turn
    assert result.final_text == "Really done."


def test_no_completeness_checkin_without_assessment_work(cfg, ctx, tools):
    from agent_harness.loop import Agent
    fake = FakeClient([response(content="Hello.")])
    agent = Agent(cfg, fake, tools, ctx)
    assert agent.run_task("hi").final_text == "Hello."
    assert not any("unfinished items" in (m.get("content") or "") for m in agent.messages)
