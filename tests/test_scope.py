"""Assessment scope (agent_harness/scope.py): rule matching, the kinds of check, exclusions that can't be dodged
with encodings, budgets and resume, the scope file and /scope command, and enforcement in fetch_url, site_recon,
web_search, the browser's egress check, the shell warning and the system prompt. No network."""
import httpx
import pytest

from agent_harness import scope as S
from agent_harness.config import ConfigError, load_config
from agent_harness.tools.web import fetch_raw

PUBLIC = lambda host, port, type=None: [(2, 1, 6, "", ("93.184.216.34", port))]  # noqa: E731


def make(clock=None, **kw):
    data = {"active": True, "targets": ["https://app.test", "https://api.test/v2/", "https://*.shop.test"],
            "resources": ["https://cdn.test"], "lookups": ["https://crt.sh"],
            "exclude": ["https://app.test/admin/billing", "https://legacy.shop.test"]}
    data.update(kw)
    return S.from_dict(data, clock=clock) if clock else S.from_dict(data)


def allowed(sc, url, kind="agent", **kw):
    try:
        sc.check(url, kind, **kw)
        return True
    except S.ScopeError:
        return False


@pytest.mark.parametrize("url,ok", [
    ("https://app.test/", True), ("https://app.test/any/path?q=1", True), ("https://APP.test./x", True),
    ("http://app.test/", False),                 # other scheme
    ("https://app.test:8443/", False),           # other port
    ("https://evil-app.test/", False), ("https://app.test.evil/", False),
    ("https://api.test/v2", True), ("https://api.test/v2/users", True),
    ("https://api.test/v2admin", False),         # prefix stops at a segment boundary
    ("https://api.test/v1/users", False), ("https://api.test/v2/../v1/users", False),  # dot segments resolved
    ("https://api.test/", False),
    ("https://a.shop.test/", True), ("https://x.y.shop.test/", True),
    ("https://shop.test/", False),               # *. means subdomains
    ("wss://app.test/socket", True), ("ws://app.test/socket", False),
    ("ftp://app.test/", False),
    ("data:text/plain,hi", True), ("blob:https://app.test/1", True),   # not network requests
])
def test_targets(url, ok):
    assert allowed(make(), url) is ok


@pytest.mark.parametrize("url", [
    "https://app.test/admin/billing", "https://app.test/admin/billing/invoices",
    "https://app.test/admin/%62illing", "https://app.test/admin/%2562illing",   # (double) percent-encoding
    "https://app.test/admin//billing", "https://app.test/x/../admin/billing", "https://app.test/./admin/billing",
    "https://app.test/ADMIN/Billing", "https://app.test/admin;jsessionid=1/billing",
    "https://app.test/admin\\billing",
    "https://legacy.shop.test/", "https://legacy.shop.test/anything",
])
def test_exclusions_beat_targets_and_resist_path_tricks(url):
    sc = make()
    for kind in ("agent", "page", "read"):
        with pytest.raises(S.ScopeError, match="excluded"):
            sc.check(url, kind)


def test_each_kind_sees_its_own_lists():
    sc = make()
    assert allowed(sc, "https://cdn.test/lib.js", "page") and not allowed(sc, "https://cdn.test/lib.js", "agent")
    assert not allowed(sc, "https://cdn.test/lib.js", "read")
    assert allowed(sc, "https://crt.sh/?q=x", "read")
    assert not allowed(sc, "https://crt.sh/?q=x", "page") and not allowed(sc, "https://crt.sh/?q=x", "agent")
    assert allowed(sc, "https://app.test/", "page") and allowed(sc, "https://app.test/", "read")


def test_tunnels_are_checked_by_host_and_port():
    sc = make()
    assert allowed(sc, "https://api.test:443/", "tunnel")          # path prefixes can't be seen in a tunnel
    assert allowed(sc, "https://cdn.test:443/", "tunnel")          # page resources may be loaded
    assert not allowed(sc, "https://crt.sh:443/", "tunnel")        # lookups are not for the browser
    assert not allowed(sc, "https://legacy.shop.test:443/", "tunnel")  # whole-origin exclusion
    assert allowed(sc, "https://app.test:443/", "tunnel")          # a path exclusion can't block the whole origin
    assert not allowed(sc, "https://app.test:8443/", "tunnel")
    assert allowed(sc, "https://api.test/", "agent", origin_only=True)  # e.g. a TLS check of a target


def test_request_budget_stops_everything_until_resume():
    sc = make(max_requests=2)
    sc.check("https://app.test/1", "agent")
    sc.check("https://app.test/2", "agent", count=False)          # proxy re-checks don't spend the budget
    sc.check("https://app.test/3", "page")
    sc.check("https://app.test/3", "page", count=False)          # the proxy re-checking the request just counted
    with pytest.raises(S.ScopeError, match="budget is used up"):
        sc.check("https://app.test/4", "agent")                    # the next new request is refused...
    for kind in ("agent", "page", "read", "tunnel"):               # ...and from then on nothing passes
        with pytest.raises(S.ScopeError, match="budget is used up"):
            sc.check("https://app.test:443/4", kind, count=False)
    assert sc.requests == 2
    with pytest.raises(S.ScopeError, match="outside"):             # refusals don't spend it either
        sc.check("https://other.test/", "agent")
    sc.resume()
    sc.check("https://app.test/5", "agent")
    assert sc.requests == 1


def test_time_limit():
    now = [1000.0]
    sc = make(clock=lambda: now[0], max_minutes=30)
    sc.check("https://app.test/", "agent")
    now[0] += 30 * 60
    with pytest.raises(S.ScopeError, match="time limit"):
        sc.check("https://app.test/", "agent")
    sc.resume()
    sc.check("https://app.test/", "agent")


@pytest.mark.parametrize("data,msg", [
    ({"active": True, "target": ["https://a.test"]}, "unknown setting"),
    ({"active": True, "targets": "https://a.test"}, "must be a list"),
    ({"active": True, "targets": ["a.test"]}, "http:// or https://"),
    ({"active": True, "targets": ["https://a.*.test"]}, "wildcards"),
    ({"active": True, "targets": ["https://user:pw@a.test"]}, "only scheme"),
    ({"active": True, "targets": ["https://a.test"], "max_requests": -1}, "whole number"),
    ({"active": "yes", "targets": ["https://a.test"]}, "true or false"),
    ({"active": True, "targets": []}, "at least one"),
])
def test_scope_file_errors(data, msg):
    with pytest.raises(S.ScopeFileError, match=msg):
        S.from_dict(data)


def test_command_lifecycle(tmp_path):
    path = tmp_path / "SCOPE.toml"
    text, note = S.command("", path)
    assert "No assessment scope" in text and note is None
    text, _ = S.command("init", path)
    assert path.exists() and "active = false" in path.read_text() and S.load_file(path).active is False
    text, note = S.command("reload", path)
    assert S.active() is None and "active = false" in text
    text, note = S.command("on", path)                         # enforce the file even though it says inactive
    assert S.active() is not None and "staging.example.com" in text and note
    S.active().check("https://staging.example.com/", "agent")
    path.write_text(path.read_text().replace('targets = ["https://staging.example.com"]',
                                             'targets = ["https://staging.example.com", "https://b.test"]')
                    .replace("active = false", "active = true"))
    S.command("reload", path)
    assert S.active().requests == 1                            # an edit mid-assessment keeps what was spent
    path.write_text("active = true\ntargets = [")
    with pytest.raises(S.ScopeFileError):
        S.command("reload", path)
    assert S.active() is not None                              # a broken edit changes nothing
    text, note = S.command("resume", path)
    assert S.active().requests == 0 and note
    text, note = S.command("off", path)
    assert S.active() is None and note
    assert "Usage" in S.command("bogus", path)[0]


def test_scope_file_must_live_outside_the_workspace(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    ws = tmp_path / "ws"
    env.write_text(f"LLM_API_KEY=k\nWORKSPACE_DIR={ws}\nSCOPE_FILE={ws}/SCOPE.toml\n")
    with pytest.raises(ConfigError, match="SCOPE_FILE"):
        load_config(env)


# ---- enforcement in the tools ------------------------------------------------------------------------------------

def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)


def test_fetch_checks_every_hop_and_spends_budget():
    S.activate(make(max_requests=10))
    seen = []

    def handler(request):
        seen.append(request.headers["host"])
        if request.headers["host"] == "app.test":
            return httpx.Response(302, headers={"location": "https://elsewhere.test/"})
        return httpx.Response(200, text="x")

    with pytest.raises(Exception, match="outside the assessment scope"):
        fetch_raw("https://app.test/start", resolver=PUBLIC, client=_client(handler))
    assert seen == ["app.test"] and S.active().requests == 1   # the out-of-scope hop was never requested
    with pytest.raises(Exception, match="outside"):
        fetch_raw("https://cdn.test/x", resolver=PUBLIC, client=_client(handler))  # resources aren't for fetch_url
    assert fetch_raw("https://crt.sh/x", resolver=PUBLIC, client=_client(handler)).status == 200  # a lookup
    with pytest.raises(Exception, match="outside"):
        fetch_raw("https://crt.sh/x", resolver=PUBLIC, client=_client(handler), scope_kind="agent")


def test_without_a_scope_nothing_changes():
    S.activate(None)
    assert fetch_raw("https://anything.test/", resolver=PUBLIC,
                     client=_client(lambda r: httpx.Response(200, text="ok"))).status == 200
    S.activate(make(active=False))
    assert S.active() is None


def test_web_search_can_be_turned_off(cfg, ctx, monkeypatch):
    from agent_harness.tools import build_tools, dispatch
    cfg.brave_api_key = "BSAtest"
    tools = build_tools(cfg)[0]
    S.activate(make(web_search=False))
    monkeypatch.setattr(httpx, "get", lambda *a, **k: pytest.fail("no request may be made"))
    out, ok = dispatch(tools, "web_search", '{"query": "anything"}', ctx)
    assert not ok and "turned off by the assessment scope" in out


def test_recon_lookups_and_target_probes_use_their_own_lists(monkeypatch):
    from agent_harness.tools import recon
    S.activate(make())
    kinds = []
    def fake_fetch(url, **kw):
        kinds.append((url.split("/")[2], kw["scope_kind"]))
        raise RuntimeError("stop here")

    monkeypatch.setattr("agent_harness.tools.web.fetch_raw", fake_fetch)
    for fn, arg in ((recon.check_crtsh, "app.test"), (recon.check_headers, "https://app.test/")):
        try:
            fn(arg)
        except RuntimeError:
            pass
    assert ("crt.sh", "read") in kinds and ("app.test", "agent") in kinds
    out = recon.check_tls("crt.sh")             # a TLS probe aims at the site: lookups aren't targets
    assert out[0].startswith("blocked") and "outside the assessment scope" in out[0]


def test_browser_egress_check_applies_the_scope(monkeypatch):
    from types import SimpleNamespace as NS
    from agent_harness.netguard import CheckedURL
    from agent_harness.tools import browser as B
    monkeypatch.setattr(B, "check_url", lambda url, resolver=None: CheckedURL(url, "https", "h", 443, "203.0.113.9"))
    s = B.BrowserSession(NS())
    s.guard.allowed = lambda url: (True, "")
    S.activate(make(max_requests=1))
    assert s._vet("https://cdn.test:443/", tunnel=True)[0]                 # page resource, via a tunnel
    assert s._vet("https://api.test:443/", tunnel=True)[0]                 # target with a path prefix: a tunnel
    assert not s._vet("https://api.test/", tunnel=False)[0]                # can't show the path; a URL can
    assert not s._vet("https://crt.sh:443/", tunnel=True)[0]               # lookups: not for the browser
    assert not s._vet("http://app.test/admin/billing", tunnel=False)[0]   # a plain-http hop shows its path
    assert s._vet("http://app.test/ok", tunnel=False)[0] is False         # http isn't a listed scheme for app.test
    assert S.active().requests == 0                                        # proxy checks never spend the budget


def test_route_handler_applies_scope_by_request_kind():
    from types import SimpleNamespace as NS
    from agent_harness.tools import browser as B
    s = B.BrowserSession(NS())
    s.guard.allowed = lambda url: (True, "")
    S.activate(make())
    calls = []

    class Req:
        def __init__(self, url, nav):
            self.url, self.method, self.resource_type = url, "GET", "document" if nav else "script"
            self.frame = NS(page="P", parent_frame=None)
            self.is_navigation_request = lambda: nav

    def route(url, nav):
        return NS(request=Req(url, nav), continue_=lambda: calls.append(("go", url)),
                  abort=lambda reason: calls.append(("abort", url)))

    s._handle_route(route("https://cdn.test/lib.js", nav=False))     # page resource: allowed
    s._handle_route(route("https://cdn.test/", nav=True))            # navigating to a resource origin: no
    s._handle_route(route("https://app.test/", nav=True))
    s._handle_route(route("https://tracker.test/p.gif", nav=False))  # unlisted third party: no
    assert calls == [("go", "https://cdn.test/lib.js"), ("abort", "https://cdn.test/"),
                     ("go", "https://app.test/"), ("abort", "https://tracker.test/p.gif")]
    assert any("outside the assessment scope" in why for _, why in s.guard.blocked)
    assert S.active().requests == 2


def test_system_prompt_and_mid_session_changes(cfg, ctx, tools):
    from agent_harness.loop import Agent
    from conftest import FakeClient
    agent = Agent(cfg, FakeClient([]), tools, ctx)
    assert "ASSESSMENT SCOPE" not in agent.messages[0]["content"]
    S.activate(make(name="acme test"))
    agent.scope_changed("the user set the scope")
    assert "ASSESSMENT SCOPE" in agent.messages[0]["content"] and "acme test" in agent.messages[0]["content"]
    assert "https://api.test/v2/" in agent.messages[0]["content"]
    assert agent.messages[-2]["content"] == "[Note from the harness: the user set the scope]"


def test_full_access_shell_warns_that_the_scope_does_not_apply(call, approver):
    S.activate(make())
    call("run_shell", command="echo hi", sandbox=False)
    assert any("NOT limited by it" in w for w in approver.calls[-1].warnings)


def test_cli_refuses_to_start_with_a_broken_scope_file_and_tells_the_model_about_an_active_one(tmp_path, monkeypatch):
    import agent_harness.__main__ as cli
    from conftest import LLM_KEY, FakeClient, response
    env = tmp_path / ".env"
    scope_file = tmp_path / "SCOPE.toml"
    env.write_text("\n".join([f"LLM_API_KEY={LLM_KEY}", "LLM_BASE_URL=https://llm.test/v1", "MODEL=m",
                              f"WORKSPACE_DIR={tmp_path}/ws", f"LOG_DIR={tmp_path}/logs", f"SNAPSHOT_DIR={tmp_path}/snap",
                              f"SESSIONS_DIR={tmp_path}/sessions", f"AGENTS_FILE={tmp_path}/AGENTS.md",
                              f"SCOPE_FILE={scope_file}", "STREAM=false"]) + "\n")
    env.chmod(0o600)
    fake = FakeClient([response(content="ok"), response(content="ok")])
    monkeypatch.setattr(cli, "OpenAI", lambda **kw: fake)
    scope_file.write_text('active = true\ntargets = ["app.test"]\n')          # malformed entry
    assert cli.main(["-p", "hi", "--env-file", str(env), "--no-browser"]) == 2
    assert fake.requests == []                                                  # never ran without its scope
    scope_file.write_text('active = true\nname = "cli test"\ntargets = ["https://app.test"]\n')
    assert cli.main(["-p", "hi", "--env-file", str(env), "--no-browser"]) == 0
    system = fake.requests[0]["messages"][0]["content"]
    assert "ASSESSMENT SCOPE" in system and "cli test" in system


def test_assessment_records_must_live_outside_the_workspace(tmp_path):
    env = tmp_path / ".env"
    ws = tmp_path / "ws"
    env.write_text(f"LLM_API_KEY=k\nWORKSPACE_DIR={ws}\nASSESSMENTS_DIR={ws}/records\nSCOPE_FILE={tmp_path}/S.toml\n")
    with pytest.raises(ConfigError, match="ASSESSMENTS_DIR"):
        load_config(env)
