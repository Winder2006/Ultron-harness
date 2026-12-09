"""Regression tests for the 2026-11-19 harness review (docs/HARNESS_REVIEW.md): credentials across redirect origins,
the request budget, per-tab evidence, 307/308 semantics, visible redirect chains, response disposal and secret-
fragment hiding. Browser tests use two local servers on different sites (127.0.0.1 and localhost)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace as NS
from urllib.parse import parse_qs, urlsplit

import pytest

from agent_harness.profiles import secrets_from_state
from agent_harness.tools.base import SECRET_HIDDEN, hide_secrets_in
from agent_harness.tools.browser import BrowserSession

AUTH = "Bearer AUTHTOKEN-SYNTHETIC-123456"
SEEN_BY_OTHER: list[dict] = []   # every request the "other origin" server received


# ---- pure / fake-object tests (no browser) -------------------------------------------------------------------

def _session_with_fake_fetch(responses):
    s = BrowserSession(NS())
    sent = []

    def fetch(url, **kw):
        sent.append((url, dict(kw["headers"]), kw.get("method"), kw.get("data")))
        return next(responses)

    s.guard.allowed = lambda url: (True, "")
    s._context = NS(request=NS(fetch=fetch))
    return s, sent


def _resp(status, headers=None, body=b"", disposed=None):
    return NS(status=status, headers=headers or {}, body=lambda: body,
              dispose=(lambda: disposed.append(status)) if disposed is not None else (lambda: None))


@pytest.mark.parametrize("target,keeps", [
    ("https://first.test/next", True),             # same origin
    ("https://other.test/next", False),            # other host
    ("http://first.test/next", False),             # scheme downgrade
    ("https://first.test:8443/next", False),       # other port
])
def test_replay_drops_credentials_when_a_redirect_changes_origin(target, keeps):
    disposed = []
    s, sent = _session_with_fake_fetch(iter([_resp(302, {"location": target}, disposed=disposed),
                                             _resp(200, body=b"ok", disposed=disposed)]))
    url, resp, body, hops = s.safe_request("GET", "https://first.test/start",
                                           {"Authorization": AUTH, "Cookie": "a=b", "X-Other": "1"}, None)
    second = sent[1][1]
    assert ("Authorization" in second and "Cookie" in second) is keeps
    assert second["X-Other"] == "1" and body == b"ok" and hops == [f"302 -> {target}"]
    assert disposed == [302, 200]  # every API response is released


def test_303_turns_a_post_into_a_get_without_body():
    s, sent = _session_with_fake_fetch(iter([_resp(303, {"location": "/done"}), _resp(200)]))
    s.safe_request("POST", "https://a.test/form", {"Content-Type": "application/json"}, '{"x":1}')
    assert sent[1][2] == "GET" and sent[1][3] is None and "Content-Type" not in sent[1][1]


class _Req:
    """Hashable by identity, like Playwright's Request (SimpleNamespace isn't hashable)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _fake_request(url="https://a.test/x", **kw):
    base = dict(url=url, resource_type="fetch", method="GET", headers={}, post_data=None, redirected_from=None,
                frame=NS(page=None, parent_frame=None), is_navigation_request=lambda: False)
    base.update(kw)
    return _Req(**base)


def test_route_handler_lets_allowed_requests_continue_natively_and_aborts_blocked_ones():
    # No more harness-side fetching: the browser makes the request itself, through the egress proxy.
    s = BrowserSession(NS())
    s.guard.allowed = lambda url: (True, "") if "a.test" in url else (False, "internal")
    calls = []
    route = lambda u: NS(request=_fake_request(u), continue_=lambda: calls.append(("continue", u)),  # noqa: E731
                         abort=lambda reason: calls.append((reason, u)),
                         fetch=lambda **kw: pytest.fail("route.fetch buffers whole responses; must not be used"))
    s._handle_route(route("https://a.test/ok"))
    s._handle_route(route("https://internal.test/no"))
    assert calls == [("continue", "https://a.test/ok"), ("blockedbyclient", "https://internal.test/no")]
    assert s.guard.blocked == [("https://internal.test/no", "internal")]


def test_capture_gets_the_body_even_when_the_request_finishes_during_recording():
    # Blocking Playwright calls inside the response handler let "requestfinished" run first (re-entrantly).
    s = BrowserSession(NS())
    request = _fake_request()
    resp = NS(request=request, url=request.url, status=200, headers={"content-type": "text/plain"},
              body=lambda: b"hello")

    def headers_array():
        s._on_finished(request)  # what a re-entrant event delivery looks like
        return [{"name": "Content-Type", "value": "text/plain"}, {"name": "Set-Cookie", "value": "a=1"},
                {"name": "Set-Cookie", "value": "b=2"}]

    resp.headers_array = headers_array
    request.all_headers = lambda: {"cookie": "sid=abc", "accept": "*/*"}
    s._on_response(resp)
    ex = s.exchanges[0]
    assert ex["req_headers"]["cookie"] == "sid=abc"  # the session a request carried is part of the evidence
    assert ex["body"] == b"hello" and ex["size"] == 5 and ex["complete"] and not s._pending
    assert ex["resp_headers"]["set-cookie"] == "a=1\nb=2" and ("Set-Cookie", "b=2") in ex["resp_header_list"]
    # The normal order: response first, body when the request finishes.
    request2 = _fake_request("https://a.test/y")
    resp2 = NS(request=request2, url=request2.url, status=200, headers={}, body=lambda: b"later",
               headers_array=lambda: [])
    s._on_response(resp2)
    assert s.exchanges[1]["body"] is None and not s.exchanges[1]["complete"]
    s._on_finished(request2)
    assert s.exchanges[1]["body"] == b"later" and s.exchanges[1]["complete"]


def test_capture_records_the_redirect_chain_the_browser_followed():
    s = BrowserSession(NS())
    first = _fake_request("https://a.test/start")
    second = _fake_request("https://b.test/final", redirected_from=first)
    for req, status in ((first, 302), (second, 200)):
        s._on_response(NS(request=req, url=req.url, status=status, headers={}, body=lambda: b"", headers_array=lambda: []))
    final = s.exchanges[1]
    assert final["request_url"] == "https://a.test/start" and final["redirects"] == ["302 -> https://b.test/final"]
    assert s.exchanges[0]["complete"] and s.exchanges[0]["body"] is None  # redirect responses have no body to keep


def test_request_budget_is_per_browser_call():
    s = BrowserSession(NS(browser_request_budget=3))
    s.guard.allowed = lambda url: (True, "")
    aborted = []

    def route(u):
        return NS(request=NS(url=u, resource_type="fetch", method="GET", headers={}, post_data=None,
                             frame=NS(page=None, parent_frame=None), is_navigation_request=lambda: False),
                  continue_=lambda: None, abort=aborted.append)

    def call():
        for i in range(5):
            s._handle_route(route(f"https://a.test/{i}"))

    s.guarded(5, call)
    assert aborted == ["blockedbyclient", "blockedbyclient"] and s.budget_aborted == 2
    aborted.clear()
    s.guarded(5, lambda: s._handle_route(route("https://a.test/next")))  # a new call: the budget is back
    assert aborted == [] and s.budget_aborted == 0


def test_main_document_is_tracked_per_tab():
    class Page:  # hashable, like Playwright pages
        def bring_to_front(self):
            pass

    s = BrowserSession(NS())
    a, b = Page(), Page()
    s.page = a
    s.main_doc_id, s.main_status = 0, 200
    s.switch_to(b)
    s.main_doc_id, s.main_status = 1, 404
    s.switch_to(a)
    assert (s.main_doc_id, s.main_status) == (0, 200)


def test_fragments_of_long_secrets_are_hidden():
    secret = "SECRETVALUE" + "k9" * 60 + "TAIL"
    for text in (f"x={secret[:80]}... [90 characters omitted] ...{secret[-40:]}",  # truncate_middle shape
                 f'{{"v": "{secret[30:70]}"}}', secret):
        out = hide_secrets_in(text, [secret])
        assert not any(secret[i:i + 16] in out for i in range(len(secret) - 15)), out
        assert SECRET_HIDDEN in out
    assert hide_secrets_in("nothing to see here", [secret]) == "nothing to see here"
    assert hide_secrets_in("session=abcdefgh1234", ["abcdefgh1234"]) == f"session={SECRET_HIDDEN}"


def test_secrets_come_from_indexeddb_and_session_storage_too():
    state = {"cookies": [], "origins": [{"origin": "https://a.test", "localStorage": [
        {"name": "blob", "value": json.dumps({"access_token": "ACCESSINSIDEJSON123456"})}],
        "indexedDB": [{"name": "auth", "stores": [{"records": [{"value": {"token": "INDEXEDDB_SYNTHETIC_TOKEN"}}]}]}]}]}
    found = secrets_from_state(state, {"https://a.test": {"auth": "SESSIONSTORAGETOKEN98765", "lang": "en"}})
    assert {"INDEXEDDB_SYNTHETIC_TOKEN", "SESSIONSTORAGETOKEN98765", "ACCESSINSIDEJSON123456"} <= set(found)
    assert "en" not in found


# ---- real browser ----------------------------------------------------------------------------------------------

pytest.importorskip("playwright")
from agent_harness.netguard import BlockedURLError  # noqa: E402
from conftest import local_checked  # noqa: E402
from agent_harness.tools import build_tools, dispatch  # noqa: E402
from agent_harness.tools import browser as B  # noqa: E402

OTHER = [""]


class Main(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body="", ctype="text/html", extra=()):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body.encode() if isinstance(body, str) else body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self._send(200, "<title>Main</title><p id=out>-</p>"
                            "<button id=cross onclick=\"fetch('/r/cross',{headers:{Authorization:'" + AUTH + "'}})\">x</button>"
                            "<button id=same onclick=\"fetch('/r/same',{headers:{Authorization:'" + AUTH + "'}}).then(r=>r.text())"
                            ".then(t=>document.getElementById('out').textContent=t)\">s</button>"
                            "<form id=f307 method=post action=/p307><input name=x value=1><button id=b307>go</button></form>"
                            "<form id=f303 method=post action=/p303><input name=x value=1><button id=b303>go</button></form>")
        elif path == "/r/cross":
            self._send(302, extra=[("Location", OTHER[0] + "/echo")])
        elif path == "/r/same":
            self._send(302, extra=[("Location", "/echo")])
        elif path == "/echo":
            self._send(200, "auth=" + (self.headers.get("Authorization") or "none"), "text/plain")
        elif path == "/r/js":
            self._send(302, extra=[("Location", "/real.js")])
        elif path == "/real.js":
            self._send(200, "document.title = 'JS LOADED';", "application/javascript")
        elif path == "/echo-post":
            self._send(200, "<title>posted</title><p>method=GET body=</p>")
        elif path == "/sub":
            self._send(200, "<title>sub</title><script src='/r/js'></script>")
        elif path == "/many":
            n = int(parse_qs(urlsplit(self.path).query).get("n", ["30"])[0])
            self._send(200, "<title>many</title><script>for (let i = 0; i < " + str(n) + "; i++) fetch('/ping?i=' + i)"
                            ".catch(() => {});</script>")
        elif path in ("/tabA", "/tabB"):
            which = path[-1]
            self._send(200, f"<title>{which}</title><p>CONTENT_{which}</p>", extra=[("X-Page", which)])
        else:
            self._send(200, "{}", "application/json")

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
        path = urlsplit(self.path).path
        if path == "/p307":
            self._send(307, extra=[("Location", "/echo-post")])
        elif path == "/p303":
            self._send(303, extra=[("Location", "/echo-post")])
        elif path == "/echo-post":
            self._send(200, f"<title>posted</title><p>method={self.command} body={body}</p>")
        else:
            self._send(404)

    def do_HEAD(self):
        self._send(200)


class Other(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        SEEN_BY_OTHER.append({"path": self.path, "auth": self.headers.get("Authorization"),
                              "cookie": self.headers.get("Cookie")})
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(b"other")


@pytest.fixture(scope="module")
def sites():
    a = ThreadingHTTPServer(("127.0.0.1", 0), Main)
    b = ThreadingHTTPServer(("127.0.0.1", 0), Other)
    for srv in (a, b):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    OTHER[0] = f"http://localhost:{b.server_address[1]}"
    yield f"http://127.0.0.1:{a.server_address[1]}", OTHER[0]
    a.shutdown()
    b.shutdown()


@pytest.fixture
def env(cfg, ctx, sites, monkeypatch):
    ports = {u.rsplit(":", 1)[1] for u in sites}
    ok = lambda url: any(f":{p}" in url for p in ports)  # noqa: E731
    monkeypatch.setattr(B, "check_url", lambda url, resolver=None: local_checked(url) if ok(url) else (_ for _ in ()).throw(BlockedURLError("x")))
    monkeypatch.setattr(B._Guard, "allowed", lambda self, url: (True, "") if ok(url) else (False, "test: internal"))
    cfg.enable_browser = True
    cfg.approve_page_scripts = False
    tools = build_tools(cfg)[0]

    def run(tool, **args):
        return dispatch(tools, tool, json.dumps(args), ctx)

    yield run
    B.close_session(ctx)


pytestmark_browser = pytest.mark.browser


@pytest.mark.browser
def test_page_requests_never_carry_authorization_to_another_origin(env, sites):
    run = env
    run("browser_open", url=sites[0] + "/")
    before = len(SEEN_BY_OTHER)
    run("browser_action", action="click", selector="#cross")
    run("browser_action", action="wait")
    hits = SEEN_BY_OTHER[before:]
    assert hits and all(h["auth"] is None for h in hits), hits
    run("browser_action", action="click", selector="#same")      # same-origin redirect keeps it
    run("browser_action", action="wait", text="auth=")
    assert f"auth={AUTH}" in run("browser_find", selector="#out")[0]


@pytest.mark.browser
def test_replay_across_origins_drops_authorization(env, ctx, sites):
    run = env
    run("browser_open", url=sites[0] + "/")
    before, bytes_before = len(SEEN_BY_OTHER), ctx.browser._body_bytes
    out, ok = run("browser_replay", url=sites[0] + "/r/cross", headers={"Authorization": AUTH})
    assert ok and "changed origin" in out, out
    assert ctx.browser._body_bytes == bytes_before + len(b"other")  # replays share the capture byte accounting
    assert SEEN_BY_OTHER[before:] and SEEN_BY_OTHER[-1]["auth"] is None


@pytest.mark.browser
def test_307_keeps_method_and_body_and_303_does_not(env, sites):
    run = env
    run("browser_open", url=sites[0] + "/")
    out, ok = run("browser_action", action="click", selector="#b307")
    assert ok and "method=POST body=x=1" in run("browser_read")[0]
    run("browser_open", url=sites[0] + "/")
    run("browser_action", action="click", selector="#b303")
    assert "method=GET body=" in run("browser_read")[0]


@pytest.mark.browser
def test_redirects_followed_by_the_harness_are_visible(env, sites):
    run = env
    out, _ = run("browser_open", url=sites[0] + "/sub")
    assert "JS LOADED" in run("browser_read")[0]
    rid = next(l for l in run("browser_network", filter="real.js")[0].splitlines() if "real.js" in l).split()[0]
    detail = run("browser_request", id=rid)[0]
    assert "requested as" in detail and "/r/js" in detail and "302 -> " in detail


@pytest.mark.browser
def test_request_budget_is_reported_and_resets(env, cfg, ctx, sites):
    run = env
    cfg.browser_request_budget = 10
    out, ok = run("browser_open", url=sites[0] + "/many?n=30")
    assert ok and "HARNESS LIMIT" in out and "request(s) aborted" in out, out
    out, ok = run("browser_open", url=sites[0] + "/tabA")  # the next call has a fresh budget: the page loads
    assert ok and "Title: A" in out and "GET 200 document" in out  # (the old lifetime limit aborted every later request, navigation included)
    run("browser_action", action="wait")
    assert "HARNESS LIMIT" not in run("browser_read")[0]  # leftover queued requests from /many are gone by now


@pytest.mark.browser
def test_tab_switching_keeps_each_tabs_own_evidence(env, sites):
    run = env
    run("browser_open", url=sites[0] + "/tabA")
    run("browser_tabs", action="new", url=sites[0] + "/tabB")
    run("browser_tabs", action="switch", index=0)
    out, ok = run("browser_view_source", target="html", beautify=False)
    assert ok and "CONTENT_A" in out and "CONTENT_B" not in out, out
    net = run("browser_network")[0]
    assert "[tab 1]" in net and "[tab 0]" in net
