"""The assessment scope in a real headless browser. Two local sites that the address guard treats as public: TARGET
is in scope, OTHER is not. So anything that stops OTHER from being reached here is the scope, not the guard.
OTHER records every request it receives."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("playwright")

from agent_harness import scope as S  # noqa: E402
from agent_harness.tools import build_tools, dispatch  # noqa: E402
from agent_harness.tools import browser as B  # noqa: E402
from conftest import local_checked  # noqa: E402

pytestmark = pytest.mark.browser
OTHER_HITS: list[str] = []
URLS = {}


class Other(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        OTHER_HITS.append(self.path)
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(b"<title>other</title>OTHER SITE")


class Target(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        other = URLS["other"]
        if self.path == "/away":
            self.send_response(302)
            self.send_header("Location", other + "/via-redirect")
            self.end_headers()
            return
        body = {
            "/": f"<title>target</title><p>in scope</p><img src='{other}/pixel.gif'>"
                 f"<script>fetch('{other}/api').catch(() => {{}})</script>",
            "/redirect-sub": "<title>rs</title><script>fetch('/away').catch(() => {})</script>",
        }.get(self.path, "<title>t</title>ok")
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(body.encode())


@pytest.fixture(scope="module")
def sites():
    servers = []
    for name, handler in (("target", Target), ("other", Other)):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        URLS[name] = f"http://127.0.0.1:{srv.server_address[1]}"
        servers.append(srv)
    yield URLS["target"], URLS["other"]
    for srv in servers:
        srv.shutdown()


@pytest.fixture
def run(cfg, ctx, sites, monkeypatch, approver):
    monkeypatch.setattr(B, "check_url", lambda url, resolver=None: local_checked(url))
    monkeypatch.setattr(B._Guard, "allowed", lambda self, url: (True, ""))  # both sites count as public
    cfg.enable_browser = True
    cfg.approve_page_scripts = False
    approver.default = True
    S.activate(S.from_dict({"active": True, "name": "browser test", "targets": [sites[0]], "max_requests": 40}))
    tools = build_tools(cfg)[0]
    yield lambda tool, **a: dispatch(tools, tool, json.dumps(a), ctx)
    B.close_session(ctx)


def test_out_of_scope_resources_navigation_redirects_and_replays_are_blocked(run, sites, ctx):
    target, other = sites
    before = len(OTHER_HITS)
    out, ok = run("browser_open", url=target + "/")
    assert ok and "in scope" in out
    assert "outside the assessment scope" in out                     # the img and fetch to OTHER, reported
    out, ok = run("browser_open", url=other + "/")                   # the agent aiming at OTHER
    assert not ok and "outside the assessment scope" in out
    run("browser_open", url=target + "/redirect-sub")                # target redirects a fetch to OTHER
    run("browser_action", action="wait")
    assert any("/via-redirect" in u and "egress check" in why for u, why in ctx.browser.guard.blocked)
    out, ok = run("browser_replay", url=other + "/api")
    assert "outside the assessment scope" in out
    assert OTHER_HITS[before:] == []


def test_budget_exhaustion_stops_the_browser(run, sites):
    S.active().max_requests = 2
    run("browser_open", url=sites[0] + "/plain")
    run("browser_open", url=sites[0] + "/plain")
    out, ok = run("browser_open", url=sites[0] + "/plain")
    assert not ok and "budget is used up" in out
    S.active().resume()
    out, ok = run("browser_open", url=sites[0] + "/after-resume")
    assert ok and "Title: t" in out, out
