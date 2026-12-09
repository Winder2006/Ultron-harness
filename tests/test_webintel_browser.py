"""Web-intelligence tools in a real headless browser against a local test site (no internet needed)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("playwright")

from agent_harness.loop import Agent  # noqa: E402
from agent_harness.netguard import BlockedURLError  # noqa: E402
from conftest import local_checked  # noqa: E402
from agent_harness.tools import build_tools, dispatch  # noqa: E402
from agent_harness.tools import browser as B  # noqa: E402

from conftest import FakeClient  # noqa: E402

pytestmark = pytest.mark.browser

INDEX = """<!doctype html><html><head><title>Shop</title><link rel="stylesheet" href="/style.css"></head>
<body><h1>Shop</h1><input id="q" name="q" placeholder="Search"><button id="go">Go</button>
<p id="out">idle</p><a href="/about">About</a>
<script>localStorage.setItem('cart', 'eyJhbGciOiJub25lIn0.eyJpdGVtcyI6M30.'); window.APP_VERSION = '2.1';</script>
<script src="/static/app.min.js"></script><script src="/static/evil.js"></script></body></html>"""
EVIL_JS = b"var x=1;\n//# sourceMappingURL=http://127.0.0.1:9/secret.map\n"  # map on a blocked address
APP_JS = (b"(function(){var b=document.getElementById('go');b.addEventListener('click',function(){"
          b"fetch('/api/users/42?expand=1').then(function(r){return r.json()}).then(function(d){"
          b"document.getElementById('out').textContent=d.name;fetch('/api/login',{method:'POST',"
          b"headers:{'Content-Type':'application/json'},body:JSON.stringify({user:'demo',password:'x'})})})})})();\n"
          b"//# sourceMappingURL=app.min.js.map\n")
SOURCE_MAP = json.dumps({
    "version": 3, "file": "app.min.js",
    "sources": ["webpack:///./src/app.js", "webpack:///../../../../etc/evil.js", "webpack:///./src/nocontent.js"],
    "sourcesContent": ["// original app source\nexport function start() { return 1 }\n", "// traversal attempt\n", None],
    "mappings": ""}).encode()


class Site(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype, extra=()):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self._send(200, INDEX.encode(), "text/html", [
                ("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'"),
                ("Set-Cookie", "sid=abc123; Path=/"), ("Server", "TestServer/1.0")])
        elif self.path == "/style.css":
            self._send(200, b"body{margin:0;color:#333}h1{font-size:2em}", "text/css")
        elif self.path == "/static/app.min.js":
            self._send(200, APP_JS, "application/javascript")
        elif self.path == "/static/evil.js":
            self._send(200, EVIL_JS, "application/javascript")
        elif self.path == "/static/app.min.js.map":
            self._send(200, SOURCE_MAP, "application/json")
        elif self.path.startswith("/api/users/42"):
            self._send(200, b'{"id":42,"name":"Ada","roles":["admin"]}', "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        self._send(401, b'{"error":"invalid credentials"}', "application/json")


@pytest.fixture(scope="module")
def site():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture
def env(cfg, ctx, site, monkeypatch, workspace):
    port = site.rsplit(":", 1)[1]

    def fake_check(url, resolver=None):
        if f":{port}" not in url:
            raise BlockedURLError("test: treated as internal")
        return local_checked(url)

    monkeypatch.setattr(B, "check_url", fake_check)
    monkeypatch.setattr(B._Guard, "allowed", lambda self, url: (True, "") if f":{port}" in url
                        else (False, "test: treated as internal"))
    cfg.enable_browser = True
    cfg.approve_page_scripts = False
    tools = build_tools(cfg)[0]

    def run(tool, **args):
        return dispatch(tools, tool, json.dumps(args), ctx)

    assert run("browser_open", url=site + "/")[1]
    yield run, tools
    B.close_session(ctx)


def test_page_tools_only_offered_while_a_page_is_open(cfg, ctx, site, monkeypatch):
    cfg.enable_browser = True
    tools = build_tools(cfg)[0]
    agent = Agent(cfg, FakeClient([]), tools, ctx)
    names = lambda: {s["function"]["name"] for s in agent.current_schemas()}  # noqa: E731
    assert "browser_open" in names() and "browser_sources" not in names() and "decode" in names()
    monkeypatch.setattr(B, "check_url", lambda url, resolver=None: local_checked(url))
    monkeypatch.setattr(B._Guard, "allowed", lambda self, url: (True, ""))
    dispatch(tools, "browser_open", json.dumps({"url": site + "/"}), ctx)
    try:
        assert {"browser_sources", "browser_network", "browser_action", "browser_security"} <= names()
    finally:
        B.close_session(ctx)
    assert "browser_sources" not in names()


def test_sources_view_and_save(env, workspace):
    run, _ = env
    out, ok = run("browser_sources")
    assert ok and "app.min.js" in out and "[source map]" in out and "inline:0" in out and "style.css" in out
    app_id = [l for l in out.splitlines() if "app.min.js" in l][0].split("#")[1].split()[0]
    out, ok = run("browser_view_source", target=app_id)
    assert ok and out.count("\n") > 10 and "addEventListener" in out  # beautified onto many lines
    out, ok = run("browser_view_source", target="html", search="localStorage")
    assert ok and "match(es)" in out and "localStorage.setItem" in out
    out, ok = run("browser_view_source", target="inline:0", save=True)
    assert ok and "Saved to workspace: sources/127.0.0.1/inline-0.js" in out
    assert (workspace / "sources" / "127.0.0.1" / "inline-0.js").exists()


def test_sourcemaps_recover_originals_safely(env, workspace, tmp_path):
    run, _ = env
    out, ok = run("browser_sourcemaps")
    assert ok and "3 sources listed, 2 recovered, 1 without embedded content" in out
    evil_line = [l for l in out.splitlines() if "secret.map" in l][0]
    assert "could not load" in evil_line and "Blocked" in evil_line  # source maps go through the address guard
    original = workspace / "sources" / "127.0.0.1" / "_original" / "src" / "app.js"
    assert original.read_text().startswith("// original app source")
    written = [p for p in workspace.rglob("*") if p.is_file()]
    assert all(workspace in p.parents for p in written)          # nothing outside the workspace
    assert not (tmp_path / "etc").exists()
    assert any(p.name == "evil.js" and "__up__" in str(p) for p in written)  # traversal neutralised


def test_network_request_and_api_map(env):
    run, _ = env
    run("browser_action", action="type", selector="#q", text="ada")
    out, ok = run("browser_action", action="click", selector="#go")
    assert ok and "Done: click #go" in out
    run("browser_action", action="wait", text="Ada")
    run("browser_action", action="wait")  # network idle: the POST is sent only after the first response arrives
    out, ok = run("browser_network", filter="/api/")
    assert ok and "/api/users/42?expand=1" in out and "POST" in out
    assert "cache is disabled" in out  # so the model doesn't draw caching conclusions
    post_id = [l for l in out.splitlines() if "POST" in l][0].split()[0]
    out, ok = run("browser_request", id=post_id)
    assert ok and '"user": "demo"' in out and "RESPONSE 401" in out and "invalid credentials" in out
    assert out.startswith("<untrusted_web_content") and out.rstrip().endswith("</untrusted_web_content>")
    out, ok = run("browser_api_map")
    assert ok and "GET    /api/users/{n}" in out and "query: expand" in out and "body: password, user" in out


def test_page_map_storage_security_and_har(env, workspace):
    run, _ = env
    out, ok = run("browser_page_map")
    assert ok and "selector: #go" in out and "selector: #q" in out and "heading" in out.lower()
    out, ok = run("browser_storage")
    assert ok and "sid = abc123" in out and "cart = eyJ" in out and "SameSite" in out
    out, ok = run("browser_security")
    assert ok and "✓ content-security-policy" in out and "sid (from 127.0.0.1): missing secure" in out
    disclosure = out.split("--- Version / platform disclosure ---", 1)[1].split("\n---", 1)[0]
    assert "server:" in disclosure and ("TestServer/1.0" in disclosure or "BaseHTTP" in disclosure)
    # (Python's test server adds its own Server header alongside ours; either value proves the check works.)
    out, ok = run("browser_export_har", name="shop")
    har = json.loads((workspace / "har" / "shop.har").read_text())
    urls = [e["request"]["url"] for e in har["log"]["entries"]]
    assert ok and len(urls) >= 3 and any(u.endswith("/static/app.min.js") for u in urls)
