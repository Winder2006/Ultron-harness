"""Runtime-understanding tools (browser_app_state, browser_coverage, browser_trace) against a local test site."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("playwright")

from agent_harness.netguard import BlockedURLError  # noqa: E402
from conftest import local_checked  # noqa: E402
from agent_harness.tools import build_tools, dispatch  # noqa: E402
from agent_harness.tools import browser as B  # noqa: E402

pytestmark = pytest.mark.browser

PAGE = """<!doctype html><html><head><title>State</title><link rel="stylesheet" href="/s.css">
<script id="__NEXT_DATA__" type="application/json">{"buildId":"b42","page":"/shop","props":{"pageProps":{"sku":"X-1"}}}</script>
</head><body><div id="root"></div><button id="buy">Buy</button><p id="out"></p>
<script src="/app.js"></script></body></html>"""
APP_JS = b"""window.APP_CONFIG = {api: '/v2', flags: {beta: true}, retries: 3};
window.APP = {compute: function compute(a, b) { return a * b; }};
function signRequest(body) { return btoa(body + ':salt'); }
function usedFn() { return 1; }
function unusedFn() { return 2; }
document.getElementById('buy').addEventListener('click', function onBuy() {
  usedFn();
  localStorage.setItem('last', 'buy');
  document.cookie = 'clicked=1; path=/';
  fetch('/api/order', {method: 'POST', headers: {'X-Sig': signRequest('order')}, body: '{"n":1}'});
});
// a fake React root with a Redux-like store, as react-redux's <Provider store> leaves it
const store = {getState: () => ({user: {name: 'ada'}, cart: [1, 2]})};
document.getElementById('root').__reactContainer$t = {memoizedProps: {}, child: {memoizedProps: {store}, child: null, sibling: null}, sibling: null};
"""


class Site(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        routes = {"/": (PAGE.encode(), "text/html"), "/app.js": (APP_JS, "application/javascript"),
                  "/s.css": (b"button{color:red}.never{color:blue}", "text/css")}
        self._send(*routes.get(self.path, (b"{}", "application/json")))

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._send(b'{"ok":true}', "application/json")


@pytest.fixture(scope="module")
def site():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture
def env(cfg, ctx, site, monkeypatch):
    port = site.rsplit(":", 1)[1]
    monkeypatch.setattr(B, "check_url", lambda url, resolver=None: local_checked(url) if f":{port}" in url else (_ for _ in ()).throw(BlockedURLError("x")))
    monkeypatch.setattr(B._Guard, "allowed", lambda self, url: (True, "") if f":{port}" in url else (False, "test: internal"))
    cfg.enable_browser = True
    cfg.approve_page_scripts = False
    tools = build_tools(cfg)[0]

    def run(tool, **args):
        return dispatch(tools, tool, json.dumps(args), ctx)

    assert run("browser_open", url=site + "/")[1]
    yield run
    B.close_session(ctx)


def test_app_state_lists_globals_and_framework_state(env):
    run = env
    run("browser_find", selector="button")  # creates the harness's own (hidden) __ultronRefs registry
    out, ok = run("browser_app_state")
    assert ok and "APP_CONFIG  [object]" in out and "signRequest  [function]" in out, out
    assert "redux: object with 2 key(s): user, cart" in out and "next: object" in out
    assert "__ultron" not in out and "localStorage" not in out.split("--- Framework state")[0]  # browser built-ins excluded
    out, ok = run("browser_app_state", path="APP_CONFIG.flags")
    assert ok and '"beta": true' in out
    out, ok = run("browser_app_state", path="redux")
    assert ok and '"name": "ada"' in out
    out, ok = run("browser_app_state", path="next")
    assert ok and '"sku": "X-1"' in out
    out, ok = run("browser_app_state", path="APP_CONFIG.nope.deeper")
    assert not ok and "nothing at" in out


def test_coverage_shows_which_functions_ran(env):
    run = env
    assert not run("browser_coverage", action="stop")[1]
    out, ok = run("browser_coverage", action="start", reload=True)
    assert ok and "reloaded" in out
    run("browser_action", action="click", selector="#buy")
    out, ok = run("browser_coverage", action="stop")
    ran = out.split("--- Functions that ran", 1)[1].split("\n---", 1)[0]
    assert ok and "usedFn  ×1" in ran and "onBuy" in ran and "signRequest" in ran and "unusedFn" not in ran, out
    assert "app.js:" in out and "of" in out
    assert "s.css: 1 rule(s) used, 17 of 35 bytes" in out, out  # "button{color:red}" of the 35-byte sheet


def test_trace_records_calls_with_arguments_results_and_stacks(env, ctx):
    run = env
    out, ok = run("browser_trace", action="start", targets="fetch, btoa, Storage.prototype.setItem, document.cookie, APP.compute, no.such.fn")
    assert ok and "Tracing: fetch, btoa" in out and "Not found (skipped): no.such.fn" in out, out
    run("browser_action", action="click", selector="#buy")
    run("browser_run_js", script="APP.compute(6, 7)")
    out, ok = run("browser_trace", action="read")
    assert ok and 'btoa("order:salt")  -> "b3JkZXI6c2FsdA=="' in out, out
    calls = out.split("btoa(", 1)[1].split("\n[", 1)[0]
    first = calls.splitlines()[1].strip()
    assert first.startswith("at signRequest") and "at HTMLButtonElement.onBuy" in calls  # stack starts at the caller
    assert "eval at evaluate" not in out  # the tracer's own frames are hidden
    assert 'fetch("/api/order", {"method": "POST", "headers": {"X-Sig":' in out and "[Response 200 " in out
    assert "Storage.prototype.setItem(\"last\", \"buy\")" in out
    assert "document.cookie=(\"clicked=1; path=/\")" in out and "APP.compute(6, 7)  -> 42" in out
    assert "0 new call(s)" in run("browser_trace", action="read")[0]
    out, ok = run("browser_trace", action="stop")
    assert ok and "restored" in out
    assert '"native"' in run("browser_run_js", script="String(fetch).includes('native code') ? 'native' : 'wrapped'")[0]


def test_trace_can_persist_across_page_loads(env):
    run = env
    assert run("browser_trace", action="start", targets="atob", persist=True)[1]
    run("browser_action", action="reload")
    run("browser_run_js", script="atob('aGk=')")
    out, ok = run("browser_trace", action="read")
    assert ok and 'atob("aGk=")  -> "hi"' in out, out
    run("browser_trace", action="stop")
    run("browser_action", action="reload")
    out, ok = run("browser_trace", action="read")
    assert not ok and "no trace is running" in out


def test_trace_follows_page_script_approval(env, cfg, approver):
    run = env
    cfg.approve_page_scripts = True
    out, ok = run("browser_trace", action="start")
    assert "DENIED" in out and approver.calls[-1].kind == "page_js"
    out, ok = run("browser_trace", action="read")
    assert not ok and "no trace is running" in out
