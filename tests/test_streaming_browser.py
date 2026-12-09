"""Streaming through the browser's egress proxy: server-sent events and streamed fetch reach the page while the
response is still open, and redirects the browser follows itself are still checked hop by hop.

Each stream sends its first part, then blocks until the test has seen that part in the page. If anything on the
way buffered whole responses, the page could never see the first part and the test would time out."""
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("playwright")

from agent_harness.netguard import BlockedURLError  # noqa: E402
from agent_harness.tools import build_tools, dispatch  # noqa: E402
from agent_harness.tools import browser as B  # noqa: E402
from conftest import local_checked  # noqa: E402

pytestmark = pytest.mark.browser

RELEASE = {"sse": threading.Event(), "stream": threading.Event()}
SECRET_HITS: list[str] = []
PAGE = """<title>stream</title><p id=s>-</p><p id=f>-</p><script>
window.sse = []; window.chunks = [];
const es = new EventSource('/sse'); es.onmessage = e => { sse.push(e.data); if (e.data === 'second') es.close(); };
fetch('/stream').then(async r => { const rd = r.body.getReader();
  for (;;) { const {done, value} = await rd.read(); if (done) break; chunks.push(new TextDecoder().decode(value)); } });
</script>"""


class Secret(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        SECRET_HITS.append(self.path)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"SECRET")


class Site(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    secret = ""

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/sse":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(b"data: first\n\n")
            self.wfile.flush()
            RELEASE["sse"].wait(20)
            self.wfile.write(b"data: second\n\n")
            self.wfile.flush()
            self.close_connection = True
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for part, wait in ((b"part-one", True), (b"part-two", False)):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(part), part))
                self.wfile.flush()
                if wait:
                    RELEASE["stream"].wait(20)
            self.wfile.write(b"0\r\n\r\n")
        elif self.path == "/to-secret":
            self.send_response(302)
            self.send_header("Location", self.secret + "/via-redirect")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/sub-to-secret":
            body = b"<title>sub</title><img src='/to-secret'><script>fetch('/to-secret').catch(() => {})</script>"
            self._send(body)
        else:
            self._send(PAGE.encode())

    def _send(self, body):
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def site():
    sec = ThreadingHTTPServer(("127.0.0.1", 0), Secret)
    Site.secret = f"http://127.0.0.1:{sec.server_address[1]}"
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Site)
    for s in (sec, srv):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", Site.secret
    for e in RELEASE.values():
        e.set()
    srv.shutdown()
    sec.shutdown()


@pytest.fixture
def run(cfg, ctx, site, monkeypatch):
    port = site[0].rsplit(":", 1)[1]
    ok = lambda url: f":{port}" in url  # noqa: E731

    def fake_check(url, resolver=None):
        if not ok(url):
            raise BlockedURLError("test: treated as internal")
        return local_checked(url)

    monkeypatch.setattr(B, "check_url", fake_check)
    monkeypatch.setattr(B._Guard, "allowed", lambda self, url: (True, "") if ok(url) else (False, "test: internal"))
    cfg.enable_browser = True
    cfg.approve_page_scripts = False
    tools = build_tools(cfg)[0]
    yield lambda tool, **a: dispatch(tools, tool, json.dumps(a), ctx)
    B.close_session(ctx)


def _wait_for(run, expr, timeout_ms=8000):
    out, ok = run("browser_run_js", script=f"""
        const t0 = Date.now();
        while (!({expr}) && Date.now() - t0 < {timeout_ms}) await new Promise(r => setTimeout(r, 50));
        return {expr};""")
    return ok and "Result:\ntrue" in out


def test_event_stream_and_streamed_fetch_arrive_while_the_response_is_still_open(run, site):
    for e in RELEASE.values():
        e.clear()
    run("browser_open", url=site[0] + "/")
    try:
        # The server is holding both responses open: these parts can only be in the page if they were streamed.
        assert _wait_for(run, "sse.length === 1 && sse[0] === 'first'"), "server-sent event was held back"
        assert _wait_for(run, "chunks.join('').includes('part-one') && !chunks.join('').includes('part-two')"), \
            "streamed fetch was held back"
    finally:
        for e in RELEASE.values():
            e.set()
    assert _wait_for(run, "sse.includes('second') && chunks.join('').includes('part-two')")
    net = run("browser_network")[0]
    assert "/sse" in net and "/stream" in net  # still captured for the network inspector


def test_redirects_the_browser_follows_itself_are_checked_at_every_hop(run, site, ctx):
    before = len(SECRET_HITS)
    out, ok = run("browser_open", url=site[0] + "/to-secret")       # main-frame navigation
    assert not ok and "egress check" in out, out
    run("browser_open", url=site[0] + "/sub-to-secret")             # image and fetch subresources
    run("browser_action", action="wait")
    assert SECRET_HITS[before:] == []
    blocked = [u for u, why in ctx.browser.guard.blocked if "egress check" in why]
    assert any("/via-redirect" in u for u in blocked), ctx.browser.guard.blocked


def test_the_proxy_goes_away_with_the_session(run, site, ctx):
    run("browser_open", url=site[0] + "/sub-to-secret")
    port = ctx.browser._proxy.port
    proxy_cfg = ctx.browser._proxy.playwright_proxy
    assert proxy_cfg["bypass"] == "<-loopback>" and proxy_cfg["password"]
    run("browser_close")
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
