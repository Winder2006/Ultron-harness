"""Headless browser safety, against local HTTP servers (no internet needed).

PUBLIC is a local server the guard is told to treat as public; SECRET stands in for an internal service the
guard must block. SECRET records every request it receives, so "nothing reached it" is checked directly.
"""
import json
import os
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("playwright")

from agent_harness.netguard import BlockedURLError  # noqa: E402
from conftest import local_checked  # noqa: E402
from agent_harness.tools import build_tools, dispatch  # noqa: E402
from agent_harness.tools import browser as B  # noqa: E402

pytestmark = pytest.mark.browser


def _server(handler_cls):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


@pytest.fixture(scope="module")
def servers():
    hits = []

    class Secret(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"<html><body>SECRET INTERNAL DATA</body></html>")

    secret_srv, SEC = _server(Secret)

    class Public(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _html(self, body):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(body.encode())

        def do_GET(self):
            pub = f"http://127.0.0.1:{self.server.server_address[1]}"
            redirects = {
                "/one-hop": SEC + "/s1", "/hop1": pub + "/hop2", "/hop2": SEC + "/s2",
                "/good1": pub + "/good2", "/good2": pub + "/final",
                "/img1": pub + "/img2", "/img2": SEC + "/s-img", "/frame1": pub + "/frame2", "/frame2": SEC + "/s-frame",
            }
            if self.path in redirects:
                self.send_response(302)
                self.send_header("Location", redirects[self.path])
                self.end_headers()
            elif self.path == "/subresources":
                self._html(f"<p>sub</p><img src='{pub}/img1'><iframe src='{pub}/frame1'></iframe>"
                           f"<script>fetch('{SEC}/s-fetch').catch(()=>{{}}); new Image().src='{SEC}/s-pixel';</script>")
            elif self.path == "/final":
                self._html("<p>public final page</p>")
            else:
                self._html("<html><head><title>Public</title></head><body><p>public page</p>"
                           f"<a href='{pub}/final'>next</a></body></html>")

    public_srv, PUB = _server(Public)
    yield PUB, SEC, hits
    public_srv.shutdown()
    secret_srv.shutdown()


@pytest.fixture
def browser_env(cfg, ctx, servers, monkeypatch):
    PUB, SEC, hits = servers
    port = PUB.rsplit(":", 1)[1]

    def fake_check(url, resolver=None):
        if f":{port}" not in url:
            raise BlockedURLError("test: treated as internal")
        return local_checked(url)

    monkeypatch.setattr(B, "check_url", fake_check)
    monkeypatch.setattr(B._Guard, "allowed", lambda self, url: (True, "") if f":{port}" in url
                        else (False, "test: treated as internal"))
    cfg.enable_browser = True
    tools = build_tools(cfg)[0]
    yield tools, PUB, SEC, hits
    B.close_session(ctx)


def run(tools, ctx, name, **args):
    return dispatch(tools, name, json.dumps(args), ctx)


@pytest.mark.parametrize("path", ["/one-hop", "/hop1", "/subresources"])
def test_redirect_and_subresource_chains_never_reach_blocked_server(browser_env, ctx, path):
    tools, PUB, SEC, hits = browser_env
    before = len(hits)
    out, ok = run(tools, ctx, "browse", url=PUB + path)
    assert hits[before:] == [], f"blocked server was reached: {hits[before:]}"
    assert "SECRET INTERNAL DATA" not in out
    assert "blocked" in out.lower()


def test_legitimate_redirect_chain_is_followed(browser_env, ctx):
    tools, PUB, _, _ = browser_env
    out, ok = run(tools, ctx, "browse", url=PUB + "/good1")
    assert ok and "public final page" in out
    assert f"Redirect chain: {PUB}/good1 -> {PUB}/good2 -> {PUB}/final" in out


def test_denied_script_does_not_run(browser_env, ctx, approver):
    tools, PUB, _, _ = browser_env
    assert run(tools, ctx, "browser_open", url=PUB + "/")[1]
    approver.answers = [False]
    out, _ = run(tools, ctx, "browser_run_js", script="window.__pwned = 1")
    assert "DENIED" in out
    assert approver.calls[-1].kind == "page_js" and approver.calls[-1].where.startswith(PUB)
    approver.answers = [True]
    out, ok = run(tools, ctx, "browser_run_js", script="typeof window.__pwned")
    assert ok and '"undefined"' in out


def test_scripts_run_without_asking_when_approval_off(browser_env, ctx, cfg, approver, shown):
    tools, PUB, _, _ = browser_env
    cfg.approve_page_scripts = False
    run(tools, ctx, "browser_open", url=PUB + "/")
    out, ok = run(tools, ctx, "browser_run_js", script="document.title")
    assert ok and '"Public"' in out
    assert approver.calls == []
    assert shown and shown[-1][0] == "page_js" and shown[-1][2] == "document.title"


def test_approved_script_result_and_navigation(browser_env, ctx, approver):
    tools, PUB, _, _ = browser_env
    run(tools, ctx, "browser_open", url=PUB + "/")
    approver.answers = [True, True]
    out, ok = run(tools, ctx, "browser_run_js", script="$$('a').length")
    assert ok and "Result:\n1" in out
    out, ok = run(tools, ctx, "browser_run_js", script="document.querySelector('a').click(); 'clicked'")
    assert ok and f"Current URL: {PUB}/final" in out


def test_script_cannot_reach_blocked_address(browser_env, ctx, approver):
    tools, PUB, SEC, hits = browser_env
    run(tools, ctx, "browser_open", url=PUB + "/")
    before = len(hits)
    approver.answers = [True]
    out, ok = run(tools, ctx, "browser_run_js",
                  script=f"const r = await fetch('{SEC}/from-script').then(r => r.text()).catch(e => 'failed');\nreturn r")
    assert hits[before:] == []
    assert "SECRET INTERNAL DATA" not in out and '"failed"' in out


def _freeze(session):
    """Simulate a hung browser: SIGSTOP every Chromium process of this session. Returns the pids."""
    pids = session._process_tree()
    assert pids, "no Chromium processes found for the session"
    for pid in pids:
        os.kill(pid, signal.SIGSTOP)
    return pids


def _alive(pid):
    try:
        os.kill(pid, signal.SIGCONT)  # never leave anything frozen behind, even if a test fails
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"  # zombies are dead, just not reaped yet
    except (ProcessLookupError, OSError):
        return False


def _gone(pids, wait=3.0):
    """True once none of `pids` is alive (SIGKILL is asynchronous, so poll briefly)."""
    end = time.monotonic() + wait
    while True:
        if not any(_alive(p) for p in pids):
            return True
        if time.monotonic() > end:
            return False
        time.sleep(0.1)


def test_frozen_browser_read_is_stopped_and_session_recovers(browser_env, ctx, monkeypatch):
    tools, PUB, _, _ = browser_env
    assert run(tools, ctx, "browser_open", url=PUB + "/")[1]
    monkeypatch.setattr(B, "READ_DEADLINE_S", 2)
    pids = _freeze(ctx.browser)
    start = time.monotonic()
    out, ok = run(tools, ctx, "browser_read")
    assert not ok and "stopped responding" in out and time.monotonic() - start < 2 + 10
    assert _gone(pids)
    assert run(tools, ctx, "browser_open", url=PUB + "/")[1]


def test_hard_limit_catches_a_hang_the_browser_watchdog_misses(browser_env, ctx, cfg, monkeypatch):
    """Defence in depth: with the browser's own watchdog effectively off, the dispatch watchdog still ends the
    call, the session is discarded without talking to Playwright again, and a new session works."""
    tools, PUB, _, _ = browser_env
    assert run(tools, ctx, "browser_open", url=PUB + "/")[1]
    monkeypatch.setattr(B, "READ_DEADLINE_S", 999)
    cfg.tool_timeout = 2
    session = ctx.browser
    pids = _freeze(session)
    start = time.monotonic()
    out, ok = run(tools, ctx, "browser_read")
    assert not ok and "did not finish within 2s" in out and "browser_open" in out
    assert time.monotonic() - start < 2 + 4
    assert ctx.browser is None and _gone(pids)
    assert session._process_tree() == []
    cfg.tool_timeout = 300
    assert run(tools, ctx, "browser_open", url=PUB + "/")[1]  # Playwright still usable afterwards


def test_ctrl_c_during_a_frozen_browser_call_leaves_browsing_usable(browser_env, ctx, cfg, monkeypatch):
    """Ctrl+C mid-Playwright-call used to leave asyncio marked as running, so every later browser_open failed.
    The interrupt handler now abandons the session (no Playwright calls) and clears that state."""
    from agent_harness.loop import Agent
    from conftest import FakeClient

    tools, PUB, _, _ = browser_env
    agent = Agent(cfg, FakeClient([]), tools, ctx)
    assert run(tools, ctx, "browser_open", url=PUB + "/")[1]
    monkeypatch.setattr(B, "READ_DEADLINE_S", 999)
    cfg.tool_timeout = 0  # the dispatch watchdog would use SIGALRM itself; here SIGALRM plays the user's Ctrl+C
    pids = _freeze(ctx.browser)

    def ctrl_c(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGALRM, ctrl_c)
    signal.setitimer(signal.ITIMER_REAL, 1.5)
    try:
        with pytest.raises(KeyboardInterrupt):
            run(tools, ctx, "browser_read")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    start = time.monotonic()
    agent.abandon_browser()  # what the Ctrl+C handler in __main__ does
    assert time.monotonic() - start < 3  # immediate: no waiting on the frozen browser to close politely
    assert ctx.browser is None and _gone(pids)
    assert run(tools, ctx, "browser_open", url=PUB + "/")[1]


def test_closing_a_frozen_browser_is_bounded(browser_env, ctx, monkeypatch):
    tools, PUB, _, _ = browser_env
    assert run(tools, ctx, "browser_open", url=PUB + "/")[1]
    monkeypatch.setattr(B, "CLOSE_DEADLINE_S", 2)
    session = ctx.browser
    pids = _freeze(session)
    start = time.monotonic()
    B.close_session(ctx)
    assert time.monotonic() - start < 2 + 6
    assert _gone(pids) and session._process_tree() == []


def test_script_infinite_loop_is_stopped(browser_env, ctx, approver):
    tools, PUB, _, _ = browser_env
    run(tools, ctx, "browser_open", url=PUB + "/")
    approver.answers = [True]
    out, ok = run(tools, ctx, "browser_run_js", script="while (true) {}")
    assert not ok and "stopped" in out
    out, ok = run(tools, ctx, "browser_read")
    assert not ok and "browser_open" in out  # session was discarded; the model is told to reopen
    assert run(tools, ctx, "browser_open", url=PUB + "/")[1]  # and reopening works
