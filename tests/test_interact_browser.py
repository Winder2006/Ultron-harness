"""Interaction tools (tabs, history, mouse/keyboard verbs, uploads, emulation, watch, replay) in a real headless
browser against a local test site."""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("playwright")

from agent_harness.netguard import BlockedURLError  # noqa: E402
from conftest import local_checked  # noqa: E402
from agent_harness.tools import build_tools, dispatch  # noqa: E402
from agent_harness.tools import browser as B  # noqa: E402

pytestmark = pytest.mark.browser

HOME = """<!doctype html><html><head><title>Home</title></head><body style="height:3000px">
<p id="log">log:</p>
<a id="pop" href="/popup" target="_blank">Open popup</a> <a id="next" href="/b">Next page</a>
<canvas id="cv" width="200" height="100" style="border:1px solid #000"></canvas>
<div id="dbl" style="width:120px;height:30px;background:#ddd">double me</div>
<div id="ctx" style="width:120px;height:30px;background:#eee">right me</div>
<div id="handle" style="position:absolute;left:20px;top:300px;width:40px;height:40px;background:red">drag</div>
<div id="zone" style="position:absolute;left:300px;top:300px;width:120px;height:120px;background:#9f9">zone</div>
<input id="txt"> <input type="file" id="file">
<button id="mutate">Mutate</button> <button id="call">Call API</button>
<script>
const log = (m) => { document.getElementById('log').textContent += ' ' + m; };
document.getElementById('cv').addEventListener('click', e => log(`canvas@${e.offsetX},${e.offsetY}`));
document.getElementById('dbl').addEventListener('dblclick', () => log('dbl'));
document.getElementById('ctx').addEventListener('contextmenu', e => { e.preventDefault(); log('ctxmenu'); });
let dragging = false;
document.getElementById('handle').addEventListener('mousedown', () => { dragging = true; });
document.addEventListener('mouseup', e => { if (dragging) { dragging = false;
  const z = document.getElementById('zone').getBoundingClientRect();
  if (e.clientX >= z.left && e.clientX <= z.right && e.clientY >= z.top && e.clientY <= z.bottom) log('dropped'); } });
window.addEventListener('wheel', e => log('wheel' + Math.sign(e.deltaY)), {once: true});
document.getElementById('file').addEventListener('change', async e => { const f = e.target.files[0];
  log(`file:${f.name}:${f.size}:${(await f.text()).trim()}`); });
document.getElementById('mutate').addEventListener('click', () => {
  for (let i = 0; i < 3; i++) { const li = document.createElement('li'); li.textContent = 'item ' + i; document.body.appendChild(li); }
  localStorage.setItem('theme', 'dark'); document.cookie = 'seen=1; path=/'; fetch('/api/x?from=mutate'); });
document.getElementById('call').addEventListener('click', () =>
  fetch('/api/echo?n=1', {method: 'POST', headers: {'X-Test': 'a', 'Content-Type': 'application/json'}, body: '{"q":1}'}));
setInterval(() => { if (window.ticking) { const s = document.createElement('span'); s.textContent = 'tick'; document.body.appendChild(s); } }, 300);
</script></body></html>"""


class Site(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, ctype="text/html", code=200, extra=()):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body if isinstance(body, bytes) else body.encode())

    def _echo(self, body=b""):
        q = parse_qs(urlsplit(self.path).query)
        self._send(json.dumps({"method": self.command, "n": q.get("n", [""])[0], "x_test": self.headers.get("X-Test"),
                               "cookie": self.headers.get("Cookie") or "", "body": body.decode()}), "application/json")

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self._send(HOME, extra=[("Set-Cookie", "sid=s1; Path=/")])
        elif path == "/b":
            self._send("<title>B</title><p>page b</p>")
        elif path == "/popup":
            self._send("<title>Popup</title><p>popup page</p>")
        elif path == "/api/echo":
            self._echo()
        else:
            self._send(b'{"ok":true}', "application/json")

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._echo(body)


@pytest.fixture(scope="module")
def site():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture
def env(cfg, ctx, site, monkeypatch):
    port = site.rsplit(":", 1)[1]

    def fake_check(url, resolver=None):
        if f":{port}" not in url:
            raise BlockedURLError("test: treated as internal")
        return local_checked(url)

    monkeypatch.setattr(B, "check_url", fake_check)
    monkeypatch.setattr(B._Guard, "allowed", lambda self, url: (True, "") if f":{port}" in url else (False, "test: internal"))
    cfg.enable_browser = True
    cfg.approve_page_scripts = False
    tools = build_tools(cfg)[0]

    def run(tool, **args):
        return dispatch(tools, tool, json.dumps(args), ctx)

    assert run("browser_open", url=site + "/")[1]
    yield run
    B.close_session(ctx)


def page_log(run) -> str:
    out = run("browser_find", selector="#log")[0]
    return next(l for l in out.splitlines() if "log:" in l)


def test_tabs_from_target_blank_switch_close_and_new(env, site):
    run = env
    out, ok = run("browser_action", action="click", selector="#pop")
    assert ok and "New tabs opened by the page" in out and "tab 1:" in out, out
    out, ok = run("browser_tabs")
    assert ok and "* tab 0:" in out and "tab 1:" in out and "/popup" in out
    out, ok = run("browser_tabs", action="switch", index=1)
    assert ok and "Switched to tab 1" in out and "* tab 1:" in out
    assert "popup page" in run("browser_read")[0]
    out, ok = run("browser_tabs", action="close", index=1)
    assert ok and "Now on tab 0" in out
    out, ok = run("browser_tabs", action="new", url=site + "/b")
    assert ok and "page b" in out and "* tab 1:" in out
    assert not run("browser_tabs", action="switch", index=9)[1]


def test_too_many_tabs_are_closed_and_reported(env):
    run = env
    out, ok = run("browser_run_js", script="for (let i = 0; i < 8; i++) window.open('/b?' + i); 'opened'")
    assert ok and f"more than {B.MAX_TABS} tabs" in out, out
    assert run("browser_tabs")[0].count(" tab ") == B.MAX_TABS


def test_back_forward_reload(env):
    run = env
    run("browser_action", action="click", selector="#next")
    out, ok = run("browser_action", action="back")
    assert ok and "Title: Home" in out
    out, ok = run("browser_action", action="forward")
    assert ok and "page b" in out
    assert run("browser_action", action="reload")[1]


def test_mouse_and_keyboard_verbs(env):
    run = env
    box = run("browser_find", selector="#cv")[0]
    x, y = [int(v) for v in box.split("@(")[1].split()[0].split(",")]
    assert run("browser_action", action="click_at", x=x + 50, y=y + 20)[1]
    assert "canvas@" in page_log(run)
    dbl = next(l for l in run("browser_find", selector="#dbl")[0].splitlines() if "double me" in l).split()[0]
    assert run("browser_action", action="dblclick", ref=dbl)[1]
    assert run("browser_action", action="right_click", selector="#ctx")[1]
    out, ok = run("browser_action", action="drag", selector="#handle", to_selector="#zone")
    assert ok and "dragged from" in out
    assert run("browser_action", action="wheel", dy=400)[1]
    run("browser_action", action="click", selector="#txt")
    assert run("browser_action", action="keys", text="hello")[1]
    log = page_log(run)
    assert "dbl" in log and "ctxmenu" in log and "dropped" in log and "wheel1" in log
    assert "'hello'" in run("browser_inspect", selector="#txt")[0]


def test_upload_always_asks_and_stays_in_the_workspace(env, workspace, approver, tmp_path):
    run = env
    (workspace / "notes.txt").write_text("secret notes")
    out, ok = run("browser_action", action="upload", selector="#file", files="notes.txt")
    assert "DENIED" in out and approver.calls[-1].kind == "upload"  # asked although page scripts don't ask
    assert any("Sends these workspace file(s)" in w for w in approver.calls[-1].warnings)
    approver.answers = [True]
    out, ok = run("browser_action", action="upload", selector="#file", files="notes.txt", watch=True)
    assert ok and "uploaded notes.txt" in out
    run("browser_action", action="wait", text="file:notes.txt")
    assert "file:notes.txt:12:secret notes" in page_log(run)
    calls = len(approver.calls)
    (tmp_path / "outside.txt").write_text("outside")
    os.symlink(tmp_path / "outside.txt", workspace / "link.txt")
    for bad in ("../outside.txt", "/etc/passwd", "link.txt"):
        out, ok = run("browser_action", action="upload", selector="#file", files=bad)
        assert not ok, (bad, out)
    assert len(approver.calls) == calls  # refused before anyone was asked


def test_emulation(env):
    run = env
    out, ok = run("browser_emulate", device="iphone", timezone="Asia/Tokyo", color_scheme="dark")
    assert ok and "390x" in out and "iPhone" in out and "Asia/Tokyo" in out and "dark mode True" in out, out
    assert "touch points 5" in out
    out, ok = run("browser_emulate", locale="de-DE")
    assert ok and "language de-DE" in out
    out, ok = run("browser_emulate", network="slow3g", geolocation="51.5,-0.12", cpu_slowdown=2)
    assert ok and "network slow3g" in out and "geolocation" in out
    out, ok = run("browser_emulate", reset=True)
    assert ok and "1280x900" in out and "dark mode False" in out
    assert not run("browser_emulate", timezone="Mars/Olympus")[1]
    assert not run("browser_emulate")[1]


def test_watch_reports_what_an_action_changed(env):
    run = env
    out, ok = run("browser_action", action="click", selector="#mutate", watch=True)
    changed = out.split("--- What changed ---", 1)[1]
    assert ok and "3 element(s) added" in changed and "item 0" in changed
    assert "+ theme = dark" in changed and "+ seen" in changed and "/api/x?from=mutate" in changed, changed
    run("browser_run_js", script="window.ticking = true; 'on'")
    out, ok = run("browser_watch", seconds=2)
    assert ok and "Watched" in out and "element(s) added" in out and "tick" in out


def test_replay_with_changes_uses_session_cookies_and_the_guard(env, ctx, cfg, approver):
    run = env
    run("browser_action", action="click", selector="#call")
    run("browser_action", action="wait")
    rid = next(l for l in run("browser_network", filter="/api/echo")[0].splitlines() if "/api/echo" in l).split()[0]
    out, ok = run("browser_replay", id=rid, params={"n": "2"}, headers={"X-Test": "b"}, body='{"q":2}')
    assert ok and "Replayed as #" in out and "RESPONSE 200" in out, out
    assert '"n": "2"' in out and '"x_test": "b"' in out and "sid=s1" in out and '{\\"q\\":2}' in out
    new_id = out.split("Replayed as #", 1)[1].split(":")[0]
    assert "replay" in run("browser_network", filter="/api/echo")[0]
    assert "RESPONSE 200" in run("browser_request", id=new_id)[0]
    out, ok = run("browser_replay", url="http://10.0.0.1/admin")
    assert not ok and "Blocked" in out
    cfg.approve_page_scripts = True
    out, ok = run("browser_replay", id=rid)
    assert "DENIED" in out and approver.calls[-1].kind == "page_js"



def test_uploads_still_ask_in_auto_mode(env, workspace, approver, cfg):
    cfg.approval_mode = "auto"
    (workspace / "notes.txt").write_text("secret notes")
    out, ok = env("browser_action", action="upload", selector="#file", files="notes.txt")
    assert "DENIED" in out and approver.calls[-1].kind == "upload"
