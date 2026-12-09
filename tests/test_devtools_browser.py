"""DevTools-style tools (browser_find, browser_inspect, browser_search_code, browser_screenshot, element refs,
iframes, shadow DOM, dialogs, request initiators) in a real headless browser against local test sites."""
import base64
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("playwright")

from agent_harness.netguard import BlockedURLError  # noqa: E402
from conftest import local_checked  # noqa: E402
from agent_harness.tools import build_tools, dispatch  # noqa: E402
from agent_harness.tools import browser as B  # noqa: E402

pytestmark = pytest.mark.browser

PAGE = """<!doctype html><html><head><title>Lab</title><link rel="stylesheet" href="/style2.css"></head><body>
<h1>Lab</h1>
<p id="status">ready</p>
<button id="go" class="primary">Load cart</button>
<div style="position:relative;height:60px"><button id="under">Hidden behind</button>
  <div id="overlay" style="position:absolute;left:0;top:0;width:300px;height:60px;background:rgba(0,0,0,.1)"></div></div>
<button id="gone" style="display:none">Invisible</button>
<button id="ask">Delete item</button>
<form action="/login" method="post"><input name="user" value="ada"><input type="password" id="pw" name="pw" value="hunter2secret"></form>
<buy-box></buy-box>
<iframe id="inner" src="/frame" width="300" height="80"></iframe>
<iframe id="other" src="OTHER/xframe" width="300" height="80"></iframe>
<div id="card">Card</div>
<script src="/static/ui.js"></script>
<script>window.inlineMarker = 'INLINE_MARKER_42';</script>
</body></html>"""
UI_JS = b"""function loadCart() {
  return fetch('/api/cart').then(r => r.json()).then(d => { document.getElementById('status').textContent = 'cart:' + d.items; });
}
document.getElementById('go').addEventListener('click', function onGoClick() { loadCart(); });
document.getElementById('ask').addEventListener('click', function () {
  document.getElementById('status').textContent = confirm('Delete?') ? 'deleted' : 'kept';
});
customElements.define('buy-box', class extends HTMLElement {
  connectedCallback() {
    const root = this.attachShadow({mode: 'open'});
    root.innerHTML = '<button class="inner">Buy now</button>';
    root.querySelector('button').addEventListener('click', () => { document.getElementById('status').textContent = 'bought'; });
  }
});
// a fake React fiber, as React attaches to DOM nodes
document.getElementById('card').__reactFiber$test = {type: 'div', memoizedProps: {}, return: {type: function ProductCard() {},
  memoizedProps: {sku: 'X-1', price: 9.5, onBuy: function onBuy() {}}, return: {type: function App() {}, return: null}}};
"""
CSS = b".primary { color: rgb(200, 0, 0); font-weight: 700 }\nh1 { margin: 0 }\n"
FRAME = b"""<!doctype html><body><button id="fb" onclick="document.body.dataset.clicked='yes';this.textContent='Frame clicked'">Frame button</button></body>"""
XFRAME = b"""<!doctype html><body><button id="xb">Cross button</button>
<script>document.getElementById('xb').addEventListener('click', function crossHandler() { this.textContent = 'Cross clicked'; });</script></body>"""


def _server(other_ref):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            routes = {"/": (PAGE.replace("OTHER", other_ref[0]).encode(), "text/html"),
                      "/static/ui.js": (UI_JS, "application/javascript"), "/style2.css": (CSS, "text/css"),
                      "/frame": (FRAME, "text/html"), "/xframe": (XFRAME, "text/html"),
                      "/api/cart": (b'{"items": 3}', "application/json")}
            body, ctype = routes.get(self.path, (b"nf", "text/plain"))
            self._send(body, ctype)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture(scope="module")
def sites():
    other = [""]
    a = _server(other)
    b = _server(other)
    other[0] = f"http://localhost:{b.server_address[1]}"  # a different site: Chromium puts it in its own process
    yield f"http://127.0.0.1:{a.server_address[1]}", other[0]
    a.shutdown()
    b.shutdown()


@pytest.fixture
def env(cfg, ctx, sites, monkeypatch):
    main, other = sites
    ports = {main.rsplit(":", 1)[1], other.rsplit(":", 1)[1]}
    ok = lambda url: any(f":{p}" in url for p in ports)  # noqa: E731

    def fake_check(url, resolver=None):
        if not ok(url):
            raise BlockedURLError("test: treated as internal")
        return local_checked(url)

    monkeypatch.setattr(B, "check_url", fake_check)
    monkeypatch.setattr(B._Guard, "allowed", lambda self, url: (True, "") if ok(url) else (False, "test: internal"))
    cfg.enable_browser = True
    cfg.approve_page_scripts = False
    tools = build_tools(cfg)[0]

    def run(tool, **args):
        return dispatch(tools, tool, json.dumps(args), ctx)

    out, good = run("browser_open", url=main + "/")
    assert good, out
    run("browser_action", action="wait")
    yield run
    B.close_session(ctx)


def ref_for(out: str, needle: str) -> str:
    """The ref of the first element line (starting with e12 / f1e3) that mentions `needle`."""
    for line in out.splitlines():
        first = line.split(maxsplit=1)[0] if line.strip() else ""
        if needle in line and re.fullmatch(r"(f\d+)?e\d+", first):
            return first
    raise AssertionError(f"no element line with {needle!r} in:\n{out}")


def test_find_across_shadow_dom_frames_and_modes(env):
    run = env
    out, ok = run("browser_find", text="Buy now")
    assert ok and "[shadow DOM of <buy-box>]" in out, out
    out, ok = run("browser_find", selector="button.inner")
    assert ok and "1 match(es)" in out and "Buy now" in out
    out, ok = run("browser_find", text="Frame button")
    assert ok and "[frame f" in out and "Frame button" in out
    out, ok = run("browser_find", text="Cross button")
    assert ok and "Cross button" in out and "(cross-origin)" in out
    out, ok = run("browser_find", xpath="//h1")
    assert ok and "e" in ref_for(out, "'Lab'")
    out, ok = run("browser_find", selector="button[")
    assert not ok and "invalid css query" in out
    out, ok = run("browser_find", text="x", selector="y")
    assert not ok and "exactly one" in out


def test_refs_are_stable_and_actions_work_in_shadow_dom_and_frames(env):
    run = env
    first, _ = run("browser_find", text="Buy now")
    again, _ = run("browser_page_map")
    ref = ref_for(first, "Buy now")
    assert ref == ref_for(again, "Buy now")  # same element, same ref
    out, ok = run("browser_action", action="click", ref=ref)
    assert ok, out
    assert "'bought'" in run("browser_find", selector="#status")[0]
    fref = ref_for(run("browser_find", text="Frame button")[0], "Frame button")
    out, ok = run("browser_action", action="click", ref=fref)
    assert ok, out
    assert "Frame clicked" in run("browser_find", text="Frame clicked")[0]
    xref = ref_for(run("browser_find", text="Cross button")[0], "Cross button")
    assert run("browser_action", action="click", ref=xref)[1]
    assert "Cross clicked" in run("browser_find", text="Cross clicked")[0]


def test_page_map_lists_refs_frames_and_layout(env):
    run = env
    out, ok = run("browser_page_map", layout=True)
    assert ok and "Frames:" in out and "selector: #go" in out and "@(" in out
    assert "Buy now" in out and "[shadow DOM of <buy-box>]" in out and "Frame button" in out


def test_inspect_explains_why_elements_cannot_be_clicked(env):
    run = env
    out, ok = run("browser_inspect", selector="#under")
    assert ok and "Interactable: NO" in out and "covered by <div#overlay>" in out, out
    out, ok = run("browser_inspect", selector="#gone")
    assert ok and "display:none" in out
    out, ok = run("browser_find", selector="#under")
    out, ok = run("browser_action", action="click", ref=ref_for(out, "Hidden behind"), timeout_ms=1500)
    assert not ok and "browser_inspect" in out  # the failure points the model at the inspector


def test_inspect_listeners_css_accessibility_and_component(env):
    run = env
    out, ok = run("browser_inspect", selector="#go")
    assert ok, out
    listeners = out.split("--- Event listeners on the element", 1)[1].split("\n---", 1)[0]
    assert "click -> #" in listeners and "ui.js:4:" in listeners and "onGoClick" in listeners
    rules = out.split("--- CSS rules", 1)[1].split("\n---", 1)[0]
    assert ".primary" in rules and "style2.css:1" in rules and "color: rgb(200, 0, 0)" in rules
    assert "role button" in out and "'Load cart'" in out
    again, _ = run("browser_inspect", selector="#go")
    assert "data-ultron-inspect" not in again  # the temporary lookup attribute was removed after the first call
    out, ok = run("browser_inspect", selector="#card")
    assert ok and "--- Component (React) ---" in out and "<ProductCard> in <App>" in out and "X-1" in out
    assert "ƒ onBuy" in out


def test_inspect_inside_a_cross_origin_frame(env):
    run = env
    xref = ref_for(run("browser_find", text="Cross button")[0], "Cross button")
    out, ok = run("browser_inspect", ref=xref)
    assert ok and "[frame f" in out and "crossHandler" in out, out  # snippet of an inline <script> handler
    assert "Window:" not in out  # Playwright's own isolated-world listeners are not shown as the page's


def test_inspect_sees_a_frame_covered_by_the_page_around_it(env):
    run = env
    fref = ref_for(run("browser_find", text="Frame button")[0], "Frame button")
    assert "Interactable: yes" in run("browser_inspect", ref=fref)[0]
    approve = run("browser_run_js", script="const r = document.getElementById('inner').getBoundingClientRect();"
                  "const d = document.createElement('div'); d.id = 'shield';"
                  "d.style.cssText = `position:fixed;left:${r.left}px;top:${r.top}px;width:${r.width}px;"
                  "height:${r.height}px;z-index:9`; document.body.appendChild(d); 'ok'")
    assert approve[1], approve[0]
    out, ok = run("browser_inspect", ref=fref)
    assert ok and "Interactable: NO" in out and "covered at that point by <div#shield>" in out, out


def test_initiator_shows_the_calling_function(env):
    run = env
    run("browser_action", action="click", selector="#go")
    run("browser_action", action="wait", text="cart:3")
    out, ok = run("browser_network", filter="/api/cart")
    assert ok and "<- loadCart @ #" in out and "ui.js:2" in out, out
    rid = next(l for l in out.splitlines() if "/api/cart" in l).split()[0]
    out, ok = run("browser_request", id=rid)
    init = out.split("INITIATOR", 1)[1].split("REQUEST HEADERS", 1)[0]
    assert "type: script" in init and "at loadCart" in init and "at onGoClick" in init


def test_search_code_across_files_inline_and_saved_sources(env, workspace, tmp_path):
    run = env
    saved = workspace / "sources" / "site" / "_original"
    saved.mkdir(parents=True)
    (saved / "app.ts").write_text("export function secretFeatureFlag() {}\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "leak.js").write_text("secretFeatureFlag_OUTSIDE\n")
    os.symlink(outside, workspace / "sources" / "link")      # must not be followed
    os.symlink(outside / "leak.js", saved / "leak.js")
    out, ok = run("browser_search_code", pattern="loadCart")
    assert ok and "ui.js:1:" in out and "ui.js:4:" in out
    assert "INLINE_MARKER_42" in run("browser_search_code", pattern="INLINE_MARKER")[0]
    out, ok = run("browser_search_code", pattern="secretFeatureFlag")
    assert ok and "app.ts:1:" in out and "OUTSIDE" not in out
    out, ok = run("browser_search_code", pattern="(unclosed")
    assert not ok and "invalid regex" in out


def test_dialogs_are_recorded_and_answered_by_policy(env):
    run = env
    out, ok = run("browser_action", action="click", selector="#ask")
    assert ok and "[confirm] 'Delete?' -> dismissed" in out
    assert "'kept'" in run("browser_find", selector="#status")[0]
    out, ok = run("browser_action", action="dialog", text="accept")
    assert ok and "accepted" in out
    out, ok = run("browser_action", action="click", selector="#ask")
    assert ok and "-> accepted" in out
    assert "'deleted'" in run("browser_find", selector="#status")[0]
    assert not run("browser_action", action="dialog", text="maybe")[1]


def test_screenshot_with_marks_is_attached_for_vision_models(env, ctx, cfg):
    run = env
    cfg.vision_enabled = True
    out, ok = run("browser_screenshot")
    assert ok and "attached" in out and "Red boxes mark" in out and "Load cart" in out
    assert len(ctx.attachments) == 1
    img = base64.b64decode(ctx.attachments[0]["data"])
    assert img[:2] == b"\xff\xd8" and ctx.attachments[0]["mime"] == "image/jpeg"
    assert "0 match(es)" in run("browser_find", selector="[data-ultron-overlay]")[0]  # overlay removed
    ctx.attachments.clear()
    eref = ref_for(run("browser_find", selector="#go")[0], "Load cart")
    out, ok = run("browser_screenshot", ref=eref, save=True)
    assert ok and "element" in out and "Saved to workspace: screenshots/" in out and len(ctx.attachments) == 1
    ctx.attachments.clear()
    cfg.vision_enabled = False
    out, ok = run("browser_screenshot")
    assert ok and "doesn't accept images" in out and ctx.attachments == []


def test_password_values_never_reach_the_model(env, ctx, cfg):
    run = env
    cfg.vision_enabled = False
    outputs = [run("browser_page_map")[0], run("browser_find", selector="input")[0],
               run("browser_find", text="hunter2")[0], run("browser_inspect", selector="#pw")[0],
               run("browser_inspect", selector="input[name=user]")[0], run("browser_screenshot")[0]]
    for out in outputs:
        assert "hunter2secret" not in out
    inspected = outputs[3]
    assert "value = '[hidden]'" in inspected and 'value="[hidden]"' in inspected and "Value: '[hidden]'" in inspected
    assert "0 match(es)" in outputs[2]  # text search doesn't match on a password's value either


def test_refs_expire_on_navigation(env, sites):
    run = env
    gone = ref_for(run("browser_find", selector="#ask")[0], "Delete item")
    assert run("browser_run_js", script="document.getElementById('ask').remove(); 'removed'")[1]
    out, ok = run("browser_action", action="click", ref=gone)
    assert not ok and "no longer on the page" in out
    ref = ref_for(run("browser_find", selector="#go")[0], "Load cart")
    run("browser_open", url=sites[0] + "/")
    out, ok = run("browser_action", action="click", ref=ref)
    assert not ok and ("unknown element ref" in out or "no longer on the page" in out)
