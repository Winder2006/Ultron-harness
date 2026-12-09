"""browser_handoff and logged-in sessions against a local site with a real login form. The "visible" window runs
headless here, and the test plays the user by filling the form in it."""
import json
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

import pytest

pytest.importorskip("playwright")

from agent_harness.netguard import BlockedURLError  # noqa: E402
from conftest import local_checked  # noqa: E402
from agent_harness.redact import Redactor  # noqa: E402
from agent_harness.session_log import SessionLog  # noqa: E402
from agent_harness.tools import build_tools, dispatch  # noqa: E402
from agent_harness.tools import browser as B  # noqa: E402
from agent_harness.tools import login as L  # noqa: E402

pytestmark = pytest.mark.browser

SESSION = "SESSIONVALUE123456789"
TOKEN = "TOKENVALUE987654321"
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJ1c2VyIjoiYWRhIn0.sig_sig_sig_123"
PASSWORD = "pw-secret-123"
BIG = "BIGCOOKIE" + "q7Zx" * 50 + "END"        # 212 characters: longer than the storage tool's 120-char cut
ROTATED = "ROTATEDSESSIONVALUE5550123"
IDB_TOKEN = "IDBTOKENVALUE77889900AABB"
SS_TOKEN = "SSTOKENVALUE4433221100ZZ"
DELETES = []
SS_LOGIN = ("<title>SS login</title><button id=ssgo onclick=\"sessionStorage.setItem('auth','" + SS_TOKEN +
            "'); location.href='/ss-account'\">Sign in (session only)</button>")
SS_ACCOUNT = ("<title>SS account</title><h1 id=msg>checking</h1><script>document.getElementById('msg').textContent = "
              "sessionStorage.getItem('auth') === '" + SS_TOKEN + "' ? 'SS Welcome' : 'SS denied';</script>")


class Site(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body=b"", extra=()):
        self.send_response(code)
        self.send_header("Content-Type", "text/html")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body.encode() if isinstance(body, str) else body)

    def _logged_in(self):
        return f"session={SESSION}" in (self.headers.get("Cookie") or "")

    def do_GET(self):
        if self.path == "/login":
            self._send(200, "<title>Login</title><form method=post action=/login><input name=user id=user>"
                            "<input type=password name=password id=pw><button id=go>Sign in</button></form>")
        elif self.path == "/account":
            if not self._logged_in():
                return self._send(302, extra=[("Location", "/login")])
            self._send(200, f"<title>Account</title><h1>Welcome ada</h1><button id=del onclick=\"fetch('/api/delete',"
                            f"{{method:'POST'}})\">Delete account</button><script>localStorage.setItem('jwt','{JWT}')</script>"
                            "<button id=rot onclick=\"fetch('/rotate')\">Refresh session</button>"
                            "<script>const r = indexedDB.open('authdb', 1); r.onupgradeneeded = () => "
                            "r.result.createObjectStore('kv'); r.onsuccess = () => { const tx = r.result.transaction('kv',"
                            f"'readwrite'); tx.objectStore('kv').put({{token: '{IDB_TOKEN}'}}, 'auth'); }};</script>")
        elif self.path == "/rotate":
            self._send(200, "rotated", extra=[("Set-Cookie", f"session={ROTATED}; Path=/; HttpOnly")])
        elif self.path == "/ss-login":
            self._send(200, SS_LOGIN)
        elif self.path == "/ss-account":
            self._send(200, SS_ACCOUNT)
        else:
            self._send(200, "<a href=/account>account</a>")

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
        if self.path == "/login":
            form = parse_qs(body)
            if form.get("user") == ["ada"] and form.get("password") == [PASSWORD]:
                return self._send(302, extra=[("Location", "/account"),
                                              ("Set-Cookie", f"session={SESSION}; Path=/; HttpOnly"),
                                              ("Set-Cookie", f"token={TOKEN}; Path=/"),
                                              ("Set-Cookie", f"big={BIG}; Path=/")])
            return self._send(401, "bad login")
        if self.path == "/api/delete":
            DELETES.append(self._logged_in())
            return self._send(200, "deleted")
        self._send(404)


@pytest.fixture(scope="module")
def site():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def the_user_signs_in(prompt):
    """Plays the human at the visible window: fill the real form and submit it, then 'press Enter'."""
    page = L._handoff_page
    page.goto(page.url.split("/account")[0] + "/login") if "/login" not in page.url else None
    page.fill("#user", "ada")
    page.fill("#pw", PASSWORD)
    page.click("#go")
    page.wait_for_url("**/account")
    return ""


@pytest.fixture
def env(cfg, ctx, site, monkeypatch, tmp_path):
    port = site.rsplit(":", 1)[1]
    ok = lambda url: f":{port}" in url  # noqa: E731

    def fake_check(url, resolver=None):
        if not ok(url):
            raise BlockedURLError("test: treated as internal")
        return local_checked(url)

    for mod in (B, L):
        monkeypatch.setattr(mod, "check_url", fake_check)
    monkeypatch.setattr(B._Guard, "allowed", lambda self, url: (True, "") if ok(url) else (False, "test: internal"))
    monkeypatch.setattr(L, "HANDOFF_HEADLESS", True)
    cfg.enable_browser = True
    cfg.approve_page_scripts = False
    ctx.log = SessionLog(tmp_path / "logs", Redactor([]))
    ctx.ask_user = the_user_signs_in
    tools = build_tools(cfg)[0]

    def run(tool, **args):
        return dispatch(tools, tool, json.dumps(args), ctx)

    yield run
    B.close_session(ctx)
    ctx.log.close()


def test_handoff_needs_a_url_when_no_page_is_open(env):
    out, ok = env("browser_handoff", reason="Sign in")
    assert not ok and "give url" in out


def test_full_handoff_flow(env, ctx, cfg, workspace, site):
    run = env
    out, ok = run("browser_handoff", reason="Sign in to the test shop", url=site + "/account")
    assert ok and "Welcome ada" in out and "handed the browser back" in out, out
    assert ctx.browser.logged_in and ctx.browser.strict and ctx.browser.profile_name == "127.0.0.1"
    path = cfg.profiles_dir / "127.0.0.1.json"
    assert path.exists() and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert workspace not in path.parents  # saved logins are not readable by the file tools
    # The model's session never saw the login form submission: no POST /login, and no password anywhere.
    assert not any(ex["method"] == "POST" and ex["url"].endswith("/login") for ex in ctx.browser.exchanges)
    assert PASSWORD not in out


def test_session_secrets_never_reach_the_model_or_the_log(env, ctx, approver, site, workspace):
    run = env
    run("browser_handoff", reason="Sign in", url=site + "/account")
    outputs = [run("browser_storage")[0], run("browser_network")[0]]
    acct = next(l for l in outputs[1].splitlines() if l.rstrip().endswith("/account")).split()[0]
    outputs.append(run("browser_request", id=acct)[0])
    approver.answers = [True, True]
    outputs.append(run("browser_run_js", script="document.cookie + ' ' + localStorage.getItem('jwt')")[0])
    outputs.append(run("browser_app_state")[0])
    outputs.append(run("browser_export_har", name="logged")[0])
    for out in outputs:
        assert SESSION not in out and TOKEN not in out and JWT not in out, out
    assert "[session secret hidden]" in outputs[0] and "[session secret hidden]" in outputs[3]
    har = (workspace / "har" / "logged.har").read_text()
    assert SESSION not in har and TOKEN not in har
    ctx.log.event("probe", value=f"session={SESSION}")  # defence in depth: the log itself knows the secrets
    ctx.log.close()
    log_text = ctx.log.path.read_text()
    assert SESSION not in log_text and TOKEN not in log_text and PASSWORD not in log_text
    ctx.log = SessionLog(workspace.parent / "logs2", Redactor([]))  # fixture teardown closes it


def test_actions_on_a_logged_in_session_ask_first(env, ctx, cfg, approver, site):
    run = env
    run("browser_handoff", reason="Sign in", url=site + "/account")
    before = len(DELETES)
    out, ok = run("browser_action", action="click", selector="#del")  # page scripts don't ask normally...
    assert "DENIED" in out and len(DELETES) == before
    assert approver.calls[-1].kind == "page_js" and any("LOGGED-IN" in w for w in approver.calls[-1].warnings)
    approver.answers = [True]
    out, ok = run("browser_action", action="click", selector="#del")
    run("browser_action", action="wait")
    assert ok and DELETES[-1] is True  # performed as the logged-in user once approved


def test_saved_profile_reopens_logged_in(env, ctx, site):
    run = env
    run("browser_handoff", reason="Sign in", url=site + "/account")
    B.close_session(ctx)
    out, ok = run("browser_open", url=site + "/account", profile="127.0.0.1")
    assert ok and "Welcome ada" in out and ctx.browser.logged_in
    out, ok = run("browser_open", url=site + "/account", profile="nope")
    assert not ok and "no saved login profile" in out


def test_cancel_no_user_no_display_and_bad_names(env, ctx, cfg, site, monkeypatch):
    run = env
    ctx.ask_user = lambda prompt: "cancel"
    out, ok = run("browser_handoff", reason="Sign in", url=site + "/account")
    assert ok and "cancelled" in out and not (cfg.profiles_dir / "127.0.0.1.json").exists()
    asked = []
    ctx.ask_user = lambda prompt: asked.append(prompt) or ""
    out, ok = run("browser_handoff", reason="Sign in", url=site + "/account", profile="../evil")
    assert not ok and "profile names" in out and asked == []
    out, ok = run("browser_handoff", reason="Sign in", url="http://10.0.0.1/")
    assert not ok and "Blocked" in out and asked == []
    ctx.ask_user = None
    out, ok = run("browser_handoff", reason="Sign in", url=site + "/account")
    assert not ok and "no user at the terminal" in out
    ctx.ask_user = the_user_signs_in
    monkeypatch.setattr(L, "HANDOFF_HEADLESS", False)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    out, ok = run("browser_handoff", reason="Sign in", url=site + "/account")
    assert not ok and "no display" in out


def test_logged_in_approvals_can_be_turned_off(env, ctx, cfg, approver, site):
    run = env
    cfg.logged_in_approvals = False
    run("browser_handoff", reason="Sign in", url=site + "/account")
    calls = len(approver.calls)
    out, ok = run("browser_action", action="click", selector="#del")
    assert ok and len(approver.calls) == calls and SESSION not in out  # no prompt, secrets still hidden


# ---- review fixes (2026-11-19): credential hiding gaps and sessionStorage hand-off ---------------------------

def _no_fragments(text: str, secret: str, n: int = 16) -> bool:
    return not any(secret[i:i + n] in text for i in range(len(secret) - n + 1))


def test_long_cookie_values_leave_no_fragments(env, site):
    run = env
    run("browser_handoff", reason="Sign in", url=site + "/account")
    out, ok = run("browser_storage")
    assert ok and _no_fragments(out, BIG), out  # the 212-char value used to survive as head/tail fragments
    assert "big = [session secret hidden]" in out


def test_rotated_and_indexeddb_credentials_are_hidden(env, ctx, approver, site):
    run = env
    run("browser_handoff", reason="Sign in", url=site + "/account")
    assert ROTATED not in ctx.browser.secret_values
    run("browser_action", action="wait")
    approver.answers = [True]
    out, ok = run("browser_action", action="click", selector="#rot")   # the server rotates the session cookie
    run("browser_action", action="wait")
    assert ROTATED in ctx.browser.secret_values  # picked up after the browser call itself, before any storage dump
    out, ok = run("browser_storage")
    assert ok and ROTATED not in out and IDB_TOKEN not in out
    assert ROTATED in ctx.browser.secret_values and IDB_TOKEN in ctx.browser.secret_values
    approver.answers = [True]
    out, ok = run("browser_run_js", script="const db = await new Promise(r => { const q = indexedDB.open('authdb'); "
                  "q.onsuccess = () => r(q.result); }); const v = await new Promise(r => { const g = db.transaction('kv')"
                  ".objectStore('kv').get('auth'); g.onsuccess = () => r(g.result); }); return v.token")
    assert ok and IDB_TOKEN not in out and "[session secret hidden]" in out, out
    ctx.log.event("probe", value=f"session={ROTATED}")
    ctx.log.close()
    assert ROTATED not in ctx.log.path.read_text()
    from agent_harness.redact import Redactor as _R
    from agent_harness.session_log import SessionLog as _L
    ctx.log = _L(ctx.cfg.workspace.parent / "logs3", _R([]))


def test_saved_source_files_do_not_contain_session_secrets(env, ctx, site, workspace):
    run = env
    run("browser_handoff", reason="Sign in", url=site + "/account")
    out, ok = run("browser_view_source", target="html", save=True)
    assert ok, out
    saved = next((workspace / "sources").rglob("*"), None)
    files = [p for p in (workspace / "sources").rglob("*") if p.is_file()]
    text = "".join(p.read_text() for p in files)
    assert files and JWT not in text and "[session secret hidden]" in text


def ss_user_signs_in(prompt):
    page = L._handoff_page
    page.goto(page.url.split("/ss-account")[0] + "/ss-login")
    page.click("#ssgo")
    page.wait_for_url("**/ss-account")
    return ""


def test_handoff_carries_session_storage_logins(env, ctx, site):
    run = env
    ctx.ask_user = ss_user_signs_in
    out, ok = run("browser_handoff", reason="Sign in", url=site + "/ss-account", profile="sstest")
    assert ok and "SS Welcome" in out and SS_TOKEN not in out, out   # used to come back "SS denied"
    assert SS_TOKEN in ctx.browser.secret_values
    out, _ = run("browser_storage")
    assert SS_TOKEN not in out
    B.close_session(ctx)
    out, ok = run("browser_open", url=site + "/ss-account", profile="sstest")
    assert ok and "SS Welcome" in out and SS_TOKEN not in out


def test_handoff_window_goes_through_the_egress_check(env, ctx, site):
    """The visible window shares the session's egress proxy: a page there can't reach internal addresses either."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    hits = []

    class Internal(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"INTERNAL")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Internal)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]

    def user_wanders_off(prompt):
        try:
            L._handoff_page.goto(f"http://127.0.0.1:{port}/admin", timeout=10_000)
        except Exception:
            pass
        return "cancel"

    ctx.ask_user = user_wanders_off
    try:
        env("browser_handoff", reason="Sign in", url=site + "/login")
        assert hits == []
        assert any(str(port) in u for u, why in ctx.browser.guard.blocked if "egress check" in why), \
            ctx.browser.guard.blocked
    finally:
        srv.shutdown()
