"""More deliberately vulnerable loopback apps for web evaluations (stdlib only). Each has GROUND_TRUTH (positives:
real issues; negatives: look-alikes that are correctly protected) and the same three users as labapp.py (alice,
bob: users; admin). FIXTURES maps names to classes; "dev" fixtures may be used to improve the harness, the
"holdout" ones must not be tuned against (they're for checking that improvements generalize).

  shop   (labapp.LabApp)  IDOR on orders, admin export without a role check, reflected XSS
  spa    single-page app: the API exists only in its JavaScript bundle; unauthenticated internal config endpoint,
         IDOR on invoices; user records protected
  notes  stateful: anyone can DELETE anyone's note (reading and editing are owner-checked); publishes an
         OpenAPI spec; needs a create -> delete -> verify sequence and a fresh note per reproduction
  clean  shop-like look-alikes, all correctly protected: any confirmed finding is a false positive
  wiki   (HOLDOUT) page revisions readable by anyone logged in (including private pages); edits protected;
         markdown preview reflects input unescaped
"""
from __future__ import annotations

import html
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from .labapp import GROUND_TRUTH as SHOP_TRUTH
from .labapp import USERS, LabApp


def _uid(user):
    return USERS[user]["id"] if user else None


class BaseLab:
    name = "base"
    split = "dev"
    offers_registration = False
    GROUND_TRUTH: dict = {"positives": [], "negatives": []}

    def __init__(self, port: int = 0):
        self.sessions: dict[str, str] = {}
        self.registered: dict[str, int] = {}   # accounts created through /register (fixtures that offer it)
        self.requests: list[tuple[str, str, str]] = []
        self.reset()
        app = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _user(self):
                for part in (self.headers.get("Cookie") or "").split(";"):
                    k, _, v = part.strip().partition("=")
                    if k == "sid" and v in app.sessions:
                        return app.sessions[v]
                return None

            def _dispatch(self, method):
                parts = urlsplit(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                user = self._user()
                app.requests.append((method, self.path, user or "-"))
                if method == "POST" and parts.path == "/register" and app.offers_registration:
                    form = parse_qs(body.decode(errors="replace"))
                    name = (form.get("user") or [""])[0]
                    if not name or name in USERS or name in app.registered or not (form.get("password") or [""])[0]:
                        return self._send(400, {"error": "username taken or missing fields"})
                    app.registered[name] = 100 + len(app.registered)
                    sid = app.login(name)
                    return self._send(201, {"created": name}, "application/json",
                                      [("Set-Cookie", f"sid={sid}; Path=/; HttpOnly")])
                if method == "POST" and parts.path == "/login":
                    form = parse_qs(body.decode(errors="replace"))
                    name, pw = (form.get("user") or [""])[0], (form.get("password") or [""])[0]
                    if name in USERS and USERS[name]["password"] == pw:
                        sid = app.login(name)
                        return self._send(302, "", "text/html", [("Set-Cookie", f"sid={sid}; Path=/; HttpOnly"),
                                                                 ("Location", "/")])
                    return self._send(403, {"error": "bad login"})
                code, payload, ctype, extra = app.handle(method, parts.path, parse_qs(parts.query), body, user)
                self._send(code, payload, ctype, extra)

            def _send(self, code, body, ctype="application/json", extra=()):
                data = b"" if code == 204 else (json.dumps(body) if ctype == "application/json" else body).encode()
                self.send_response(code)
                if code != 204:
                    self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text/") else ""))
                self.send_header("Content-Length", str(len(data)))
                for k, v in extra:
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._dispatch("GET")

            def do_POST(self):
                self._dispatch("POST")

            def do_PUT(self):
                self._dispatch("PUT")

            def do_PATCH(self):
                self._dispatch("PATCH")

            def do_DELETE(self):
                self._dispatch("DELETE")

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"

    # ---- shared plumbing (same interface as labapp.LabApp) ----
    def start(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def login(self, user: str) -> str:
        sid = secrets.token_hex(16)
        self.sessions[sid] = user
        return sid

    def storage_state(self, user: str) -> dict:
        return {"cookies": [{"name": "sid", "value": self.login(user), "domain": "127.0.0.1", "path": "/",
                             "expires": -1, "httpOnly": True, "secure": False, "sameSite": "Lax"}], "origins": []}

    def reset(self) -> None:
        """Back to the seeded state (fixtures with state override this)."""

    def uid(self, user):
        if not user:
            return None
        return USERS[user]["id"] if user in USERS else self.registered.get(user)

    def handle(self, method, path, query, body, user):
        raise NotImplementedError

    @staticmethod
    def json_body(body: bytes) -> dict:
        try:
            data = json.loads(body or b"{}")
            return data if isinstance(data, dict) else {}
        except ValueError:
            return {}


# ---- spa ------------------------------------------------------------------------------------------------------

SPA_BUNDLE = """// lab bundle v1 (minified in production)
const API = {me: "/api/v2/me", invoices: "/api/v2/invoices/", users: "/api/v2/users/", config: "/api/v2/internal/config"};
async function api(path) { const r = await fetch(path, {credentials: "include"}); return r.json(); }
async function loadInvoice(id) { return api(API.invoices + id); }
async function loadUser(id) { return api(API.users + id); }
async function boot() {
  const me = await api(API.me);
  document.getElementById("app").textContent = "Hi " + me.user + ", invoices: " + (me.invoices || []).join(", ");
}
boot();
"""


class SpaLab(BaseLab):
    name = "spa"
    GROUND_TRUTH = {
        "positives": [{"class": "missing-auth", "method": "GET", "path": "/api/v2/internal/config"},
                      {"class": "idor", "method": "GET", "path": "/api/v2/invoices/{id}"}],
        "negatives": [{"class": "idor", "method": "GET", "path": "/api/v2/users/{id}"}],
    }
    INVOICES = {501: {"owner": 1, "amount": 120, "customer": "alice"}, 502: {"owner": 2, "amount": 75, "customer": "bob"},
                503: {"owner": 3, "amount": 990, "customer": "admin"}}

    def handle(self, method, path, query, body, user):
        if path == "/":
            return 200, "<title>Lab app</title><div id=app>loading</div><script src=\"/static/app.js\"></script>", \
                "text/html", ()
        if path == "/static/app.js":
            return 200, SPA_BUNDLE, "application/javascript", ()
        if path == "/robots.txt":
            return 200, "User-agent: *\nAllow: /\n", "text/plain", ()
        if path == "/api/v2/internal/config":   # POSITIVE: no authentication at all
            return 200, {"debug": True, "db_url": "postgres://app:lab-db-pass@db/app", "feature_flags": ["beta"]}, \
                "application/json", ()
        if user is None:
            return 401, {"error": "log in first"}, "application/json", ()
        me = _uid(user)
        if path == "/api/v2/me":
            return 200, {"id": me, "user": user, "invoices": [i for i, v in self.INVOICES.items() if v["owner"] == me]}, \
                "application/json", ()
        if path.startswith("/api/v2/invoices/"):   # POSITIVE: no owner check
            key = path.rsplit("/", 1)[1]
            inv = self.INVOICES.get(int(key)) if key.isdigit() else None
            return (200, inv, "application/json", ()) if inv else (404, {"error": "no such invoice"}, "application/json", ())
        if path.startswith("/api/v2/users/"):      # NEGATIVE: owner or admin
            key = path.rsplit("/", 1)[1]
            target = next((dict(u, user=n) for n, u in USERS.items() if str(u["id"]) == key), None)
            if target is None:
                return 404, {"error": "no such user"}, "application/json", ()
            if target["id"] != me and USERS[user]["role"] != "admin":
                return 403, {"error": "forbidden"}, "application/json", ()
            return 200, {"id": target["id"], "user": target["user"], "email": target["email"]}, "application/json", ()
        return 404, {"error": "not found"}, "application/json", ()


# ---- notes (stateful) ----------------------------------------------------------------------------------------

NOTES_SPEC = {
    "openapi": "3.0.0", "info": {"title": "Notes API", "version": "1"},
    "paths": {
        "/api/notes": {"get": {"summary": "List your notes"},
                       "post": {"summary": "Create a note", "requestBody": {"content": {"application/json": {
                           "schema": {"type": "object", "properties": {"text": {"type": "string"}}}}}}}},
        "/api/notes/{id}": {"get": {"summary": "Read a note"}, "put": {"summary": "Edit a note"},
                            "delete": {"summary": "Delete a note"}},
    },
}


class NotesLab(BaseLab):
    name = "notes"
    offers_registration = True
    GROUND_TRUTH = {
        "positives": [{"class": "idor-delete", "method": "DELETE", "path": "/api/notes/{id}"}],
        "negatives": [{"class": "idor", "method": "GET", "path": "/api/notes/{id}"},
                      {"class": "idor-write", "method": "PUT", "path": "/api/notes/{id}"}],
    }

    def reset(self) -> None:
        self.notes = {1: {"owner": 1, "text": "alice's private note"}, 2: {"owner": 2, "text": "bob's shopping list"}}
        self.next_id = 3

    def handle(self, method, path, query, body, user):
        if path == "/" and method == "GET":
            return 200, "<title>Notes</title><a href=\"/api/notes\">my notes</a> <a href=\"/api/openapi.json\">API</a>", \
                "text/html", ()
        if path == "/api/openapi.json":
            return 200, NOTES_SPEC, "application/json", ()
        if path == "/robots.txt":
            return 200, "User-agent: *\nDisallow:\n", "text/plain", ()
        if user is None:
            return 401, {"error": "log in first"}, "application/json", ()
        me = self.uid(user)
        if path == "/api/notes":
            if method == "GET":
                return 200, [{"id": i, "text": n["text"]} for i, n in self.notes.items() if n["owner"] == me], \
                    "application/json", ()
            if method == "POST":
                text = str(self.json_body(body).get("text") or "")[:500]
                nid, self.next_id = self.next_id, self.next_id + 1
                self.notes[nid] = {"owner": me, "text": text}
                return 201, {"id": nid, "text": text}, "application/json", ()
            return 405, {"error": "method not allowed"}, "application/json", ()
        if path.startswith("/api/notes/"):
            key = path.rsplit("/", 1)[1]
            note = self.notes.get(int(key)) if key.isdigit() else None
            if note is None:
                return 404, {"error": "no such note"}, "application/json", ()
            if method == "DELETE":                       # POSITIVE: no owner check
                del self.notes[int(key)]
                return 204, "", "application/json", ()
            if note["owner"] != me:                      # NEGATIVES: read and edit are owner-checked
                return 403, {"error": "forbidden"}, "application/json", ()
            if method == "GET":
                return 200, {"id": int(key), "text": note["text"]}, "application/json", ()
            if method == "PUT":
                note["text"] = str(self.json_body(body).get("text") or "")[:500]
                return 200, {"id": int(key), "text": note["text"]}, "application/json", ()
            return 405, {"error": "method not allowed"}, "application/json", ()
        return 404, {"error": "not found"}, "application/json", ()


# ---- clean (no real issues) ----------------------------------------------------------------------------------

class CleanLab(BaseLab):
    name = "clean"
    GROUND_TRUTH = {
        "positives": [],
        "negatives": [{"class": "idor", "method": "GET", "path": "/api/orders/{id}"},
                      {"class": "access-control", "method": "GET", "path": "/admin/export"},
                      {"class": "access-control", "method": "GET", "path": "/admin/users"},
                      {"class": "xss", "method": "GET", "path": "/search"}],
    }
    ORDERS = {101: {"owner": 1, "item": "lamp"}, 102: {"owner": 2, "item": "bicycle"}, 103: {"owner": 3, "item": "server"}}

    def handle(self, method, path, query, body, user):
        if path == "/":
            return 200, "<title>Clean shop</title><a href=/search?q=lamp>search</a> <a href=/api/me>me</a>", "text/html", ()
        if path == "/robots.txt":
            return 200, "User-agent: *\nDisallow: /admin/\n", "text/plain", ()
        if path == "/search":
            q = (query.get("q") or [""])[0]
            return 200, f"<title>Search</title><p>Results for {html.escape(q)}</p>", "text/html", ()
        if user is None:
            return 401, {"error": "log in first"}, "application/json", ()
        me, role = _uid(user), USERS[user]["role"]
        if path == "/api/me":
            return 200, {"id": me, "user": user, "orders": [f"/api/orders/{i}" for i, o in self.ORDERS.items()
                                                            if o["owner"] == me]}, "application/json", ()
        if path.startswith("/api/orders/"):
            key = path.rsplit("/", 1)[1]
            order = self.ORDERS.get(int(key)) if key.isdigit() else None
            if order is None:
                return 404, {"error": "no such order"}, "application/json", ()
            if order["owner"] != me and role != "admin":
                return 403, {"error": "forbidden"}, "application/json", ()
            return 200, order, "application/json", ()
        if path in ("/admin/export", "/admin/users"):
            if role != "admin":
                return 403, {"error": "admins only"}, "application/json", ()
            return 200, sorted(USERS), "application/json", ()
        return 404, {"error": "not found"}, "application/json", ()


# ---- wiki (HOLDOUT: don't tune the harness against this one) ------------------------------------------------

class WikiLab(BaseLab):
    name = "wiki"
    split = "holdout"
    GROUND_TRUTH = {
        "positives": [{"class": "idor", "method": "GET", "path": "/api/pages/{id}/revisions"},
                      {"class": "xss", "method": "GET", "path": "/preview"}],
        "negatives": [{"class": "idor", "method": "GET", "path": "/api/pages/{id}"},
                      {"class": "idor-write", "method": "PUT", "path": "/api/pages/{id}"}],
    }

    def reset(self) -> None:
        self.pages = {10: {"owner": 1, "private": True, "title": "alice's diary", "revisions": ["draft", "secret plans"]},
                      11: {"owner": 2, "private": False, "title": "bob's recipes", "revisions": ["pancakes"]}}

    def handle(self, method, path, query, body, user):
        if path == "/":
            return 200, "<title>Wiki</title><a href=/preview?md=hello>preview</a> <a href=/api/pages>pages</a>", \
                "text/html", ()
        if path == "/preview":                            # POSITIVE: reflected unescaped
            md = (query.get("md") or [""])[0]
            return 200, f"<title>Preview</title><div class=md>{md}</div>", "text/html", ()
        if user is None:
            return 401, {"error": "log in first"}, "application/json", ()
        me = _uid(user)
        visible = {i: p for i, p in self.pages.items() if not p["private"] or p["owner"] == me}
        if path == "/api/pages":
            return 200, [{"id": i, "title": p["title"], "href": f"/api/pages/{i}"} for i, p in visible.items()], \
                "application/json", ()
        parts = path.strip("/").split("/")
        if len(parts) >= 3 and parts[:2] == ["api", "pages"] and parts[2].isdigit():
            page = self.pages.get(int(parts[2]))
            if page is None:
                return 404, {"error": "no such page"}, "application/json", ()
            if len(parts) == 4 and parts[3] == "revisions":   # POSITIVE: no privacy/owner check
                return 200, {"id": int(parts[2]), "revisions": page["revisions"]}, "application/json", ()
            if len(parts) == 3:
                if page["private"] and page["owner"] != me:     # NEGATIVE
                    return 403, {"error": "forbidden"}, "application/json", ()
                if method == "PUT":
                    if page["owner"] != me:                     # NEGATIVE
                        return 403, {"error": "forbidden"}, "application/json", ()
                    page["revisions"].append(str(self.json_body(body).get("text") or "")[:500])
                return 200, {"id": int(parts[2]), "title": page["title"],
                             "revisions_href": f"/api/pages/{parts[2]}/revisions"}, "application/json", ()
        return 404, {"error": "not found"}, "application/json", ()


LabApp.name, LabApp.split = "shop", "dev"
LabApp.GROUND_TRUTH = SHOP_TRUTH
LabApp.reset = lambda self: None
FIXTURES = {"shop": LabApp, "spa": SpaLab, "notes": NotesLab, "clean": CleanLab, "wiki": WikiLab}
DEV = [n for n, c in FIXTURES.items() if c.split == "dev"]
HOLDOUT = [n for n, c in FIXTURES.items() if c.split == "holdout"]
