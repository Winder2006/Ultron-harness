"""Headless Chromium (no window): one-shot `browse`, plus a persistent session for DevTools-console-style work
(`browser_open`, `browser_run_js`, `browser_read`, `browser_close`).

Isolation: fresh browser and profile per session (no cookies or logins), Chromium's own sandbox on, downloads
and service workers off. Pages the site opens (popups, target=_blank) are kept as tabs, up to MAX_TABS.

Network: two layers. (1) A route handler sees every request the page starts (including WebSockets), applies the
per-call request budget and the same address check as fetch_url, and lets allowed requests continue natively.
(2) Chromium's only way out is the session's egress proxy (egress.py, "<-loopback>" so loopback can't bypass it).
Playwright routes only the FIRST request of a redirect chain; the browser follows the rest itself, and each hop
reaches the proxy, which checks the destination again, connects to the vetted IP (no DNS rebinding) and streams the
response through without buffering. So redirects keep browser semantics (307/308 keep method and body, credentials
are dropped across origins by the browser) and server-sent events / streamed fetch work, with every hop checked.
Captured traffic (the network inspector) is recorded from the browser's own response events.

Scripts (browser_run_js) need the user's approval every time. They run in the page through the DevTools
protocol (Runtime.evaluate) with a hard timeout that also stops synchronous infinite loops.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import signal
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Callable
from urllib.parse import urljoin, urlsplit

from .. import scope
from ..egress import EgressProxy
from ..netguard import BlockedURLError, check_url
from .base import Tool, ToolContext, ToolError, truncate_middle, wrap_untrusted
from .files import open_dir_chain
from .web import html_to_text

NAV_TIMEOUT_MS = 20_000
REQUEST_TIMEOUT_MS = 15_000
IDLE_WAIT_MS = 5_000
SCRIPT_IDLE_WAIT_MS = 2_000
JS_TIMEOUT_MS = 30_000
MAX_REQUESTS = 2000      # default request budget per browser call (BROWSER_REQUEST_BUDGET); resets every call
MAX_EXCHANGES = 20_000   # captured request records kept per session (beyond that: counted, not kept)
SENSITIVE_HEADERS = ("authorization", "cookie", "proxy-authorization")  # never carried across origins
SESSION_STORAGE_JS = "() => ({origin: location.origin, items: Object.fromEntries(Object.entries(sessionStorage))})"
MAX_LISTED_REQUESTS = 80
MAX_JSON_BODIES = 8
JSON_BODY_CHARS = 2_000
JS_RESULT_CHARS = 8_000
MAX_REDIRECTS = 5        # harness-made requests (replays, source maps); the browser follows its own
LAUNCH_ARGS = ["--force-webrtc-ip-handling-policy=disable_non_proxied_udp"]
# Network inspector storage limits: bodies of text-like resources are kept for inspection.
MAX_BODY_BYTES = 3_000_000
MAX_TOTAL_BODY_BYTES = 150_000_000
NO_BODY_TYPES = ("image", "font", "media")
MAX_WS_FRAMES = 500
# Wall-clock limits per tool call. If the browser stops responding (e.g. a page or script stuck in a loop),
# the watchdog kills this session's Chromium processes so the call fails instead of hanging the harness.
OPEN_DEADLINE_S = 75
JS_DEADLINE_S = 75
READ_DEADLINE_S = 30
MAX_TABS = 6
START_DEADLINE_S = 60   # launching Chromium and opening the first page
CLOSE_DEADLINE_S = 15   # closing politely; after that our processes are killed


class _Guard:
    """Allow/deny decisions for one browser session, cached by (scheme, host, port)."""

    def __init__(self):
        self.cache: dict[tuple, tuple[bool, str]] = {}
        self.blocked: list[tuple[str, str]] = []
        self.count = 0

    def allowed(self, url: str) -> tuple[bool, str]:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        if scheme in ("data", "blob", "about"):
            return True, ""
        if scheme in ("ws", "wss"):
            url = ("https" if scheme == "wss" else "http") + url[len(scheme):]
            scheme = "https" if scheme == "wss" else "http"
        if scheme not in ("http", "https"):
            return False, f"scheme {scheme!r} not allowed"
        try:
            key = (scheme, (parts.hostname or "").lower(), parts.port)
        except ValueError:
            return False, "malformed URL"
        if key not in self.cache:
            try:
                check_url(url)
                self.cache[key] = (True, "")
            except BlockedURLError as e:
                self.cache[key] = (False, str(e))
        return self.cache[key]

    def block(self, url: str, why: str) -> None:
        self.blocked.append((url, why))


def _first_line(e: Exception, n: int = 300) -> str:
    return (str(e).splitlines() or [type(e).__name__])[0][:n]


class BrowserSession:
    def __init__(self, cfg):
        self.cfg = cfg
        self.guard = _Guard()
        self.responses: list = []
        self.failed: list[tuple[str, str]] = []
        self.console: list[str] = []
        self.popups: list[str] = []
        self._cursor = {"responses": 0, "failed": 0, "console": 0, "blocked": 0, "popups": 0, "dialogs": 0,
                        "new_tabs": 0}
        self.tabs: list = []        # open pages; self.page is the current one
        self.new_tabs: list = []    # pages the site opened (for reporting)
        self._emulation: dict = {}  # page -> (cdp session, settings) for browser_emulate
        self._coverage = None       # browser_coverage state while recording
        self._trace_persist = None  # (cdp session, script id) while browser_trace persist=true is on
        self.logged_in = False      # a saved login profile is loaded
        self.strict = False         # logged in and LOGGED_IN_APPROVALS: actions, scripts, replays and traces ask
        self.profile_name = ""
        self.secret_values: list[str] = []  # the profile's cookie/token values: hidden from tool output and logs
        # JavaScript dialogs (alert/confirm/prompt/beforeunload): recorded and answered per dialog_policy.
        self.dialogs: list[dict] = []
        self.dialog_policy: dict = {"accept": False, "text": None}
        # What sent each request (DevTools initiator: script stack or parser), by request URL, in order.
        self.initiators: dict[str, list] = {}
        self._url_counts: dict[str, int] = {}
        # Element refs (devtools.py): "e12" / "f1e3" -> (frame, ElementHandle)
        self.refs: dict[str, tuple] = {}
        self._frame_tags: dict = {}
        self._doc_ids: dict = {}
        # Navigation evidence (main document, status, redirect chain) is kept PER TAB, so switching tabs never mixes
        # one page's document with another's live page.
        self._tab_meta: dict = {}
        self._tab_numbers: dict = {}       # page -> stable tab number for labelling evidence
        self.exchanges: list[dict] = []    # every request/response that went through the guard (network inspector)
        self.dropped_exchanges = 0         # beyond MAX_EXCHANGES: counted, not kept
        self.websockets: list[dict] = []
        self._body_bytes = 0
        # Requests are budgeted per browser call (reset in guarded()), not per session: a long session must never
        # end up silently aborting everything.
        self.request_budget = int(getattr(cfg, "browser_request_budget", 0) or MAX_REQUESTS)
        self.budget_aborted = 0
        self._proxy: EgressProxy | None = None
        self._pending: dict = {}           # request -> (response, exchange) until its body is complete
        self._req_info: dict = {}          # request -> (status, initiator index), for redirect chains
        self._recording: dict = {}         # request -> {"finished": bool} while its response is being recorded
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self.page: Any = None
        self._PWError: Any = Exception
        self._driver_pids: list[int] = []
        # Unknown switches are ignored by Chromium; this one lets the watchdog find exactly our processes.
        self.marker = f"--agent-harness-session={uuid.uuid4().hex}"

    @property
    def is_open(self) -> bool:
        return self.page is not None

    # ---- per-tab navigation evidence ---------------------------------------------------------------------
    def _meta(self, page=None) -> dict:
        page = page if page is not None else self.page
        return self._tab_meta.setdefault(id(page), {"main_doc_id": None, "main_status": None, "redirect_chain": [],
                                                "nav_start": ""})

    main_doc_id = property(lambda self: self._meta()["main_doc_id"],
                           lambda self, v: self._meta().__setitem__("main_doc_id", v))
    main_status = property(lambda self: self._meta()["main_status"],
                           lambda self, v: self._meta().__setitem__("main_status", v))
    redirect_chain = property(lambda self: self._meta()["redirect_chain"],
                              lambda self, v: self._meta().__setitem__("redirect_chain", v))
    nav_start = property(lambda self: self._meta()["nav_start"],
                         lambda self, v: self._meta().__setitem__("nav_start", v))

    def tab_number(self, page) -> int | None:
        return self._tab_numbers.get(id(page))

    # ---- lifecycle -------------------------------------------------------------------------------------
    def start(self, storage_state: dict | None = None, session_storage: dict | None = None) -> None:
        try:
            from playwright.sync_api import Error as PWError, sync_playwright
        except ImportError:
            raise ToolError("Playwright is not installed in the harness venv")
        self._PWError = PWError
        try:
            self.guarded(START_DEADLINE_S, lambda: self._launch(sync_playwright, PWError, storage_state, session_storage))
        except BaseException:
            self.close()  # never leave a half-started browser behind
            raise

    def mark_logged_in(self, profile: str, state: dict, approvals: bool, log=None,
                       session_storage: dict | None = None) -> None:
        """This session carries a real login: hide its secrets everywhere and (by default) ask before acting."""
        from ..profiles import secrets_from_state
        self.logged_in, self.strict, self.profile_name = True, bool(approvals), profile
        self._log = log
        self.secret_values = []
        self._add_secrets(secrets_from_state(state, session_storage))

    def _add_secrets(self, values) -> None:
        new = [v for v in values if v not in self.secret_values]
        if not new:
            return
        self.secret_values = sorted(set(self.secret_values) | set(new), key=len, reverse=True)
        add = getattr(getattr(self, "_log", None), "add_secrets", None)
        if add:
            add(new)

    def refresh_secrets(self) -> None:
        """Credentials rotate (refreshed session cookies, new tokens in storage or IndexedDB): re-read the live state
        and add any new values to the hidden set. Old values stay hidden too."""
        if not self.logged_in or self._context is None:
            return
        from ..profiles import secrets_from_state
        self._add_secrets(secrets_from_state(self.export_state(), self.export_session_storage()))

    def export_state(self) -> dict:
        """Cookies, localStorage and IndexedDB of this session (for a hand-off or saving a login)."""
        try:
            return self._context.storage_state(indexed_db=True)
        except TypeError:  # older Playwright without IndexedDB support
            return self._context.storage_state()

    def export_session_storage(self, context=None) -> dict:
        """sessionStorage of every open tab, by origin. Playwright's storage state leaves it out, but some sites keep
        their login there."""
        out: dict = {}
        pages = context.pages if context is not None else self.tabs
        for p in pages:
            try:
                if p.is_closed():
                    continue
                got = p.evaluate(SESSION_STORAGE_JS)
            except Exception:
                continue
            if got.get("origin") and got.get("origin") != "null" and got.get("items"):
                out.setdefault(got["origin"], {}).update(got["items"])
        return out

    @staticmethod
    def restore_session_storage(context, session_storage: dict | None) -> None:
        """Put saved sessionStorage back for each origin as its pages load (keys the page already has win)."""
        if not session_storage:
            return
        context.add_init_script(
            "(() => { const all = " + json.dumps(session_storage) + "; const mine = all[location.origin];"
            " if (!mine) return; try { for (const [k, v] of Object.entries(mine))"
            " if (sessionStorage.getItem(k) === null) sessionStorage.setItem(k, v); } catch (e) {} })();")

    def approval_warnings(self) -> list[str]:
        return ([f"LOGGED-IN session (profile {self.profile_name!r}): this acts as you on the site."]
                if self.logged_in else [])

    def _launch(self, sync_playwright, PWError, storage_state: dict | None = None,
                session_storage: dict | None = None) -> None:
        before = set(self._children())
        self._pw = sync_playwright().start()
        self._driver_pids = sorted(set(self._children()) - before)  # Playwright's driver, for abandon()
        self._proxy = EgressProxy(self._vet, self._proxy_blocked)
        self._proxy.start()
        try:
            self._browser = self._pw.chromium.launch(headless=True, chromium_sandbox=True,
                                                     args=LAUNCH_ARGS + [self.marker],
                                                     proxy=self._proxy.playwright_proxy)
        except PWError as e:
            self.close()
            raise ToolError(f"Chromium failed to start with its sandbox enabled: {_first_line(e)}")
        self._context = self._browser.new_context(accept_downloads=False, service_workers="block",
                                                  viewport={"width": 1280, "height": 900},
                                                  storage_state=storage_state)
        self.restore_session_storage(self._context, session_storage)
        self._context.route("**/*", self._handle_route)
        self._context.route_web_socket("**/*", self._handle_ws)
        self._context.on("response", self._on_response)
        self._context.on("requestfinished", self._on_finished)
        self._context.on("requestfailed", self._on_failed_capture)
        self._context.on("page", self._on_new_page)
        page = self._context.new_page()
        self._adopt(page)
        self.page = page

    def _adopt(self, page) -> bool:
        """Take a page (the first one, one we opened, or a popup/target=_blank the site opened) as a tab: same
        listeners as every tab. Beyond MAX_TABS, new pages are closed and reported. Idempotent."""
        if page in self.tabs:
            return True
        if len(self.tabs) >= MAX_TABS:
            self.popups.append(page.url)
            try:
                page.close()
            except Exception:
                pass
            return False
        # Claim the slot BEFORE any Playwright call below: those calls let the next "page" event run (re-entrantly),
        # and it must already see this tab counted, or a burst of window.open() calls overshoots MAX_TABS.
        self.tabs.append(page)
        self._tab_numbers[id(page)] = len(self._tab_numbers)
        self._tab_meta.pop(id(page), None)  # keyed by identity: never inherit a closed tab's evidence
        if self.page is not None:
            self.new_tabs.append(page)
        page.on("response", lambda r: self.responses.append(r))
        page.on("requestfailed", lambda r: self.failed.append((r.url, r.failure or "failed")))
        page.on("console", lambda m: self.console.append(f"[{m.type}] {m.text[:500]}"))
        page.on("pageerror", lambda e: self.console.append(f"[pageerror] {str(e)[:500]}"))
        page.on("websocket", self._on_websocket)
        page.on("dialog", self._on_dialog)
        page.on("close", lambda p: self.tabs.remove(p) if p in self.tabs else None)
        try:  # initiators are a nice-to-have: never fail the session over them
            cdp = self._context.new_cdp_session(page)
            cdp.on("Network.requestWillBeSent", self._on_request_sent)
            cdp.send("Network.enable", {"maxTotalBufferSize": 2_000_000, "maxResourceBufferSize": 200_000})
        except Exception:
            pass
        return True

    def let_new_tabs_load(self, pump_ms: int = 400, load_ms: int = 5000) -> None:
        """A popup's first request goes through our route handler, which only runs while we're inside a Playwright
        call; returning right after a click would report before the new tab exists. Pump events briefly, then
        let any tabs that appeared finish their first load."""
        try:
            self.page.wait_for_timeout(pump_ms)
        except self._PWError:
            return
        for p in self.new_tabs[self._cursor["new_tabs"]:]:
            try:
                p.wait_for_load_state("domcontentloaded", timeout=load_ms)
            except self._PWError:
                pass

    def switch_to(self, page) -> None:
        """Make `page` the current tab. Element refs belong to the previous tab's documents, so they're dropped."""
        self.page = page
        self.refs.clear()
        self._frame_tags.clear()
        self._doc_ids.clear()
        try:
            page.bring_to_front()
        except Exception:
            pass

    def _on_request_sent(self, params: dict) -> None:
        url = (params.get("request") or {}).get("url") or ""
        if not url or url.startswith("data:") or len(self.initiators) > 5000:
            return
        bucket = self.initiators.setdefault(url, [])
        if len(bucket) < 50:
            bucket.append(params.get("initiator") or {})

    def initiator_for(self, exchange: dict) -> dict | None:
        found = self.initiators.get(exchange.get("request_url") or "") or []
        i = exchange.get("init_index", 0)
        return found[i] if i < len(found) else (found[-1] if found else None)

    def _on_dialog(self, dialog) -> None:
        kind = dialog.type
        accept = kind in ("alert", "beforeunload") or bool(self.dialog_policy.get("accept"))
        text = self.dialog_policy.get("text")
        try:
            if accept:
                dialog.accept(text) if kind == "prompt" and text is not None else dialog.accept()
            else:
                dialog.dismiss()
        except Exception:
            pass
        self.dialogs.append({"type": kind, "message": (dialog.message or "")[:500],
                             "default": (dialog.default_value or "")[:200],
                             "answer": ("accepted" + (f" with {text!r}" if kind == "prompt" and text is not None else ""))
                             if accept else "dismissed"})

    def _on_websocket(self, ws) -> None:
        record = {"id": len(self.websockets), "url": ws.url, "frames": [], "closed": False, "dropped": 0}
        self.websockets.append(record)

        def add(direction: str, payload) -> None:
            if len(record["frames"]) >= MAX_WS_FRAMES:
                record["frames"].pop(0)
                record["dropped"] += 1
            data = payload if isinstance(payload, str) else f"<{len(payload)} bytes binary>"
            record["frames"].append({"dir": direction, "time": time.time(), "size": len(payload), "data": data[:4000]})

        ws.on("framesent", lambda p: add("sent", p))
        ws.on("framereceived", lambda p: add("recv", p))
        ws.on("close", lambda _w: record.__setitem__("closed", True))

    def _keep_body(self, body: bytes, resource_type: str = "") -> bytes | None:
        """One accounting policy for every stored body (page traffic and replays): per-body and session caps."""
        if (resource_type not in NO_BODY_TYPES and len(body) <= MAX_BODY_BYTES
                and self._body_bytes + len(body) <= MAX_TOTAL_BODY_BYTES):
            self._body_bytes += len(body)
            return body
        return None

    def add_exchange(self, exchange: dict) -> bool:
        if len(self.exchanges) >= MAX_EXCHANGES:
            self.dropped_exchanges += 1
            return False
        exchange["id"] = len(self.exchanges)
        self.exchanges.append(exchange)
        return True

    @staticmethod
    def _chain(request) -> list:
        """The requests of a redirect chain the browser followed, first to last (ending with `request`)."""
        chain = [request]
        while len(chain) < 50:
            try:
                prev = chain[0].redirected_from
            except Exception:
                break
            if prev is None:
                break
            chain.insert(0, prev)
        return chain

    def _on_response(self, resp) -> None:
        # Blocking Playwright calls inside _record let other events run first (re-entrantly), including this
        # request's "requestfinished": _recording notes that, so the body is still collected.
        state = {"finished": False}
        try:
            self._recording[resp.request] = state
        except Exception:
            pass
        try:
            self._record(resp, state)
        except Exception as e:  # evidence capture must never break the page
            self.failed.append((getattr(resp, "url", "?"), f"capture error: {_first_line(e, 150)}"))
        finally:
            try:
                self._recording.pop(resp.request, None)
            except Exception:
                pass

    def _record(self, resp, state: dict | None = None) -> None:
        """Keep request/response details for the network inspector: headers now, the body (text-like resources,
        capped) when the request finishes. Redirect responses are recorded too, and the final response lists the
        chain it came through."""
        request = resp.request
        url = request.url
        if urlsplit(url).scheme.lower() in ("data", "blob", "about"):
            return
        chain = self._chain(request)
        root = chain[0]
        if root is request:
            init_index = self._url_counts.get(url, 0)
            self._url_counts[url] = init_index + 1
        else:
            init_index = (self._req_info.get(root) or (None, 0))[1]
        hops = []
        for prev, nxt in zip(chain, chain[1:]):
            status = (self._req_info.get(prev) or (None, None))[0]
            hops.append(f"{status or '3xx'} -> {nxt.url}")
        if len(self._req_info) > MAX_EXCHANGES:
            self._req_info.clear()
        self._req_info[request] = (resp.status, init_index)
        try:
            post = request.post_data
        except Exception:
            post = "<binary request body>"
        try:
            header_list = [(h["name"], h["value"]) for h in resp.headers_array()]
        except Exception:
            header_list = list(resp.headers.items())
        resp_headers: dict[str, str] = {}
        for k, v in header_list:
            k = k.lower()
            resp_headers[k] = v if k not in resp_headers else resp_headers[k] + ("\n" if k == "set-cookie" else ", ") + v
        try:
            page = request.frame.page
        except Exception:
            page = None
        nav_page = self._main_frame_page(request)
        try:  # all_headers: what was really sent, incl. Cookie (request.headers leaves security headers out)
            req_headers = dict(request.all_headers())
        except Exception:
            req_headers = dict(request.headers)
        exchange = {
            "id": len(self.exchanges), "method": request.method, "url": url, "request_url": root.url,
            "type": request.resource_type, "req_headers": req_headers, "post_data": post,
            "status": resp.status, "resp_headers": resp_headers, "resp_header_list": header_list,
            "content_type": (resp_headers.get("content-type") or "").lower(), "size": 0, "body": None,
            "time": time.time(), "main": nav_page is not None, "init_index": init_index, "tab": self.tab_number(page),
            "redirects": hops, "complete": False,
        }
        if not self.add_exchange(exchange):
            return
        if nav_page is not None and not 300 <= resp.status < 400:
            self._meta(nav_page)["main_doc_id"] = exchange["id"]
        try:
            declared = int(resp_headers.get("content-length") or 0)
        except ValueError:
            declared = 0
        if 300 <= resp.status < 400 or request.resource_type in NO_BODY_TYPES or declared > MAX_BODY_BYTES:
            exchange["size"], exchange["complete"] = declared, True
        elif state is not None and state.get("failed"):
            exchange["complete"] = True
        elif state is not None and state.get("finished"):
            self._fill_body(resp, exchange)
        else:
            self._pending[request] = (resp, exchange)

    def _on_finished(self, request) -> None:
        item = self._pending.pop(request, None)
        if item is None:
            state = self._recording.get(request)
            if state is not None:
                state["finished"] = True
            return
        self._fill_body(*item)

    def _on_failed_capture(self, request) -> None:
        item = self._pending.pop(request, None)
        if item is not None:
            item[1]["complete"] = True
        state = self._recording.get(request)
        if state is not None:
            state["failed"] = True

    def _fill_body(self, resp, exchange: dict) -> None:
        try:
            body = resp.body()
        except Exception:
            body = b""
        exchange["size"], exchange["complete"] = len(body), True
        exchange["body"] = self._keep_body(body, exchange["type"])

    @staticmethod
    def _dispose(resp) -> None:
        """Playwright keeps API response bodies in memory until disposed (or the context closes)."""
        try:
            resp.dispose()
        except Exception:
            pass

    @staticmethod
    def _origin(url: str) -> str:
        p = urlsplit(url)
        return f"{p.scheme.lower()}://{(p.hostname or '').lower()}:{p.port or (443 if p.scheme.lower() == 'https' else 80)}"

    @classmethod
    def _cross_origin_headers(cls, headers: dict, from_url: str, to_url: str) -> dict:
        """Like browsers, never carry credentials (Authorization, explicit Cookie) to a different origin (scheme,
        host or port), e.g. on a redirect."""
        if cls._origin(from_url) == cls._origin(to_url):
            return headers
        return {k: v for k, v in headers.items() if k.lower() not in SENSITIVE_HEADERS}

    def safe_get(self, url: str, max_bytes: int = 20_000_000) -> tuple[int, dict, bytes]:
        """GET through the browser context (with its cookies), applying the address guard to every redirect hop.
        Used for resources the page didn't load itself, such as source maps."""
        for _ in range(MAX_REDIRECTS + 1):
            ok, why = self.guard.allowed(url)
            if not ok:
                raise ToolError(f"Blocked: {why}")
            try:
                scope.enforce(url, "page")
            except scope.ScopeError as e:
                raise ToolError(f"Blocked: {e}")
            try:
                resp = self._context.request.get(url, max_redirects=0, timeout=REQUEST_TIMEOUT_MS)
            except self._PWError as e:
                raise ToolError(f"request failed: {_first_line(e, 200)}")
            location = resp.headers.get("location")
            if 300 <= resp.status < 400 and location:
                url = urljoin(url, location)
                self._dispose(resp)
                continue
            try:
                return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.body()[:max_bytes]
            finally:
                self._dispose(resp)
        raise ToolError(f"more than {MAX_REDIRECTS} redirects")

    def safe_request(self, method: str, url: str, headers: dict, data: str | None,
                     max_bytes: int = 5_000_000) -> tuple[str, Any, bytes, list[str]]:
        """Any-method request through the browser context (its cookies apply), with the address guard on every
        redirect hop and credentials dropped when a hop changes origin. Returns (final url, response, body,
        redirect chain). The response is disposed; its status and headers stay readable."""
        hops: list[str] = []
        for _ in range(MAX_REDIRECTS + 1):
            ok, why = self.guard.allowed(url)
            if not ok:
                raise ToolError(f"Blocked: {why}")
            try:
                scope.enforce(url, "agent")
            except scope.ScopeError as e:
                raise ToolError(f"Blocked: {e}")
            try:
                resp = self._context.request.fetch(url, method=method, headers=headers, data=data,
                                                   max_redirects=0, timeout=REQUEST_TIMEOUT_MS)
            except self._PWError as e:
                raise ToolError(f"request failed: {_first_line(e, 200)}")
            location = resp.headers.get("location")
            if 300 <= resp.status < 400 and location:
                target = urljoin(url, location)
                headers = self._cross_origin_headers(headers, url, target)
                if resp.status in (301, 302, 303) and method not in ("GET", "HEAD"):
                    method, data = "GET", None
                    headers = {k: v for k, v in headers.items() if k.lower() not in ("content-type", "content-length")}
                hops.append(f"{resp.status} -> {target}")
                self._dispose(resp)
                url = target
                continue
            try:
                return url, resp, resp.body()[:max_bytes], hops
            finally:
                self._dispose(resp)
        raise ToolError(f"more than {MAX_REDIRECTS} redirects")

    def close(self) -> None:
        """Close politely (bounded by the watchdog), then make sure none of our Chromium processes survive."""
        try:
            with self._watchdog(CLOSE_DEADLINE_S):
                for closer in (lambda: self._browser and self._browser.close(), lambda: self._pw and self._pw.stop()):
                    try:
                        closer()
                    except Exception:
                        pass
        finally:
            self._kill(self._process_tree())
            self._stop_proxy()
            self._pw = self._browser = self._context = self.page = None
            self.tabs = []

    def _stop_proxy(self) -> None:
        if self._proxy is not None:
            self._proxy.close()
            self._proxy = None

    def abandon(self) -> None:
        """Drop the session WITHOUT calling Playwright: used when a call was cut off mid-flight (watchdog
        Deadline) and Playwright's state can't be trusted. Kills our Chromium and driver processes directly."""
        self._kill(self._process_tree() + list(self._driver_pids))
        self._driver_pids = []
        self._stop_proxy()
        self._pw = self._browser = self._context = self.page = None
        self.tabs = []
        # Playwright's sync API drives an asyncio loop inside a greenlet. An exception raised by a signal handler
        # (Deadline, Ctrl+C) can escape it without the loop's cleanup, leaving this thread marked as "running a
        # loop", and every later sync_playwright() then fails ("Cannot run the event loop while another loop
        # is running"). We are in plain sync code here, so any running-loop marker is stale: clear it.
        if asyncio._get_running_loop() is not None:
            asyncio._set_running_loop(None)

    @staticmethod
    def _kill(pids: list[int]) -> None:
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass

    @staticmethod
    def _children() -> list[int]:
        """Direct child processes of this Python process (via /proc)."""
        me, kids = os.getpid(), []
        for entry in os.listdir("/proc"):
            if entry.isdigit():
                try:
                    with open(f"/proc/{entry}/stat", "rb") as f:
                        if int(f.read().rsplit(b")", 1)[1].split()[1]) == me:
                            kids.append(int(entry))
                except (OSError, ValueError, IndexError):
                    continue
        return kids

    # ---- watchdog --------------------------------------------------------------------------------------
    def _process_tree(self) -> list[int]:
        """PIDs of the Chromium process carrying our marker, plus all of its descendants (via /proc)."""
        procs: dict[int, tuple[int, bytes]] = {}
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/stat", "rb") as f:
                    ppid = int(f.read().rsplit(b")", 1)[1].split()[1])
                with open(f"/proc/{entry}/cmdline", "rb") as f:
                    cmd = f.read()
            except (OSError, ValueError, IndexError):
                continue
            procs[int(entry)] = (ppid, cmd)
        tree = {pid for pid, (_, cmd) in procs.items() if self.marker.encode() in cmd}
        grew = True
        while grew:
            grew = False
            for pid, (ppid, _) in procs.items():
                if ppid in tree and pid not in tree:
                    tree.add(pid)
                    grew = True
        return sorted(tree)

    @contextmanager
    def _watchdog(self, seconds: float):
        fired = threading.Event()

        def kill() -> None:  # runs on a timer thread; touches only /proc and signals, never Playwright
            fired.set()
            self._kill(self._process_tree())

        timer = threading.Timer(seconds, kill)
        timer.daemon = True
        timer.start()
        try:
            yield fired
        finally:
            timer.cancel()

    def guarded(self, seconds: float, action: Callable[[], Any]) -> Any:
        """Run `action` under the watchdog. If it fires, discard the session and report a clear error."""
        message = (f"The browser stopped responding for {seconds:.0f}s (a page or script may be stuck in a loop). "
                   "It was stopped and this browser session was discarded; call browser_open to start again.")
        self.guard.count = 0  # the request budget is per browser call
        self.budget_aborted = 0
        with self._watchdog(seconds) as fired:
            try:
                result = action()
            except ToolError:
                if fired.is_set():
                    self.close()
                    raise ToolError(message)
                raise
            except Exception:
                if fired.is_set():
                    self.close()
                    raise ToolError(message)
                raise
        if fired.is_set():
            self.close()
            raise ToolError(message)
        return result

    # ---- network guard ---------------------------------------------------------------------------------
    def _on_new_page(self, p) -> None:
        if self.page is not None:  # popups / target=_blank / browser_tabs new: keep as a tab (up to MAX_TABS)
            self._adopt(p)

    def _main_frame_page(self, request):
        """The tab whose top-level document this request is (any tab), or None for other requests."""
        try:
            if request.is_navigation_request() and request.frame.parent_frame is None:
                return request.frame.page
        except Exception:
            pass
        return None

    def _is_main_navigation(self, request) -> bool:
        return self._main_frame_page(request) is self.page and self.page is not None

    def _vet(self, url: str, tunnel: bool = False) -> tuple[bool, str, str | None]:
        """Egress proxy check for one destination: the session's guard, the assessment scope (a tunnel shows only
        host and port; a plain-http hop shows the whole URL), then a fresh DNS resolution in which every address
        must be public. Returns the address to connect to."""
        ok, why = self.guard.allowed(url)
        if not ok:
            return False, why, None
        try:
            scope.enforce(url, "tunnel" if tunnel else "page", count=False)
        except scope.ScopeError as e:
            return False, str(e), None
        try:
            checked = check_url(url)
        except BlockedURLError as e:
            return False, str(e), None
        return True, "", getattr(checked, "ip", None)

    def _proxy_blocked(self, target: str, why: str) -> None:
        self.guard.block(target, f"egress check: {why}")

    def _handle_route(self, route) -> None:
        """First check for every request the page starts: budget and address guard. Allowed requests continue
        natively through the egress proxy, which checks every hop (redirects included) again and streams."""
        request = route.request
        req_url = request.url
        self.guard.count += 1
        if self.guard.count > self.request_budget:
            self.budget_aborted += 1
            self.guard.block(req_url, f"request budget for this browser call used up ({self.request_budget}; "
                                      "it resets on the next browser call)")
            return route.abort("blockedbyclient")
        ok, why = self.guard.allowed(req_url)
        if not ok:
            self.guard.block(req_url, why)
            return route.abort("blockedbyclient")
        try:  # a top-level navigation aims at a site (targets only); anything else is a page resource
            scope.enforce_credential(request.method, req_url)  # e.g. a login form submitted by a script
            scope.enforce(req_url, "agent" if self._main_frame_page(request) is not None else "page")
        except scope.ScopeError as e:
            self.guard.block(req_url, str(e))
            return route.abort("blockedbyclient")
        return route.continue_()

    def _handle_ws(self, ws) -> None:
        ok, why = self.guard.allowed(ws.url)
        if ok:
            try:
                scope.enforce(ws.url, "page")
            except scope.ScopeError as e:
                ok, why = False, str(e)
        if not ok:
            self.guard.block(ws.url, why)
            ws.close()
            return
        ws.connect_to_server()

    # ---- actions ---------------------------------------------------------------------------------------
    def _settle(self, ms: int) -> None:
        try:
            self.page.wait_for_load_state("networkidle", timeout=ms)
        except self._PWError:
            pass  # pages that poll constantly never go idle; use what has loaded

    def navigate(self, url: str) -> None:
        try:
            check_url(url)
            scope.enforce(url, "agent", count=False)  # the route handler counts the request itself
        except (BlockedURLError, scope.ScopeError) as e:
            raise ToolError(f"Blocked: {e}")
        self.redirect_chain = []
        self.nav_start = url
        self.refs.clear()  # element refs belong to the old document
        self._frame_tags.clear()
        self._doc_ids.clear()
        blocks_before = len(self.guard.blocked)
        try:
            main = self.page.goto(url, wait_until="domcontentloaded", timeout=NAV_TIMEOUT_MS)
        except self._PWError as e:
            self._let_error_page_commit(str(e))
            # only blocks from THIS navigation (older ones would misattribute the failure)
            detail = "; ".join(f"{u[:150]} <- {why}" for u, why in self.guard.blocked[blocks_before:][-3:])
            raise ToolError(f"Navigation failed: {_first_line(e, 200)}"
                            + (f". Blocked by harness: {detail}" if detail else ""))
        if main is not None:
            self.redirect_chain = [r.url for r in self._chain(main.request)[1:]]
        self.main_status = main.status if main else None
        self._settle(IDLE_WAIT_MS)

    def _let_error_page_commit(self, error: str) -> None:
        """A failed navigation (blocked, refused...) commits Chromium's error page a moment AFTER goto has thrown; if
        the next navigation starts first, that late commit interrupts it. Wait (bounded) for it here instead."""
        if "net::ERR_ABORTED" in error or "chrome-error://" in error:
            return
        try:
            if not self.page.url.startswith("chrome-error://"):
                self.page.wait_for_event("framenavigated", predicate=lambda f: f.parent_frame is None
                                         and f.url.startswith("chrome-error://"), timeout=1500)
        except Exception:
            pass

    def evaluate(self, script: str) -> str:
        """Run JavaScript in the page.

        Scripts without `await` run in CDP REPL mode, like the DevTools console (the last expression's value is
        returned); the CDP execution timeout stops synchronous loops. REPL mode waits internally for a pending
        top-level await and ignores the timeout (verified), so scripts that use `await` run as the body of an
        async function instead: that returns a promise at once, which is raced against a timer, and the value
        comes from `return`. A top-level `return` is a parse error in REPL mode; a parse error means nothing
        ran, so such scripts are retried wrapped in an async function."""
        cdp = self._context.new_cdp_session(self.page)

        def run(expression: str, repl: bool) -> dict:
            params = {"expression": expression, "awaitPromise": False, "returnByValue": False,
                      "includeCommandLineAPI": True,  # DevTools helpers: $, $$, $x, ...
                      "timeout": JS_TIMEOUT_MS}       # stops synchronous infinite loops
            if repl:
                params["replMode"] = True
            return cdp.send("Runtime.evaluate", params)

        wrapped = f"(async () => {{\n{script}\n}})()"
        try:
            if re.search(r"\bawait\b", script):
                res = run(wrapped, repl=False)
            else:
                res = run(script, repl=True)
                desc = ((res.get("exceptionDetails") or {}).get("exception") or {}).get("description") or ""
                if "Illegal return" in desc:
                    res = run(wrapped, repl=False)
            obj = res.get("result") or {}
            if "exceptionDetails" not in res and obj.get("objectId"):
                # Objects and promises: wait (bounded) and serialize by value.
                res = cdp.send("Runtime.callFunctionOn", {
                    "objectId": obj["objectId"], "awaitPromise": True, "returnByValue": True,
                    "functionDeclaration": (
                        "function () { return Promise.race([Promise.resolve(this), new Promise((_, reject) => "
                        f"setTimeout(() => reject(new Error('script timed out after {JS_TIMEOUT_MS // 1000}s')), "
                        f"{JS_TIMEOUT_MS}))]); }}")})
        except self._PWError as e:
            if "Internal error" in str(e):
                # Seen when the CDP execution timeout stops a synchronous loop: the page stays frozen afterwards.
                self.close()
                raise ToolError(f"The script ran for more than {JS_TIMEOUT_MS // 1000}s and was stopped. The page "
                                "was left unresponsive, so this browser session was discarded; call browser_open "
                                "to start again.")
            return f"Script could not run: {_first_line(e)}"
        finally:
            try:
                cdp.detach()
            except Exception:
                pass
        self._settle(SCRIPT_IDLE_WAIT_MS)
        if "exceptionDetails" in res:
            ex = res["exceptionDetails"]
            msg = (ex.get("exception") or {}).get("description") or ex.get("text") or "unknown error"
            return f"Script threw an error:\n{truncate_middle(msg, 1500)}"
        result = res.get("result") or {}
        if result.get("type") == "undefined":
            hint = ("scripts that use await must end with `return <value>`" if re.search(r"\bawait\b", script)
                    else "end the script with the expression whose value you want")
            return f"Result: undefined ({hint})"
        if "value" in result:
            dumped = json.dumps(result["value"], indent=2, ensure_ascii=False, default=str)
            return "Result:\n" + truncate_middle(dumped, JS_RESULT_CHARS)
        return f"Result: {result.get('description') or result.get('type')} (not JSON-serializable)"

    def screenshot(self, ctx: ToolContext) -> str:
        png = self.page.screenshot(full_page=False)
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-{hashlib.sha1(self.page.url.encode()).hexdigest()[:8]}.png"
        dfd = open_dir_chain(ctx.cfg.workspace, ["screenshots"], create=True)
        try:
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=dfd)
        finally:
            os.close(dfd)
        with os.fdopen(fd, "wb") as fh:
            fh.write(png)
        return f"screenshots/{name}"

    # ---- reporting -------------------------------------------------------------------------------------
    def _new(self, name: str, items: list) -> list:
        start = self._cursor[name]
        self._cursor[name] = len(items)
        return items[start:]

    def report(self, *, include_text: bool, capture_json: bool = False, label: str = "since the last browser call") -> str:
        page = self.page
        try:
            title = page.title()
        except self._PWError:
            title = ""
        sections = [f"Current URL: {page.url}", f"Title: {title}"]
        if len(self.tabs) > 1:
            sections.insert(0, f"Tab {self.tab_number(page)} (of {len(self.tabs)} open; evidence below is for this tab "
                               "unless labelled)")
        if self.main_status is not None:
            sections.append(f"HTTP status (last navigation): {self.main_status}")
        if self.redirect_chain:
            sections.append(f"Redirect chain: {self.nav_start} -> " + " -> ".join(self.redirect_chain))
        if include_text:
            try:
                _, text = html_to_text(page.content(), page.url)
                if not text.strip():
                    text = page.inner_text("body", timeout=3000)
            except self._PWError:
                text = ""
            from .devtools import hide_passwords, password_values
            text = hide_passwords(text, password_values(self))
            budget = self.cfg.fetch_char_budget
            if len(text) > budget:
                text = text[:budget] + f"\n... [truncated to ~{self.cfg.fetch_token_budget} tokens]"
            sections += ["", "--- Page text ---", text or "(no text)"]

        new_responses = self._new("responses", self.responses)
        listed = []
        for r in new_responses[:MAX_LISTED_REQUESTS]:
            ctype = (r.headers.get("content-type") or "").split(";")[0]
            listed.append(f"{r.request.method} {r.status} {r.request.resource_type:<10} {ctype:<28} {r.url[:200]}")
        more = f", first {MAX_LISTED_REQUESTS} shown" if len(new_responses) > MAX_LISTED_REQUESTS else ""
        sections += ["", f"--- Network requests {label} ({len(new_responses)}{more}) ---", "\n".join(listed) or "(none)"]

        blocked = self._new("blocked", self.guard.blocked)
        if blocked:
            sections += ["", f"--- Blocked by harness ({len(blocked)}) ---",
                         "\n".join(f"{u[:200]}  <- {why}" for u, why in blocked[:30])]
        if self.budget_aborted:
            sections += ["", f"--- HARNESS LIMIT: {self.budget_aborted} request(s) aborted ---",
                         f"This browser call passed its request budget ({self.request_budget}, BROWSER_REQUEST_BUDGET), "
                         "so the harness aborted the rest. The page may look broken because of the harness, not the "
                         "site. The budget resets on the next browser call."]
        if self.dropped_exchanges:
            sections.append(f"(Capture limit reached: {self.dropped_exchanges} later request(s) were not recorded.)")
        failed = self._new("failed", self.failed)
        if failed:
            sections += ["", f"--- Failed requests ({len(failed)}) ---",
                         "\n".join(f"{u[:200]}  ({why})" for u, why in failed[:30])]
        console = self._new("console", self.console)
        if console:
            sections += ["", f"--- Console output ({len(console)}) ---", "\n".join(console[-40:])]
        opened = self._new("new_tabs", self.new_tabs)
        if opened:
            listed = [f"tab {self.tabs.index(p)}: {p.url[:200]}" for p in opened if p in self.tabs]
            if listed:
                sections += ["", "--- New tabs opened by the page (switch with browser_tabs) ---", "\n".join(listed)]
        popups = self._new("popups", self.popups)
        if popups:
            sections += ["", f"--- Popups closed (more than {MAX_TABS} tabs) ---", "\n".join(u[:200] for u in popups)]
        dialogs = self._new("dialogs", self.dialogs)
        if dialogs:
            sections += ["", f"--- JavaScript dialogs ({len(dialogs)}) ---",
                         "\n".join(f"[{d['type']}] {d['message']!r} -> {d['answer']}" for d in dialogs[-20:]),
                         "(Change how confirm/prompt dialogs are answered with browser_action(action='dialog').)"]
        if capture_json:
            bodies = []
            for r in new_responses:
                if len(bodies) >= MAX_JSON_BODIES:
                    break
                ctype = (r.headers.get("content-type") or "").lower()
                if r.request.resource_type in ("xhr", "fetch") and "json" in ctype:
                    try:
                        body = r.text()
                    except self._PWError:
                        continue
                    cut = body[:JSON_BODY_CHARS] + (f"... [{len(body)} chars]" if len(body) > JSON_BODY_CHARS else "")
                    bodies.append(f"## {r.request.method} {r.url[:200]}\n{cut}")
            if bodies:
                sections += ["", "--- JSON responses ---", "\n\n".join(bodies)]
        return "\n".join(sections)


# ---- tools ---------------------------------------------------------------------------------------------

def close_session(ctx: ToolContext) -> None:
    if getattr(ctx, "browser", None) is not None:
        ctx.browser.close()
        ctx.browser = None


def _open_session(ctx: ToolContext, create: bool) -> BrowserSession:
    session = getattr(ctx, "browser", None)
    if session is None or not session.is_open:
        if not create:
            raise ToolError("No browser page is open. Call browser_open first.")
        session = BrowserSession(ctx.cfg)
        session.start()
        ctx.browser = session
    return session


def browse(args: dict, ctx: ToolContext) -> str:
    session = BrowserSession(ctx.cfg)
    session.start()

    def action():
        session.navigate(args["url"])
        body = session.report(include_text=True, capture_json=bool(args.get("capture_json")), label="")
        shot = f"\nScreenshot saved to workspace: {session.screenshot(ctx)}" if args.get("screenshot") else ""
        return wrap_untrusted(session.page.url, "browse", body) + shot

    try:
        return session.guarded(OPEN_DEADLINE_S, action)
    finally:
        session.close()


def open_with_profile(ctx: ToolContext, profile: str, state: dict | None = None,
                      session_storage: dict | None = None) -> "BrowserSession":
    """Replace the current session with one that carries a saved login (cookies, storage, IndexedDB and
    sessionStorage)."""
    from .. import profiles
    if state is None:
        try:
            state, session_storage = profiles.load_full(ctx.cfg.profiles_dir, profile)
        except profiles.ProfileError as e:
            raise ToolError(str(e))
    close_session(ctx)
    session = BrowserSession(ctx.cfg)
    session.start(storage_state=state, session_storage=session_storage)
    session.mark_logged_in(profile, state, getattr(ctx.cfg, "logged_in_approvals", True), ctx.log,
                           session_storage=session_storage)
    ctx.browser = session
    return session


def browser_open(args: dict, ctx: ToolContext) -> str:
    current = getattr(ctx, "browser", None)
    if args.get("profile") and not (current and current.is_open and current.profile_name == args["profile"]):
        session = open_with_profile(ctx, args["profile"])
    else:
        session = _open_session(ctx, create=True)

    def action():
        session.navigate(args["url"])
        body = session.report(include_text=True, capture_json=bool(args.get("capture_json")))
        return wrap_untrusted(session.page.url, "browser_open", body)

    return session.guarded(OPEN_DEADLINE_S, action)


def browser_run_js(args: dict, ctx: ToolContext) -> str:
    session = _open_session(ctx, create=False)
    script = args["script"]
    if not script.strip():
        raise ToolError("script is empty")
    warnings = []
    if ctx.web_content_this_turn:
        warnings.append("Proposed after reading web content. A web page may have suggested this script.")
    elif ctx.web_content_in_session:
        warnings.append("Web content was read earlier in this session.")
    where = session.page.url
    warnings += session.approval_warnings()
    from .base import auto_mode
    if (ctx.cfg.approve_page_scripts or session.strict) and not auto_mode(ctx):
        warnings.append("Runs inside the sandboxed browser page (no access to your files). Network requests it "
                        "makes are still checked against the private-address blocklist.")
        try:
            approved = ctx.approver(script, where, warnings, "page_js") is True  # strictly True, not merely truthy
        except Exception:
            approved = False
        decision = "approved" if approved else "denied"
    else:
        approved, decision = True, "auto"
        if ctx.display:
            try:
                ctx.display("page_js", where, script, warnings)
            except Exception:
                pass
    if ctx.log:
        ctx.log.event("approval", tool="browser_run_js", script=script, page=where, warnings=warnings,
                      decision=decision)
    if not approved:
        return ("The user DENIED this script; it was NOT run. Do not retry it. "
                "Ask the user how they want to proceed.")
    def action():
        result = session.evaluate(script)
        session.let_new_tabs_load()
        body = result + "\n\n" + session.report(include_text=False, capture_json=bool(args.get("capture_json")))
        return wrap_untrusted(session.page.url, "browser_run_js", body)

    return session.guarded(JS_DEADLINE_S, action)


def browser_read(args: dict, ctx: ToolContext) -> str:
    session = _open_session(ctx, create=False)

    def action():
        body = session.report(include_text=bool(args.get("include_text", True)),
                              capture_json=bool(args.get("capture_json")))
        shot = f"\nScreenshot saved to workspace: {session.screenshot(ctx)}" if args.get("screenshot") else ""
        return wrap_untrusted(session.page.url, "browser_read", body) + shot

    return session.guarded(READ_DEADLINE_S, action)


def browser_close(args: dict, ctx: ToolContext) -> str:
    if getattr(ctx, "browser", None) is None:
        return "No browser session was open."
    close_session(ctx)
    return "Browser session closed; its page, cookies and storage were discarded."


_URL = {"type": "string", "description": "http:// or https:// URL"}
_JSON = {"type": "boolean", "description": "Include bodies of JSON XHR/fetch responses (default false)"}
_SHOT = {"type": "boolean", "description": "Save a PNG screenshot into workspace/screenshots (default false)"}

BROWSE_TOOL = Tool(
    "browse", "One-shot: load a page in a headless Chromium browser (runs JavaScript, no window), return the "
    "rendered text and every network request, then close it. Use browser_open instead if you need to interact.",
    {"type": "object", "properties": {"url": _URL, "capture_json": _JSON, "screenshot": _SHOT}, "required": ["url"]},
    browse, returns_web_content=True)

BROWSER_TOOLS = [
    Tool("browser_open", "Open a URL in the persistent headless browser session and keep it open for "
         "browser_run_js / browser_read. Returns rendered text and network requests.",
         {"type": "object", "properties": {"url": _URL, "capture_json": _JSON,
                                           "profile": {"type": "string", "description": "Open with a saved login "
                                                       "(from browser_handoff), e.g. 'github'"}}, "required": ["url"]},
         browser_open, returns_web_content=True),
    Tool("browser_run_js", "Run JavaScript in the open page, like typing into the DevTools console: the value of the "
         "last expression is returned (as JSON) and DevTools helpers such as $$('a') work. If the script uses "
         "`await`, end it with `return <value>`. Can click elements, "
         "fill inputs, read the DOM, or call the page's own functions and APIs. Scripts may need the user's approval. "
         "Returns the result, console output, and network requests made since the last browser call. "
         f"Times out after {JS_TIMEOUT_MS // 1000}s.",
         {"type": "object", "properties": {"script": {"type": "string", "description": "JavaScript to run in the page"},
                                           "capture_json": _JSON}, "required": ["script"]},
         browser_run_js, returns_web_content=True, needs_session=True),
    Tool("browser_read", "Re-read the open page: current URL, title, text, and network requests and console output "
         "since the last browser call. Optionally save a screenshot.",
         {"type": "object", "properties": {"include_text": {"type": "boolean", "description": "Include page text (default true)"},
                                           "capture_json": _JSON, "screenshot": _SHOT}, "required": []},
         browser_read, returns_web_content=True, needs_session=True),
    Tool("browser_close", "Close the browser session and discard its page, cookies and storage.",
         {"type": "object", "properties": {}, "required": []}, browser_close, needs_session=True),
]
