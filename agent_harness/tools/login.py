"""Hand the browser to the human and back: browser_handoff.

When a site needs a person (sign in, two-factor code, CAPTCHA, cookie consent with a real choice), the model calls
browser_handoff. A VISIBLE Chromium window opens on the user's desktop (WSLg) with the session's current cookies and
storage, at the current page. The user does what's needed there and presses Enter in the Ultron terminal. The
window's cookies, localStorage and IndexedDB are then loaded back into the model's headless session, which continues
from the page the user ended on, and are saved as a login profile for next time (browser_open(profile=...)).

Security:
- The model never sees what the user types: the visible window is a separate browser with no listeners, no request
  capture and no logging. Only the resulting storage state comes back.
- The loaded session is marked logged in: its cookie/token values are hidden from every tool result and the logs,
  and (LOGGED_IN_APPROVALS, default on) page actions, scripts, replays and traces ask the user first.
- Profiles are saved outside the workspace (PROFILES_DIR, 0700/0600).
- The visible window is driven by the user, like any browser; the sandbox firewall still blocks the local network.
  The model's own session keeps the address guard on every request.
"""
from __future__ import annotations

import os

from .. import scope
from ..netguard import BlockedURLError, check_url
from .base import Tool, ToolContext, ToolError, wrap_untrusted

HANDOFF_HEADLESS = False   # tests run the "visible" window headless and drive it through _handoff_page
_handoff_page = None
CANCEL_WORDS = ("cancel", "c", "abort", "no", "n", "stop")


def _has_display() -> bool:
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def browser_handoff(args: dict, ctx: ToolContext) -> str:
    global _handoff_page
    from .. import profiles
    from .browser import (LAUNCH_ARGS, NAV_TIMEOUT_MS, OPEN_DEADLINE_S, BrowserSession, close_session,
                          open_with_profile)
    if getattr(ctx, "ask_user", None) is None:
        raise ToolError("there is no user at the terminal to hand the browser to (non-interactive run); tell the user "
                        "what needs a person and stop")
    if not HANDOFF_HEADLESS and not _has_display():
        raise ToolError("no display is available to open a visible browser window (WSLg: DISPLAY/WAYLAND_DISPLAY "
                        "not set); ask the user to start Ultron from a WSL terminal with WSLg")
    reason = (args.get("reason") or "Sign in").strip()[:300]
    s = getattr(ctx, "browser", None)
    url = args.get("url") or (s.page.url if s is not None and s.is_open else "")
    if not url:
        raise ToolError("give url (no browser page is open)")
    try:
        check_url(url)
    except BlockedURLError as e:
        raise ToolError(f"Blocked: {e}")
    name = args.get("profile") or (s.profile_name if s is not None and s.logged_in else profiles.default_name(url))
    try:
        profiles._path(ctx.cfg.profiles_dir, name)  # validate the name before anyone is asked anything
    except profiles.ProfileError as e:
        raise ToolError(str(e))

    if s is None or not s.is_open:  # need a Playwright instance; start from the saved profile if there is one
        state, session_storage = None, None
        if name in profiles.list_names(ctx.cfg.profiles_dir):
            state, session_storage = profiles.load_full(ctx.cfg.profiles_dir, name)
        s = BrowserSession(ctx.cfg)
        s.start(storage_state=state, session_storage=session_storage)
        ctx.browser = s
    visible = {}

    def open_window():
        start_state = s.export_state()
        start_session = s.export_session_storage()  # not part of Playwright's storage state
        # The marker ties the window's processes to this session, so the watchdog and close() clean them up too.
        # Same egress proxy as the session: the window's traffic gets the same per-hop destination checks.
        browser = s._pw.chromium.launch(headless=HANDOFF_HEADLESS, chromium_sandbox=True, args=LAUNCH_ARGS + [s.marker],
                                        **({"proxy": s._proxy.playwright_proxy} if s._proxy else {}))
        context = browser.new_context(storage_state=start_state, accept_downloads=False, no_viewport=True)
        s.restore_session_storage(context, start_session)
        page = context.new_page()
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=NAV_TIMEOUT_MS)
        except s._PWError:
            pass  # the user can still navigate in the window
        visible.update(browser=browser, context=context, page=page)

    s.guarded(OPEN_DEADLINE_S, open_window)
    _handoff_page = visible["page"]
    try:
        answer = ctx.ask_user(
            f"A browser window has opened on your desktop at {url}\n"
            f"Ultron needs you to: {reason}\n"
            "Do that in the window (sign in, enter a code, solve the check...). Ultron can't see what you type there.\n"
            "Then come back here and press Enter to hand the browser back, or type 'cancel'.")
    finally:
        _handoff_page = None
    if answer is None or answer.strip().lower() in CANCEL_WORDS:
        s.guarded(30, lambda: visible["browser"].close())
        if ctx.log:
            ctx.log.event("handoff", url=url, result="cancelled")
        return "The user cancelled the hand-off. Nothing was changed or saved."

    captured = {}

    def take_back():
        page = visible["page"]
        open_pages = [p for p in visible["context"].pages if not p.is_closed()]
        captured["url"] = (page.url if not page.is_closed() else (open_pages[-1].url if open_pages else url))
        try:
            captured["state"] = visible["context"].storage_state(indexed_db=True)
        except TypeError:
            captured["state"] = visible["context"].storage_state()
        captured["session"] = s.export_session_storage(visible["context"])
        visible["browser"].close()

    s.guarded(30, take_back)
    state, final_url, session_storage = captured["state"], captured["url"], captured["session"]
    saved = ""
    if args.get("save", True):
        path = profiles.save(ctx.cfg.profiles_dir, name, state, session_storage)
        saved = f" Saved as login profile {name!r} (reuse later with browser_open(url, profile={name!r}))."
        if ctx.log:
            ctx.log.event("profile_saved", profile=name, path=str(path), cookies=len(state.get("cookies", [])))
    session = open_with_profile(ctx, name, state, session_storage)
    try:  # the user may have ended somewhere the agent can't go (an internal address, or the login provider
        check_url(final_url)  # that a scope lists only as a page resource): go back to where the hand-off began
        scope.enforce(final_url, "agent", count=False)
    except (BlockedURLError, scope.ScopeError):
        final_url = url

    def show():
        session.navigate(final_url)
        return session.report(include_text=True, label="")

    body = session.guarded(OPEN_DEADLINE_S, show)
    if ctx.log:
        ctx.log.event("handoff", url=url, final_url=final_url, result="returned", profile=name)
    note = (f"The user finished ({reason}) and handed the browser back; you are now on their logged-in session.{saved} "
            "Cookie and token values are hidden from you. "
            + ("Page actions, scripts, replays and traces on this session ask the user first." if session.strict else ""))
    return note + "\n\n" + wrap_untrusted(session.page.url, "browser_handoff", body)


HANDOFF_TOOL = Tool(
    "browser_handoff", "Hand the browser to the user when a site needs a person: signing in, a two-factor code, a "
    "CAPTCHA, or a choice only they should make. A visible browser window opens on their desktop with the current "
    "session at the current page (or url); they do it and hand back, and you continue logged in from where they "
    "ended. The login is saved as a profile for browser_open(profile=...). You never see what they type.",
    {"type": "object", "properties": {
        "reason": {"type": "string", "description": "What the user should do, e.g. 'Sign in to GitHub'"},
        "url": {"type": "string", "description": "Where to open the window (default: the current page)"},
        "profile": {"type": "string", "description": "Name to save the login under (default: the site's host)"},
        "save": {"type": "boolean", "description": "Save the login as a profile (default true)"}},
     "required": ["reason"]},
    browser_handoff, returns_web_content=True)
