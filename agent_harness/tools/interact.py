"""Full interaction with the open browser session: tabs, history, mouse and keyboard beyond simple clicks,
file uploads from the workspace, device/network emulation, watching what changes, and replaying requests.

Security notes:
- Everything still runs in the same isolated browser context, so the address guard applies to every request
  (new tabs and replays included).
- Uploading a workspace file sends it to a website, so it ALWAYS asks the user, whatever APPROVE_PAGE_SCRIPTS
  says (a web page could otherwise talk the model into exfiltrating files).
- Replay acts on the site like a page script does: it follows APPROVE_PAGE_SCRIPTS.
"""
from __future__ import annotations

import mimetypes
import time
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .base import Tool, ToolContext, ToolError, truncate_middle, wrap_untrusted

MAX_UPLOAD_BYTES = 20_000_000
WATCH_MAX_S = 30

# ---- extra action verbs (called from webintel.browser_action) ------------------------------------------------

EXTRA_ACTIONS = ("back", "forward", "reload", "click_at", "dblclick", "right_click", "drag", "wheel", "keys", "upload")


def _center(s, ref=None, selector=None, frame=None, x=None, y=None) -> tuple[float, float]:
    if x is not None and y is not None:
        return float(x), float(y)
    from .devtools import target_element
    _, handle = target_element(s, ref, selector, frame)
    try:
        handle.scroll_into_view_if_needed(timeout=5000)
    except s._PWError:
        pass
    box = handle.bounding_box()
    if not box:
        raise ToolError("that element has no box on screen (hidden?); check it with browser_inspect")
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def upload_payload(ctx: ToolContext, files: str) -> list[dict]:
    """Workspace files -> Playwright file payloads (contents, never a filesystem path, go to the browser)."""
    from .files import _file_parts, _read_bytes
    payload, total = [], 0
    for raw in [f.strip() for f in (files or "").split(",") if f.strip()]:
        parts = _file_parts(raw)
        data, _ = _read_bytes(ctx, parts)
        total += len(data)
        if total > MAX_UPLOAD_BYTES:
            raise ToolError(f"uploads are limited to {MAX_UPLOAD_BYTES // 1_000_000} MB in total")
        name = parts[-1]
        payload.append({"name": name, "mimeType": mimetypes.guess_type(name)[0] or "application/octet-stream",
                        "buffer": data})
    if not payload:
        raise ToolError("'upload' needs files='path/in/workspace.ext' (comma-separate several)")
    return payload


def run_extra_action(s, ctx: ToolContext, act: str, args: dict, timeout: int) -> str:
    """Perform one of EXTRA_ACTIONS on the current page. Returns a short note (or '')."""
    page = s.page
    ref, selector, frame = args.get("ref"), args.get("selector"), args.get("frame")
    if act in ("back", "forward", "reload"):
        from .browser import NAV_TIMEOUT_MS
        fn = {"back": page.go_back, "forward": page.go_forward, "reload": page.reload}[act]
        resp = fn(wait_until="domcontentloaded", timeout=NAV_TIMEOUT_MS)
        s.refs.clear()
        if resp is None and act != "reload":
            return f"(no {act} history entry: the page didn't move)"
        return ""
    if act == "click_at":
        if args.get("x") is None or args.get("y") is None:
            raise ToolError("'click_at' needs x and y (page coordinates, e.g. from browser_screenshot / page_map layout)")
        page.mouse.click(float(args["x"]), float(args["y"]), button=args.get("button") or "left",
                         click_count=int(args.get("count") or 1))
        return ""
    if act in ("dblclick", "right_click"):
        if ref or selector:
            from .devtools import target_element
            _, handle = target_element(s, ref, selector, frame)
            if act == "dblclick":
                handle.dblclick(timeout=timeout)
            else:
                handle.click(button="right", timeout=timeout)
        else:
            x, y = _center(s, x=args.get("x"), y=args.get("y"))
            page.mouse.click(x, y, button="right" if act == "right_click" else "left",
                             click_count=2 if act == "dblclick" else 1)
        return ""
    if act == "drag":
        sx, sy = _center(s, ref, selector, frame, args.get("x"), args.get("y"))
        tx, ty = _center(s, args.get("to_ref"), args.get("to_selector"), args.get("to_frame"),
                         args.get("to_x"), args.get("to_y"))
        page.mouse.move(sx, sy)
        page.mouse.down()
        page.mouse.move((sx + tx) / 2, (sy + ty) / 2, steps=5)
        page.mouse.move(tx, ty, steps=10)
        page.mouse.up()
        return f"dragged from ({sx:.0f},{sy:.0f}) to ({tx:.0f},{ty:.0f})"
    if act == "wheel":
        if args.get("x") is not None and args.get("y") is not None:
            page.mouse.move(float(args["x"]), float(args["y"]))
        page.mouse.wheel(float(args.get("dx") or 0), float(args.get("dy") if args.get("dy") is not None else 600))
        return ""
    if act == "keys":
        if args.get("text") is None:
            raise ToolError("'keys' needs text: it is typed key by key into whatever has focus")
        page.keyboard.type(args["text"], delay=15)
        return ""
    if act == "upload":
        payload = args["_upload_payload"]
        from .devtools import target_element
        _, handle = target_element(s, ref, selector, frame)
        is_file_input = handle.evaluate("e => e.tagName === 'INPUT' && (e.type || '').toLowerCase() === 'file'")
        if is_file_input:
            handle.set_input_files(payload, timeout=timeout)
        else:  # a button that opens a file chooser
            with page.expect_file_chooser(timeout=timeout) as chooser:
                handle.click(timeout=timeout)
            chooser.value.set_files(payload, timeout=timeout)
        return f"uploaded {', '.join(p['name'] for p in payload)}"
    raise ToolError(f"unknown action {act!r}")


# ---- watching what changes -----------------------------------------------------------------------------------

WATCH_START_JS = r"""() => {
  const snap = (st) => { const o = {}; try { for (let i = 0; i < st.length; i++) { const k = st.key(i); o[k] = String(st.getItem(k)).slice(0, 300); } } catch (e) {} return o; };
  const w = {added: 0, removed: 0, attrs: {}, texts: [], addedSamples: [], removedSamples: [],
             url: location.href, title: document.title, local: snap(localStorage), session: snap(sessionStorage)};
  const label = (n) => n.nodeType === 1 ? `<${n.tagName.toLowerCase()}${n.id ? '#' + n.id : ''}${typeof n.className === 'string' && n.className.trim() ? '.' + n.className.trim().split(/\s+/)[0] : ''}> ${(n.innerText || '').trim().replace(/\s+/g, ' ').slice(0, 60)}` : null;
  w.obs = new MutationObserver((list) => {
    for (const m of list) {
      if (m.type === 'childList') {
        for (const n of m.addedNodes) { if (n.nodeType === 1) { w.added++; if (w.addedSamples.length < 15) w.addedSamples.push(label(n)); } }
        for (const n of m.removedNodes) { if (n.nodeType === 1) { w.removed++; if (w.removedSamples.length < 10) w.removedSamples.push(label(n)); } }
      } else if (m.type === 'attributes') {
        w.attrs[m.attributeName] = (w.attrs[m.attributeName] || 0) + 1;
      } else if (m.type === 'characterData' && w.texts.length < 15) {
        w.texts.push((m.target.textContent || '').trim().slice(0, 80));
      }
    }
  });
  w.obs.observe(document, {subtree: true, childList: true, attributes: true, characterData: true});
  Object.defineProperty(window, '__ultronWatch', {value: w, configurable: true, enumerable: false});
  return true;
}"""

WATCH_STOP_JS = r"""() => {
  const w = window.__ultronWatch;
  if (!w) return null;
  w.obs.disconnect();
  const snap = (st) => { const o = {}; try { for (let i = 0; i < st.length; i++) { const k = st.key(i); o[k] = String(st.getItem(k)).slice(0, 300); } } catch (e) {} return o; };
  const diff = (a, b) => { const out = []; for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) {
      if (!(k in a)) out.push(`+ ${k} = ${b[k]}`); else if (!(k in b)) out.push(`- ${k}`); else if (a[k] !== b[k]) out.push(`~ ${k} = ${b[k]}`); }
    return out.slice(0, 20); };
  const r = {added: w.added, removed: w.removed, attrs: w.attrs, texts: w.texts, addedSamples: w.addedSamples,
             removedSamples: w.removedSamples, urlBefore: w.url, url: location.href, titleBefore: w.title,
             title: document.title, local: diff(w.local, snap(localStorage)), session: diff(w.session, snap(sessionStorage))};
  delete window.__ultronWatch;
  return r;
}"""


def start_watch(s) -> dict:
    state = {"exchanges": len(s.exchanges), "console": len(s.console), "dialogs": len(s.dialogs),
             "ws": sum(len(w["frames"]) for w in s.websockets), "url": s.page.url, "page": s.page,
             "cookies": {(c["name"], c.get("domain")): c.get("value") for c in s._context.cookies()}, "js": False}
    try:
        state["js"] = bool(s.page.evaluate(WATCH_START_JS))
    except s._PWError:
        pass
    return state


def report_watch(s, state: dict) -> str:
    from .webintel import short_initiator
    lines = ["--- What changed ---"]
    dom = None
    if state["js"] and s.page is state["page"]:
        try:
            dom = s.page.evaluate(WATCH_STOP_JS)
        except s._PWError:
            dom = None
    if s.page.url != state["url"]:
        lines.append(f"URL: {state['url']} -> {s.page.url}")
    if dom is None:
        lines.append("DOM: the page navigated or reloaded, so element-level changes weren't tracked.")
    else:
        if dom["title"] != dom["titleBefore"]:
            lines.append(f"Title: {dom['titleBefore']!r} -> {dom['title']!r}")
        lines.append(f"DOM: {dom['added']} element(s) added, {dom['removed']} removed"
                     + (", attribute changes: " + ", ".join(f"{k}×{v}" for k, v in sorted(dom["attrs"].items(), key=lambda kv: -kv[1])[:10])
                        if dom["attrs"] else ""))
        lines += [f"  + {x}" for x in dom["addedSamples"] if x][:15]
        lines += [f"  - {x}" for x in dom["removedSamples"] if x][:10]
        lines += [f"  text: {t!r}" for t in dom["texts"]][:10]
        if dom["local"]:
            lines += ["localStorage:"] + [f"  {d}" for d in dom["local"]]
        if dom["session"]:
            lines += ["sessionStorage:"] + [f"  {d}" for d in dom["session"]]
    now = {(c["name"], c.get("domain")): c.get("value") for c in s._context.cookies()}
    changed = [f"  + {n} ({d})" for (n, d) in now if (n, d) not in state["cookies"]]
    changed += [f"  - {n} ({d})" for (n, d) in state["cookies"] if (n, d) not in now]
    changed += [f"  ~ {n} ({d})" for (n, d), v in now.items() if (n, d) in state["cookies"] and state["cookies"][(n, d)] != v]
    if changed:
        lines += ["Cookies:"] + changed[:20]
    new_ex = s.exchanges[state["exchanges"]:]
    if new_ex:
        lines.append(f"Requests ({len(new_ex)}):")
        for ex in new_ex[:25]:
            who = short_initiator(s, s.initiator_for(ex))
            lines.append(f"  #{ex['id']} {ex['method']} {ex['status']} {ex['type']} {ex['url'][:150]}" + (f"  {who}" if who else ""))
    else:
        lines.append("Requests: none")
    ws = sum(len(w["frames"]) for w in s.websockets) - state["ws"]
    if ws > 0:
        lines.append(f"WebSocket frames: {ws} (see browser_websockets)")
    console = s.console[state["console"]:]
    if console:
        lines += [f"Console ({len(console)}):"] + [f"  {c}" for c in console[-10:]]
    dialogs = s.dialogs[state["dialogs"]:]
    if dialogs:
        lines += ["Dialogs:"] + [f"  [{d['type']}] {d['message']!r} -> {d['answer']}" for d in dialogs]
    return "\n".join(lines)


def browser_watch(args: dict, ctx: ToolContext) -> str:
    seconds = max(1, min(int(args.get("seconds") or 5), WATCH_MAX_S))

    def action():
        from .webintel import _session
        s = _session(ctx)
        state = start_watch(s)
        s.page.wait_for_timeout(seconds * 1000)  # keeps Playwright's event loop running, unlike a sleep
        return wrap_untrusted(s.page.url, "browser_watch", f"Watched {s.page.url} for {seconds}s.\n\n" + report_watch(s, state))

    from .webintel import _guarded
    return _guarded(ctx, seconds + 30, action)


# ---- tabs ----------------------------------------------------------------------------------------------------

def browser_tabs(args: dict, ctx: ToolContext) -> str:
    act = (args.get("action") or "list").lower()
    if act not in ("list", "switch", "close", "new"):
        raise ToolError("action must be list, switch, close or new")

    def action():
        from .webintel import _session
        s = _session(ctx)
        note = ""
        if act in ("switch", "close"):
            if args.get("index") is None:
                raise ToolError(f"'{act}' needs index (see browser_tabs list)")
            i = int(args["index"])
            if not 0 <= i < len(s.tabs):
                raise ToolError(f"no tab {i}; there are {len(s.tabs)}")
            if act == "switch":
                s.switch_to(s.tabs[i])
                note = f"Switched to tab {i}."
            else:
                if len(s.tabs) == 1:
                    raise ToolError("can't close the last tab; use browser_close to end the session")
                target = s.tabs[i]
                was_current = target is s.page
                target.close()
                if target in s.tabs:
                    s.tabs.remove(target)
                if was_current:
                    s.switch_to(s.tabs[0])
                note = f"Closed tab {i}." + (" Now on tab 0." if was_current else "")
        elif act == "new":
            if not args.get("url"):
                raise ToolError("'new' needs a url")
            from .browser import MAX_TABS
            if len(s.tabs) >= MAX_TABS:
                raise ToolError(f"at most {MAX_TABS} tabs; close one first")
            page = s._context.new_page()
            s._adopt(page)
            if page in s.new_tabs:
                s.new_tabs.remove(page)  # we opened it; not "opened by the page"
            s.switch_to(page)
            s.navigate(args["url"])
            note = f"Opened tab {s.tabs.index(page)} and switched to it."
        rows = []
        for i, p in enumerate(s.tabs):
            try:
                title = p.title()
            except s._PWError:
                title = ""
            rows.append(f"{'*' if p is s.page else ' '} tab {i}: {title[:60]!r}  {p.url[:160]}")
        body = (note + "\n\n" if note else "") + "Tabs (* = current):\n" + "\n".join(rows)
        if act in ("switch", "new"):
            body += "\n\n" + s.report(include_text=act == "new", label="")
        return wrap_untrusted(s.page.url, "browser_tabs", body)

    from .browser import OPEN_DEADLINE_S
    from .webintel import _guarded
    return _guarded(ctx, OPEN_DEADLINE_S, action)


# ---- emulation -----------------------------------------------------------------------------------------------

DEVICES = {
    "iphone": {"width": 390, "height": 844, "scale": 3, "mobile": True,
               "ua": "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1"},
    "android": {"width": 412, "height": 915, "scale": 2.625, "mobile": True,
                "ua": "Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Mobile Safari/537.36"},
    "ipad": {"width": 820, "height": 1180, "scale": 2, "mobile": True,
             "ua": "Mozilla/5.0 (iPad; CPU OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1"},
    "desktop": {"width": 1280, "height": 900, "scale": 1, "mobile": False, "ua": None},
}
NETWORKS = {"slow3g": (400, 50_000, 50_000), "fast3g": (150, 200_000, 90_000), "none": None}


def browser_emulate(args: dict, ctx: ToolContext) -> str:
    def action():
        opts = dict(args)
        from .webintel import _session
        s = _session(ctx)
        page = s.page
        cdp, settings = s._emulation.get(page, (None, {}))
        if cdp is None:
            cdp = s._context.new_cdp_session(page)  # overrides last as long as this session stays attached
            cdp.send("Network.enable")
            s._emulation[page] = (cdp, settings)
        done = []
        if opts.get("reset"):
            for method, params in (("Emulation.clearDeviceMetricsOverride", {}),
                                   ("Emulation.setTouchEmulationEnabled", {"enabled": False}),
                                   ("Emulation.setLocaleOverride", {}), ("Emulation.setTimezoneOverride", {"timezoneId": ""}),
                                   ("Emulation.setCPUThrottlingRate", {"rate": 1}),
                                   ("Network.emulateNetworkConditions", {"offline": False, "latency": 0,
                                                                         "downloadThroughput": -1, "uploadThroughput": -1})):
                try:
                    cdp.send(method, params)
                except Exception:
                    pass
            if settings.get("ua_original"):
                cdp.send("Emulation.setUserAgentOverride", {"userAgent": settings["ua_original"]})
            page.set_viewport_size({"width": 1280, "height": 900})
            page.emulate_media(color_scheme="null", reduced_motion="null")  # "null" clears; None means "unchanged"
            s._context.set_offline(False)
            s._context.clear_permissions()
            settings.clear()
            done.append("reset everything to the default desktop browser")
        device = (opts.get("device") or "").lower()
        if device:
            if device not in DEVICES:
                raise ToolError(f"device must be one of {', '.join(DEVICES)}")
            d = DEVICES[device]
            opts = {**{"width": d["width"], "height": d["height"], "mobile": d["mobile"]}, **opts}
            if d["ua"] and not opts.get("user_agent"):
                opts["user_agent"] = d["ua"]
            settings["scale"] = d["scale"]
            done.append(f"device {device}")
        if opts.get("width") or opts.get("height"):
            w, h = int(opts.get("width") or 1280), int(opts.get("height") or 900)
            mobile = bool(opts.get("mobile"))
            page.set_viewport_size({"width": w, "height": h})
            cdp.send("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "mobile": mobile,
                                                            "deviceScaleFactor": settings.get("scale", 1) if mobile else 1})
            cdp.send("Emulation.setTouchEmulationEnabled", {"enabled": mobile, "maxTouchPoints": 5 if mobile else 1})
            settings["viewport"] = f"{w}x{h}" + (" mobile+touch" if mobile else "")
            done.append(f"viewport {settings['viewport']}")
        if opts.get("user_agent") or opts.get("locale"):
            if "ua_original" not in settings:
                settings["ua_original"] = page.evaluate("navigator.userAgent")
            if opts.get("user_agent"):
                settings["user_agent"] = opts["user_agent"]
                done.append("user agent set")
            if opts.get("locale"):
                # Intl formatting comes from the locale override; navigator.language and the Accept-Language
                # header come from the user-agent override's acceptLanguage.
                cdp.send("Emulation.setLocaleOverride", {"locale": opts["locale"]})
                settings["locale"] = opts["locale"]
                done.append(f"locale {opts['locale']}")
            ua = {"userAgent": settings.get("user_agent") or settings["ua_original"]}
            if settings.get("locale"):
                ua["acceptLanguage"] = settings["locale"]
            cdp.send("Emulation.setUserAgentOverride", ua)
        if opts.get("timezone"):
            try:
                cdp.send("Emulation.setTimezoneOverride", {"timezoneId": opts["timezone"]})
            except Exception as e:
                raise ToolError(f"invalid timezone {opts['timezone']!r}: {str(e).splitlines()[0][:120]}")
            settings["timezone"] = opts["timezone"]
            done.append(f"timezone {opts['timezone']}")
        if opts.get("color_scheme") or opts.get("reduced_motion") is not None:
            scheme = opts.get("color_scheme")
            if scheme and scheme not in ("dark", "light", "no-preference"):
                raise ToolError("color_scheme must be dark, light or no-preference")
            page.emulate_media(color_scheme=scheme or None,
                               reduced_motion="reduce" if opts.get("reduced_motion") else None)
            done.append(f"media: color-scheme {scheme or 'default'}" + (", reduced motion" if opts.get("reduced_motion") else ""))
        if opts.get("offline") is not None:
            s._context.set_offline(bool(opts["offline"]))
            done.append("offline" if opts["offline"] else "online")
        if opts.get("network"):
            net = opts["network"].lower()
            if net not in NETWORKS:
                raise ToolError(f"network must be one of {', '.join(NETWORKS)}")
            cond = NETWORKS[net]
            cdp.send("Network.emulateNetworkConditions", {"offline": False, "latency": cond[0] if cond else 0,
                                                          "downloadThroughput": cond[1] if cond else -1,
                                                          "uploadThroughput": cond[2] if cond else -1})
            done.append(f"network {net}")
        if opts.get("geolocation"):
            try:
                lat, lon = (float(x) for x in str(opts["geolocation"]).split(","))
            except ValueError:
                raise ToolError("geolocation must be 'latitude,longitude', e.g. '51.5072,-0.1276'")
            s._context.grant_permissions(["geolocation"])
            s._context.set_geolocation({"latitude": lat, "longitude": lon})
            done.append(f"geolocation {lat},{lon} (permission granted)")
        if opts.get("cpu_slowdown"):
            rate = max(1, min(int(opts["cpu_slowdown"]), 20))
            cdp.send("Emulation.setCPUThrottlingRate", {"rate": rate})
            done.append(f"CPU {rate}x slower")
        if not done:
            raise ToolError("nothing to change: give device, width/height, user_agent, locale, timezone, color_scheme, "
                            "reduced_motion, offline, network, geolocation, cpu_slowdown or reset")
        if opts.get("reload", True) and any(k in opts for k in ("user_agent", "locale", "timezone", "device")):
            page.reload(wait_until="domcontentloaded")
            s.refs.clear()
            done.append("reloaded so the page sees the new settings")
        check = page.evaluate("""() => ({ua: navigator.userAgent, lang: navigator.language,
            intl: Intl.DateTimeFormat().resolvedOptions().locale,
            tz: Intl.DateTimeFormat().resolvedOptions().timeZone, w: innerWidth, h: innerHeight,
            dark: matchMedia('(prefers-color-scheme: dark)').matches, touch: navigator.maxTouchPoints, online: navigator.onLine})""")
        body = ("Applied: " + "; ".join(done) + "\n\nThe page now sees: "
                f"{check['w']}x{check['h']} viewport, touch points {check['touch']}, language {check['lang']} "
                f"(Intl locale {check['intl']}), "
                f"timezone {check['tz']}, dark mode {check['dark']}, online {check['online']}\nUser agent: {check['ua']}")
        return wrap_untrusted(page.url, "browser_emulate", body)

    from .webintel import _guarded
    return _guarded(ctx, 45, action)


# ---- request replay ------------------------------------------------------------------------------------------

_DROP_HEADERS = {"host", "content-length", "cookie", "connection", "accept-encoding", "transfer-encoding"}


def browser_replay(args: dict, ctx: ToolContext) -> str:
    from .webintel import _exchange, _session
    s = _session(ctx)
    base = _exchange(s, args["id"]) if args.get("id") is not None else None
    if base is None and not args.get("url"):
        raise ToolError("give id (a captured request to resend, optionally modified) or url (a new request)")
    method = (args.get("method") or (base["method"] if base else "GET")).upper()
    url = args.get("url") or base["request_url"]
    if args.get("params") is not None:
        if not isinstance(args["params"], dict):
            raise ToolError("params must be an object of query parameters to set (null value removes one)")
        parts = urlsplit(url)
        query = dict(parse_qsl(parts.query, keep_blank_values=True))
        for k, v in args["params"].items():
            if v is None:
                query.pop(k, None)
            else:
                query[str(k)] = str(v)
        url = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))
    headers = {k: v for k, v in (base["req_headers"] if base else {}).items()
               if k.lower() not in _DROP_HEADERS and not k.startswith(":")}
    if args.get("headers") is not None:
        if not isinstance(args["headers"], dict):
            raise ToolError("headers must be an object, e.g. {\"x-api-version\": \"2\"} (null value removes one)")
        for k, v in args["headers"].items():
            headers = {hk: hv for hk, hv in headers.items() if hk.lower() != str(k).lower()}
            if v is not None:
                headers[str(k)] = str(v)
    body = args["body"] if args.get("body") is not None else (base.get("post_data") if base else None)
    if method in ("GET", "HEAD"):
        body = None
    description = f"{method} {url}" + (f"  body: {truncate_middle(body, 300)}" if body else "")
    warnings = ["Proposed after reading web content."] if ctx.web_content_this_turn else []
    warnings += s.approval_warnings() if hasattr(s, "approval_warnings") else []
    warnings.append("Sends a request to the site with this browser session's cookies (it can change things on the site).")
    from .base import auto_mode
    if (ctx.cfg.approve_page_scripts or getattr(s, "strict", False)) and not auto_mode(ctx):
        try:
            approved = ctx.approver(description, s.page.url, warnings, "page_js") is True
        except Exception:
            approved = False
        decision = "approved" if approved else "denied"
    else:
        approved, decision = True, "auto"
        if ctx.display:
            try:
                ctx.display("page_action", s.page.url, f"replay {description}", warnings)
            except Exception:
                pass
    if ctx.log:
        ctx.log.event("approval", tool="browser_replay", request=description, decision=decision)
    if not approved:
        return "The user DENIED this request; it was NOT sent."

    def action():
        from .webintel import _show_body
        started = time.time()
        final_url, resp, raw, hops = s.safe_request(method, url, headers, body)
        ctype = (resp.headers.get("content-type") or "").lower()
        exchange = {"method": method, "url": final_url, "request_url": url, "type": "replay",
                    "req_headers": headers, "post_data": body, "status": resp.status,
                    "resp_headers": {k.lower(): v for k, v in resp.headers.items()},
                    "resp_header_list": [(h["name"], h["value"]) for h in resp.headers_array],
                    "content_type": ctype, "size": len(raw), "body": s._keep_body(raw), "time": started,
                    "main": False, "redirects": hops, "tab": None}
        recorded = s.add_exchange(exchange)  # same capture and byte accounting as page traffic
        limit = max(500, min(int(args.get("max_body_chars") or 6000), 50_000))
        lines = [(f"Replayed as #{exchange['id']}: " if recorded else "Replayed (not recorded: capture limit): ")
                 + f"{method} {final_url}" + (f" (redirects: {'; '.join(hops)})" if hops else ""),
                 f"RESPONSE {resp.status}  ({len(raw):,} bytes, {time.time() - started:.2f}s)", "RESPONSE HEADERS"]
        if hops and any(s._origin(h.split(' -> ', 1)[1]) != s._origin(url) for h in hops):
            lines.insert(1, "Note: the redirect changed origin, so Authorization/Cookie headers were not sent there.")
        lines += [f"  {k}: {v[:300]}" for k, v in exchange["resp_header_list"][:40]]
        lines += ["", "RESPONSE BODY", _show_body(raw, ctype, final_url, limit)]
        if base:
            lines += ["", f"Original #{base['id']} returned {base['status']} ({base['size']:,} bytes)."]
        return wrap_untrusted(final_url, "browser_replay", "\n".join(lines))

    return s.guarded(30, action)


# ---- tool definitions ----------------------------------------------------------------------------------------

def _t(name, description, properties, required, func):
    return Tool(name, description, {"type": "object", "properties": properties, "required": required}, func,
                returns_web_content=True, needs_session=True)


_STR, _INT, _BOOL = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
INTERACT_TOOLS = [
    _t("browser_tabs", "List, switch, open or close browser tabs. Pages the site opens (popups, target=_blank, "
       "login windows) appear here as new tabs; switch to one to work in it.",
       {"action": {"type": "string", "description": "list (default), switch, close or new"},
        "index": _INT, "url": {"type": "string", "description": "for new"}}, [], browser_tabs),
    _t("browser_emulate", "Change how the browser looks to the site: device (iphone, android, ipad, desktop), "
       "width/height/mobile, user_agent, locale, timezone, color_scheme (dark/light), reduced_motion, offline, "
       "network (slow3g, fast3g, none), geolocation 'lat,lon', cpu_slowdown, or reset. Reloads the page when "
       "the user agent, locale or timezone changes (reload=false to skip).",
       {"device": _STR, "width": _INT, "height": _INT, "mobile": _BOOL, "user_agent": _STR, "locale": _STR,
        "timezone": _STR, "color_scheme": _STR, "reduced_motion": _BOOL, "offline": _BOOL, "network": _STR,
        "geolocation": _STR, "cpu_slowdown": _INT, "reset": _BOOL, "reload": _BOOL}, [], browser_emulate),
    _t("browser_watch", "Watch the open page for N seconds (max 30) without doing anything, and report what "
       "changed: DOM additions/removals and attribute changes, text, URL/title, localStorage/sessionStorage and "
       "cookie changes, new requests (with the code that sent them), WebSocket traffic, console and dialogs. "
       "For changes caused by an action, use browser_action(..., watch=true) instead.",
       {"seconds": _INT}, [], browser_watch),
    _t("browser_replay", "Resend a captured request (by #id from browser_network), optionally modified: method, "
       "url, params (query parameters to set; null removes), headers (null removes), body. Uses the browser "
       "session's cookies; the result is recorded as a new request. Or send a new request with url (+method, "
       "headers, body). Good for testing an API's behaviour with different inputs.",
       {"id": _STR, "method": _STR, "url": _STR, "params": {"type": "object"}, "headers": {"type": "object"},
        "body": _STR, "max_body_chars": _INT}, [], browser_replay),
]
