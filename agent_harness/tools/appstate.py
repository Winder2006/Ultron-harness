"""Understand what a page's code holds and does at runtime: its global state and framework stores
(browser_app_state), which code actually ran (browser_coverage), and live calls to chosen functions with their
arguments, results and call stacks (browser_trace).

browser_app_state and browser_coverage only read. browser_trace wraps functions in the page (a page script), so it
follows APPROVE_PAGE_SCRIPTS like browser_run_js. Everything returned is wrapped as untrusted web content.
"""
from __future__ import annotations

import json

from .base import Tool, ToolContext, ToolError, truncate_middle, wrap_untrusted

# Cycle-safe, size-limited preview of any JS value (shared by the tools below).
SER_JS = r"""
const __ser = (v, depth, seen) => {
  const t = typeof v;
  if (v === null || t === 'number' || t === 'boolean' || t === 'undefined') return v === undefined ? '[undefined]' : v;
  if (t === 'string') return v.length > 500 ? v.slice(0, 500) + `…[${v.length} chars]` : v;
  if (t === 'bigint') return v.toString() + 'n';
  if (t === 'symbol') return v.toString();
  if (t === 'function') return `ƒ ${v.name || 'anonymous'}`;
  if (typeof Node !== 'undefined' && v instanceof Node) return `<${(v.nodeName || '').toLowerCase()}${v.id ? '#' + v.id : ''}>`;
  if (typeof Window !== 'undefined' && v instanceof Window) return '[Window]';
  if (seen.has(v)) return '[circular]';
  if (depth <= 0) return Array.isArray(v) ? `[Array(${v.length})]` : `{${Object.keys(v).slice(0, 8).join(', ')}${Object.keys(v).length > 8 ? ', …' : ''}}`;
  seen.add(v);
  try {
    if (v instanceof Map) return {'[Map]': [...v.entries()].slice(0, 30).map(([k, x]) => [__ser(k, depth - 1, seen), __ser(x, depth - 1, seen)])};
    if (v instanceof Set) return {'[Set]': [...v].slice(0, 30).map(x => __ser(x, depth - 1, seen))};
    if (v instanceof Date) return v.toISOString();
    if (v instanceof RegExp) return v.toString();
    if (v instanceof Error) return `${v.name}: ${v.message}`;
    if (typeof Response !== 'undefined' && v instanceof Response) return `[Response ${v.status} ${v.url}]`;
    if (typeof Request !== 'undefined' && v instanceof Request) return `[Request ${v.method} ${v.url}]`;
    if (typeof Headers !== 'undefined' && v instanceof Headers) return Object.fromEntries([...v.entries()].slice(0, 40));
    if (ArrayBuffer.isView(v) || v instanceof ArrayBuffer) return `[${v.constructor.name} ${v.byteLength} bytes]`;
    if (typeof Promise !== 'undefined' && v instanceof Promise) return '[Promise]';
    if (Array.isArray(v)) { const a = v.slice(0, 50).map(x => __ser(x, depth - 1, seen)); if (v.length > 50) a.push(`…${v.length - 50} more`); return a; }
    const o = {}; let n = 0;
    for (const k of Object.keys(v)) { if (n++ >= 80) { o['…'] = `${Object.keys(v).length - 80} more keys`; break; }
      try { o[k] = __ser(v[k], depth - 1, seen); } catch (e) { o[k] = `[threw: ${e}]`; } }
    return o;
  } finally { seen.delete(v); }
};
"""

APP_STATE_JS = r"""(arg) => {
""" + SER_JS + r"""
  const out = {globals: [], stores: {}};
  const resolve = (path) => {
    const parts = path.replace(/^window\./, '').split('.').filter(Boolean);
    let v = window;
    for (const p of parts) { if (v == null) return {missing: p}; v = v[p]; }
    return {value: v};
  };
  const findRedux = () => {
    const roots = [...document.querySelectorAll('body, body > *, #root, #app, #__next')];
    for (const el of roots) {
      const key = Object.keys(el).find(k => k.startsWith('__reactContainer$') || k.startsWith('__reactFiber$'));
      if (!key) continue;
      let stack = [el[key]], seen = 0;
      while (stack.length && seen++ < 5000) {
        const f = stack.pop(); if (!f) continue;
        const p = f.memoizedProps;
        if (p && p.store && typeof p.store.getState === 'function') return p.store;
        if (f.child) stack.push(f.child); if (f.sibling) stack.push(f.sibling);
      }
    }
    return null;
  };
  const vueApp = () => { const el = document.querySelector('[data-v-app]') || document.querySelector('#app'); return el && el.__vue_app__; };
  const special = {
    redux: () => { const s = findRedux(); return s ? s.getState() : undefined; },
    pinia: () => { const a = vueApp(); const p = a && a.config.globalProperties.$pinia; return p ? p.state.value : undefined; },
    vuex: () => { const a = vueApp(); const s = a && a.config.globalProperties.$store; return s ? s.state : (window.$nuxt && window.$nuxt.$store ? window.$nuxt.$store.state : undefined); },
    apollo: () => window.__APOLLO_CLIENT__ ? window.__APOLLO_CLIENT__.cache.extract() : window.__APOLLO_STATE__,
    next: () => { const n = window.__NEXT_DATA__;  // window.__NEXT_DATA__ may just be the <script id> element
      if (n && !(n instanceof Node)) return n;
      const el = document.getElementById('__NEXT_DATA__'); return el ? JSON.parse(el.textContent) : undefined; },
    nuxt: () => window.__NUXT__ || window.__NUXT_DATA__,
  };
  if (arg.path) {
    let r;
    if (special[arg.path]) { const v = special[arg.path](); r = v === undefined ? {missing: arg.path} : {value: v}; }
    else r = resolve(arg.path);
    if ('missing' in r) return {error: `nothing at ${arg.path} (missing: ${r.missing})`};
    return {path: arg.path, type: Array.isArray(r.value) ? 'array' : typeof r.value, value: __ser(r.value, arg.depth, new WeakSet())};
  }
  const frame = document.createElement('iframe');
  frame.style.display = 'none'; document.documentElement.appendChild(frame);
  const base = new Set(Object.getOwnPropertyNames(frame.contentWindow));
  frame.remove();
  const own = Object.getOwnPropertyNames(window).filter(k => !base.has(k) && !k.startsWith('__ultron') && !/^\d+$/.test(k));
  for (const k of own.slice(0, 300)) {
    let v; try { v = window[k]; } catch (e) { out.globals.push({name: k, type: 'unreadable'}); continue; }
    const t = Array.isArray(v) ? 'array' : v === null ? 'null' : typeof v;
    let preview = '';
    if (t === 'function') preview = `ƒ ${v.name || k}(${v.length} args)`;
    else if (t === 'object') { const keys = Object.keys(v); preview = `{${keys.slice(0, 10).join(', ')}${keys.length > 10 ? `, … ${keys.length} keys` : ''}}`; }
    else if (t === 'array') preview = `Array(${v.length})`;
    else preview = String(v).slice(0, 120);
    out.globals.push({name: k, type: t, preview});
  }
  out.globalCount = own.length;
  for (const [name, fn] of Object.entries(special)) {
    try { const v = fn(); if (v !== undefined && v !== null) {
      const keys = typeof v === 'object' ? Object.keys(v) : [];
      out.stores[name] = `${Array.isArray(v) ? 'array' : typeof v} with ${keys.length} key(s): ${keys.slice(0, 15).join(', ')}${keys.length > 15 ? ', …' : ''}`; } } catch (e) {}
  }
  if (window.dataLayer && Array.isArray(window.dataLayer)) out.stores.dataLayer = `${window.dataLayer.length} analytics event(s)`;
  return out;
}"""


def browser_app_state(args: dict, ctx: ToolContext) -> str:
    depth = max(1, min(int(args.get("depth") or 4), 8))

    def action():
        from .webintel import _session
        s = _session(ctx)
        res = s.page.evaluate(APP_STATE_JS, {"path": args.get("path") or "", "depth": depth})
        if res.get("error"):
            raise ToolError(res["error"] + ". Call without path to list globals and detected stores.")
        if args.get("path"):
            body = (f"{res['path']} ({res['type']}, depth {depth}):\n"
                    + truncate_middle(json.dumps(res["value"], indent=1, ensure_ascii=False, default=str), 25_000))
        else:
            lines = [f"Page: {s.page.url}", "", f"--- Globals added by the page ({res.get('globalCount', 0)}) ---"]
            lines += [f"{g['name']}  [{g['type']}]  {g.get('preview', '')}" for g in res["globals"]] or ["(none)"]
            lines += ["", "--- Framework state ---"]
            lines += [f"{k}: {v}" for k, v in res["stores"].items()] or ["(none detected)"]
            lines += ["", "Drill in with browser_app_state(path=...): a global path such as 'APP_CONFIG.api' or "
                      "'__NEXT_DATA__.props.pageProps', or one of redux, pinia, vuex, apollo, next, nuxt. depth (1-8) "
                      "controls how far nested objects are expanded."]
            body = "\n".join(lines)
        return wrap_untrusted(s.page.url, "browser_app_state", body)

    from .webintel import _guarded
    return _guarded(ctx, 30, action)


# ---- coverage ------------------------------------------------------------------------------------------------

def browser_coverage(args: dict, ctx: ToolContext) -> str:
    act = (args.get("action") or "").lower()
    if act not in ("start", "stop"):
        raise ToolError("action must be start (then interact or reload=true) or stop (report what ran)")

    def action():
        from .devtools import _script_label
        from .webintel import _session
        s = _session(ctx)
        state = getattr(s, "_coverage", None)
        if act == "start":
            if state:
                raise ToolError("coverage is already running; call action='stop' first")
            cdp = s._context.new_cdp_session(s.page)
            sheets: dict = {}
            cdp.on("CSS.styleSheetAdded", lambda p: sheets.__setitem__(p["header"]["styleSheetId"], p["header"]))
            cdp.send("Profiler.enable")
            cdp.send("Profiler.startPreciseCoverage", {"callCount": True, "detailed": False})
            cdp.send("DOM.enable")
            cdp.send("CSS.enable")
            cdp.send("CSS.startRuleUsageTracking")
            s._coverage = {"cdp": cdp, "sheets": sheets, "page": s.page}
            note = ""
            if args.get("reload"):
                s.page.reload(wait_until="domcontentloaded")
                s._settle(3000)
                s.refs.clear()
                note = " The page was reloaded, so code that runs at load time is included."
            return wrap_untrusted(s.page.url, "browser_coverage", "Coverage started." + note + " Interact with the page "
                                  "(browser_action), then call browser_coverage(action='stop') to see which code ran.")
        if not state:
            raise ToolError("coverage isn't running; call action='start' first")
        cdp, sheets = state["cdp"], state["sheets"]
        s._coverage = None
        try:
            js = cdp.send("Profiler.takePreciseCoverage").get("result", [])
            css = cdp.send("CSS.stopRuleUsageTracking").get("ruleUsage", [])
        finally:
            try:
                cdp.detach()
            except Exception:
                pass
        rows, ran_names = [], []
        for script in js:
            url = script.get("url") or ""
            if not url or url.startswith(("extensions::", "chrome")):
                continue
            funcs = script.get("functions", [])
            top = max((f["ranges"][0]["endOffset"] for f in funcs if f.get("ranges")), default=0)
            named = [f for f in funcs if f.get("functionName")]
            ran = [f for f in named if f["ranges"] and f["ranges"][0].get("count", 0) > 0]
            rows.append((len(ran), f"{_script_label(s, url)}: {len(ran)} of {len(named)} named functions ran "
                                   f"({top:,} bytes of code)"))
            ran_names += [(f["ranges"][0]["count"], f["functionName"], _script_label(s, url)) for f in ran]
        rows.sort(key=lambda r: -r[0])
        lines = [f"Page: {s.page.url}", "", "--- JavaScript (per script) ---"] + [r[1] for r in rows[:40]]
        if ran_names:
            ran_names.sort(key=lambda r: -r[0])
            lines += ["", "--- Functions that ran (most calls first) ---"]
            lines += [f"{name}  ×{count}  in {where}" for count, name, where in ran_names[:60]]
        per_sheet: dict = {}  # Chrome reports the rules it evaluated; size the rest from the sheet's length
        for r in css:
            if r.get("used"):
                n, used_bytes = per_sheet.get(r["styleSheetId"], (0, 0))
                per_sheet[r["styleSheetId"]] = (n + 1, used_bytes + r["endOffset"] - r["startOffset"])
        if per_sheet:
            lines += ["", "--- CSS used (per stylesheet) ---"]
            for sid, (n, used_bytes) in sorted(per_sheet.items(), key=lambda kv: -kv[1][1])[:30]:
                header = sheets.get(sid) or {}
                src = header.get("sourceURL") or "(inline or constructed)"
                total = int(header.get("length") or 0)
                share = f", {used_bytes:,} of {total:,} bytes ({100 * used_bytes // total}%)" if total else ""
                lines.append(f"{_script_label(s, src) if src.startswith('http') else src}: {n} rule(s) used{share}")
        lines += ["", "Read a function's code with browser_search_code(pattern='function name') or browser_view_source."]
        return wrap_untrusted(s.page.url, "browser_coverage", truncate_middle("\n".join(lines), 25_000))

    from .webintel import _guarded
    return _guarded(ctx, 60, action)


# ---- tracing -------------------------------------------------------------------------------------------------

DEFAULT_TRACE = ["fetch", "XMLHttpRequest.prototype.open", "XMLHttpRequest.prototype.send", "WebSocket.prototype.send",
                 "Storage.prototype.setItem", "document.cookie", "crypto.subtle.encrypt", "crypto.subtle.decrypt",
                 "crypto.subtle.sign", "crypto.subtle.digest", "crypto.subtle.importKey", "window.postMessage",
                 "eval", "atob", "btoa"]

TRACE_JS = r"""(cfg) => {
""" + SER_JS + r"""
  const K = '__ultronTrace';
  if (window[K]) return {already: true, targets: window[K].targets};
  const T = {log: [], read: 0, targets: [], restore: [], skipped: []};
  Object.defineProperty(window, K, {value: T, configurable: true, enumerable: false});
  let busy = false;
  // Drop the frames of this tracer itself (Playwright's evaluate wrapper, or the persisted script's sourceURL).
  const stack = () => (new Error().stack || '').split('\n').slice(1).map(l => l.trim())
    .filter(l => l.startsWith('at ') && !l.includes('eval at evaluate') && !l.includes('__ultron_trace__')).slice(0, 6);
  const record = (target, args, extra) => {
    if (T.log.length >= 1000) T.log.shift();
    T.log.push(Object.assign({t: Date.now(), target, args: __ser(args, 3, new WeakSet()), stack: stack()}, extra));
  };
  const wrap = (owner, name, label) => {
    const orig = owner[name];
    if (typeof orig !== 'function' || orig.__ultronWrapped) return false;
    const w = function (...args) {
      if (busy) return orig.apply(this, args);
      busy = true;
      const entry = {};
      try { record(label, args, entry); } finally { busy = false; }
      const rec = T.log[T.log.length - 1];
      try {
        const r = new.target ? Reflect.construct(orig, args, new.target) : orig.apply(this, args);
        if (r && typeof r.then === 'function') {
          rec.result = '[Promise pending]';
          r.then(v => { busy = true; try { rec.result = __ser(v, 2, new WeakSet()); } finally { busy = false; } },
                 e => { rec.error = String(e); });
        } else { busy = true; try { rec.result = __ser(r, 2, new WeakSet()); } finally { busy = false; } }
        return r;
      } catch (e) { rec.error = String(e); throw e; }
    };
    w.__ultronWrapped = true;
    try { Object.defineProperty(w, 'name', {value: orig.name}); } catch (e) {}
    owner[name] = w;
    T.restore.push(() => { owner[name] = orig; });
    return true;
  };
  for (const target of cfg.targets) {
    if (target === 'document.cookie') {
      const d = Object.getOwnPropertyDescriptor(Document.prototype, 'cookie');
      if (d && d.set) {
        Object.defineProperty(document, 'cookie', {configurable: true, get() { return d.get.call(document); },
          set(v) { if (!busy) { busy = true; try { record('document.cookie=', [v], {}); } finally { busy = false; } } d.set.call(document, v); }});
        T.restore.push(() => { delete document.cookie; });
        T.targets.push(target);
      } else T.skipped.push(target);
      continue;
    }
    const parts = target.replace(/^window\./, '').split('.');
    const name = parts.pop();
    let owner = window;
    for (const p of parts) { owner = owner == null ? owner : owner[p]; }
    if (owner != null && wrap(owner, name, target)) T.targets.push(target); else T.skipped.push(target);
  }
  return {targets: T.targets, skipped: T.skipped};
}"""

TRACE_READ_JS = r"""(all) => {
  const T = window.__ultronTrace;
  if (!T) return null;
  const items = all ? T.log : T.log.slice(T.read);
  T.read = T.log.length;
  return {targets: T.targets, items, total: T.log.length};
}"""

TRACE_STOP_JS = r"""() => {
  const T = window.__ultronTrace;
  if (!T) return false;
  for (const r of T.restore.reverse()) { try { r(); } catch (e) {} }
  delete window.__ultronTrace;
  return true;
}"""


def _format_trace(items: list[dict]) -> list[str]:
    import time as _t
    out = []
    for it in items[-120:]:
        when = _t.strftime("%H:%M:%S", _t.localtime(it["t"] / 1000)) + f".{int(it['t']) % 1000:03d}"
        args = truncate_middle(json.dumps(it.get("args"), ensure_ascii=False, default=str), 600)
        line = f"[{when}] {it['target']}({args[1:-1] if args.startswith('[') else args})"
        if "error" in it:
            line += f"  -> threw {it['error'][:200]}"
        elif "result" in it:
            line += "  -> " + truncate_middle(json.dumps(it["result"], ensure_ascii=False, default=str), 400)
        out.append(line)
        for frame in (it.get("stack") or [])[:4]:
            out.append(f"      {frame[:200]}")
    return out


def browser_trace(args: dict, ctx: ToolContext) -> str:
    act = (args.get("action") or "").lower()
    if act not in ("start", "read", "stop"):
        raise ToolError("action must be start, read or stop")
    targets = [t.strip() for t in (args.get("targets") or "").split(",") if t.strip()] or DEFAULT_TRACE
    from .webintel import _session
    s = _session(ctx)
    if act == "start":
        description = "trace " + ", ".join(targets) + (" (persisting across page loads)" if args.get("persist") else "")
        warnings = ["Proposed after reading web content."] if ctx.web_content_this_turn else []
        warnings += s.approval_warnings() if hasattr(s, "approval_warnings") else []
        from .base import auto_mode
        if (ctx.cfg.approve_page_scripts or getattr(s, "strict", False)) and not auto_mode(ctx):
            try:
                approved = ctx.approver(description, s.page.url, warnings, "page_js") is True
            except Exception:
                approved = False
        else:
            approved = True
            if ctx.display:
                try:
                    ctx.display("page_js", s.page.url, description, warnings)
                except Exception:
                    pass
        if ctx.log:
            ctx.log.event("approval", tool="browser_trace", action=description, decision="approved" if approved else "denied")
        if not approved:
            return "The user DENIED this trace; nothing was installed in the page."

    def action():
        if act == "start":
            note = ""
            if args.get("persist"):
                cdp = s._context.new_cdp_session(s.page)
                cdp.send("Page.enable")
                source = f"({TRACE_JS})({json.dumps({'targets': targets})});\n//# sourceURL=__ultron_trace__"
                ident = cdp.send("Page.addScriptToEvaluateOnNewDocument", {"source": source})["identifier"]
                s._trace_persist = (cdp, ident)
                note = " It is re-installed on every page load until action='stop'."
            res = s.page.evaluate(TRACE_JS, {"targets": targets})
            body = ("Tracing is already running on this page: " if res.get("already") else "Tracing: ") + ", ".join(res["targets"])
            if res.get("skipped"):
                body += "\nNot found (skipped): " + ", ".join(res["skipped"])
            body += ("\n" + note if note else "") + "\nNow interact with the page, then browser_trace(action='read')."
            return wrap_untrusted(s.page.url, "browser_trace", body)
        if act == "read":
            res = s.page.evaluate(TRACE_READ_JS, bool(args.get("all")))
            if res is None:
                raise ToolError("no trace is running on this page (it is removed when the page navigates, unless "
                                "started with persist=true); call action='start'")
            lines = [f"{len(res['items'])} new call(s) (total {res['total']}) on: {', '.join(res['targets'])}", ""]
            lines += _format_trace(res["items"]) or ["(no calls since the last read)"]
            return wrap_untrusted(s.page.url, "browser_trace", truncate_middle("\n".join(lines), 25_000))
        removed = s.page.evaluate(TRACE_STOP_JS)
        persist = getattr(s, "_trace_persist", None)
        if persist:
            cdp, ident = persist
            try:
                cdp.send("Page.removeScriptToEvaluateOnNewDocument", {"identifier": ident})
                cdp.detach()
            except Exception:
                pass
            s._trace_persist = None
        return wrap_untrusted(s.page.url, "browser_trace", "Tracing stopped; the original functions were restored."
                              if removed else "No trace was installed on the current page.")

    return s.guarded(30, action)


# ---- tool definitions ----------------------------------------------------------------------------------------

def _t(name, description, properties, required, func):
    return Tool(name, description, {"type": "object", "properties": properties, "required": required}, func,
                returns_web_content=True, needs_session=True)


APPSTATE_TOOLS = [
    _t("browser_app_state", "Show what the page's code holds at runtime: globals the page added to window (vs a blank "
       "page) with previews, and detected framework state (Redux, Pinia/Vuex, Apollo cache, Next.js/Nuxt data, "
       "analytics dataLayer). path= drills into one value (a dotted global path, or redux/pinia/vuex/apollo/next/nuxt).",
       {"path": {"type": "string"}, "depth": {"type": "integer"}}, [], browser_app_state),
    _t("browser_coverage", "Find which code actually runs: action='start' (reload=true to include load-time code), "
       "interact, then action='stop' for functions that ran per script (with call counts) and CSS rules used. "
       "Narrows a huge bundle down to the code behind a feature.",
       {"action": {"type": "string"}, "reload": {"type": "boolean"}}, ["action"], browser_coverage),
    _t("browser_trace", "Log calls to functions in the page with arguments, results and call stacks: action='start' "
       "(targets = comma-separated paths like 'fetch, JSON.parse, app.api.request, document.cookie'; default: network, "
       "storage, cookies, crypto.subtle, postMessage, eval, atob/btoa; persist=true keeps it across page loads), "
       "interact, action='read' (new calls), action='stop'. Great for finding how a request is signed or a value is "
       "built.",
       {"action": {"type": "string"}, "targets": {"type": "string"}, "persist": {"type": "boolean"},
        "all": {"type": "boolean"}}, ["action"], browser_trace),
]
