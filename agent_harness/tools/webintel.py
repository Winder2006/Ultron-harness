"""Web intelligence: understand a site the way DevTools does. All tools work on the open browser session
(browser_open first) and are only offered to the model while a page is open.

Source code:   browser_sources, browser_view_source, browser_sourcemaps
Network:       browser_network, browser_request, browser_websockets, browser_api_map, browser_export_har
Page:          browser_page_map, browser_action, browser_storage, browser_security

Everything here is passive analysis of what the browser loaded, plus ordinary page interaction (click/type).
Anything fetched outside the page (source maps) goes through the same address guard. All output is wrapped as
untrusted web content. Files are written only inside the workspace (sources/, har/), with a snapshot first.
"""
from __future__ import annotations

import base64
import json
import re
import time
from collections import OrderedDict
from urllib.parse import parse_qsl, unquote, urljoin, urlsplit

from .base import Tool, ToolContext, ToolError, truncate_middle, wrap_untrusted
from .files import _write_bytes

# ---- pure helpers (unit-tested without a browser) --------------------------------------------------------

_SEGMENT_PATTERNS = [
    (re.compile(r"^\d+$"), "{n}"),
    (re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"), "{uuid}"),
    (re.compile(r"^[0-9a-fA-F]{16,}$"), "{hex}"),
    (re.compile(r"^[A-Za-z0-9_-]{24,}$"), "{token}"),
]


def normalize_path(path: str) -> str:
    """/api/users/123/posts/9f3c... -> /api/users/{n}/posts/{uuid}"""
    out = []
    for seg in path.split("/"):
        for rx, repl in _SEGMENT_PATTERNS:
            if seg and rx.match(seg):
                seg = repl
                break
        out.append(seg)
    return "/".join(out) or "/"


_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._@+-]")


def safe_parts(path: str, max_depth: int = 12) -> list[str]:
    """Turn an untrusted path (from a URL or source map) into safe workspace-relative components:
    no scheme, no absolute path, no '..', only conservative characters."""
    path = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*:/*", "", unquote(path or ""))  # webpack://, file:///, https://
    parts = []
    for seg in re.split(r"[\\/]+", path):
        if seg in ("", ".", "~"):
            continue
        seg = "__up__" if seg == ".." else _SAFE_CHARS.sub("_", seg)[:100]
        if seg.startswith("."):
            seg = "_" + seg[1:]  # no hidden files or dot-only names
        parts.append(seg)
    parts = parts[-max_depth:] if len(parts) > max_depth else parts
    return parts or ["unnamed"]


def host_of(url: str) -> str:
    return _SAFE_CHARS.sub("_", (urlsplit(url).hostname or "unknown-host"))[:100]


def classify(content_type: str, url: str) -> str:
    ct = (content_type or "").lower()
    path = urlsplit(url).path.lower()
    if "javascript" in ct or "ecmascript" in ct or path.endswith((".js", ".mjs", ".cjs")):
        return "js"
    if "css" in ct or path.endswith(".css"):
        return "css"
    if "json" in ct or path.endswith((".json", ".map")):
        return "json"
    if "html" in ct or path.endswith((".html", ".htm")):
        return "html"
    if ct.startswith("text/") or "xml" in ct:
        return "text"
    return "binary" if ct else "text"


def _format_css(text: str) -> str:
    out, depth, buf = [], 0, ""
    for ch in text:
        if ch == "{":
            out.append("  " * depth + buf.strip() + " {")
            depth, buf = depth + 1, ""
        elif ch == "}":
            if buf.strip():
                out.append("  " * depth + buf.strip())
            depth, buf = max(0, depth - 1), ""
            out.append("  " * depth + "}")
        elif ch == ";":
            out.append("  " * depth + buf.strip() + ";")
            buf = ""
        else:
            buf += ch
    if buf.strip():
        out.append(buf.strip())
    return "\n".join(line for line in out if line.strip())


def beautify(text: str, kind: str) -> str:
    if kind == "js":
        import jsbeautifier
        opts = jsbeautifier.default_options()
        opts.indent_size = 2
        opts.eval_code = False          # never: this would run code through an external JS interpreter
        opts.unescape_strings = False
        return jsbeautifier.beautify(text, opts)
    if kind == "css":
        return _format_css(text)
    if kind == "json":
        try:
            return json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        except ValueError:
            return text
    if kind == "html":
        try:
            import lxml.html
            from lxml import etree
            doc = lxml.html.fromstring(text)
            return etree.tostring(doc, pretty_print=True, method="html", encoding="unicode")
        except Exception:
            return text
    return text


def parse_csp(header: str) -> "OrderedDict[str, list[str]]":
    out: OrderedDict[str, list[str]] = OrderedDict()
    for part in (header or "").split(";"):
        tokens = part.strip().split()
        if tokens:
            out[tokens[0].lower()] = tokens[1:]
    return out


def _body_keys(post_data: str | None, content_type: str) -> list[str]:
    if not post_data:
        return []
    try:
        data = json.loads(post_data)
        if isinstance(data, dict):
            return sorted(data)[:20]
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return ["[]." + k for k in sorted(data[0])[:20]]
    except ValueError:
        pass
    if "=" in post_data and "form" in (content_type or "") or re.match(r"^[\w.%-]+=", post_data or ""):
        return sorted({k for k, _ in parse_qsl(post_data)})[:20]
    return []


def _json_keys(body: bytes | None) -> str:
    if not body:
        return ""
    try:
        data = json.loads(body)
    except ValueError:
        return ""
    if isinstance(data, dict):
        return "{" + ", ".join(sorted(data)[:15]) + ("…" if len(data) > 15 else "") + "}"
    if isinstance(data, list):
        inner = data[0] if data and isinstance(data[0], dict) else None
        return f"[{len(data)}]" + ("{" + ", ".join(sorted(inner)[:12]) + "}" if inner else "")
    return type(data).__name__


def api_map(exchanges: list[dict], include_documents: bool = False) -> str:
    groups: OrderedDict[tuple, dict] = OrderedDict()
    for ex in exchanges:
        is_api = ex["type"] in ("xhr", "fetch", "eventsource") or "json" in ex["content_type"]
        if not is_api and not (include_documents and ex["type"] == "document"):
            continue
        parts = urlsplit(ex["url"])
        key = (parts.hostname or "", ex["method"], normalize_path(parts.path))
        g = groups.setdefault(key, {"count": 0, "statuses": set(), "params": set(), "body": set(),
                                    "ctype": set(), "shape": "", "example": ex["url"]})
        g["count"] += 1
        g["statuses"].add(ex["status"])
        g["params"].update(k for k, _ in parse_qsl(parts.query, keep_blank_values=True))
        g["body"].update(_body_keys(ex.get("post_data"), ex["req_headers"].get("content-type", "")))
        if ex["content_type"]:
            g["ctype"].add(ex["content_type"].split(";")[0])
        g["shape"] = g["shape"] or _json_keys(ex.get("body"))
    if not groups:
        return "No API-style requests (XHR/fetch/JSON) captured yet. Interact with the page, then try again."
    lines, host = [], None
    for (h, method, path), g in sorted(groups.items()):
        if h != host:
            lines.append(f"\n{h}")
            host = h
        line = f"  {method:<6} {path}  x{g['count']}  status {','.join(map(str, sorted(g['statuses'])))}"
        if g["params"]:
            line += f"  query: {', '.join(sorted(g['params']))}"
        if g["body"]:
            line += f"  body: {', '.join(sorted(g['body']))}"
        if g["ctype"]:
            line += f"  -> {', '.join(sorted(g['ctype']))}"
        if g["shape"]:
            line += f" {g['shape']}"
        lines.append(line)
    return f"{len(groups)} endpoint(s):" + "\n".join(lines)


def build_har(exchanges: list[dict], page_url: str, title: str) -> dict:
    entries = []
    for ex in exchanges:
        body, encoding = "", None
        if ex.get("body") is not None:
            raw = ex["body"][:1_000_000]
            try:
                body = raw.decode("utf-8")
            except UnicodeDecodeError:
                body, encoding = base64.b64encode(raw).decode(), "base64"
        parts = urlsplit(ex["url"])
        request = {"method": ex["method"], "url": ex["url"], "httpVersion": "HTTP/1.1",
                   "headers": [{"name": k, "value": v} for k, v in ex["req_headers"].items()],
                   "queryString": [{"name": k, "value": v} for k, v in parse_qsl(parts.query, keep_blank_values=True)],
                   "cookies": [], "headersSize": -1, "bodySize": len(ex.get("post_data") or "")}
        if ex.get("post_data"):
            request["postData"] = {"mimeType": ex["req_headers"].get("content-type", ""), "text": ex["post_data"]}
        content = {"size": ex["size"], "mimeType": ex["content_type"], "text": body}
        if encoding:
            content["encoding"] = encoding
        entries.append({
            "startedDateTime": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ex["time"])) + "Z",
            "time": 0, "request": request,
            "response": {"status": ex["status"], "statusText": "", "httpVersion": "HTTP/1.1",
                         "headers": [{"name": k, "value": v} for k, v in ex["resp_header_list"]],
                         "cookies": [], "content": content, "redirectURL": "", "headersSize": -1,
                         "bodySize": ex["size"]},
            "cache": {}, "timings": {"send": 0, "wait": 0, "receive": 0},
            "_resourceType": ex["type"],
        })
    return {"log": {"version": "1.2", "creator": {"name": "Ultron", "version": "1.0"},
                    "pages": [{"id": "page_1", "title": title or page_url, "startedDateTime": entries[0]["startedDateTime"]
                               if entries else "", "pageTimings": {}}], "entries": entries}}


SOURCEMAP_COMMENT = re.compile(rb"[#@]\s*sourceMappingURL\s*=\s*(\S+?)\s*(?:\*/)?\s*$", re.MULTILINE)


def sourcemap_url(exchange: dict) -> str | None:
    header = exchange["resp_headers"].get("sourcemap") or exchange["resp_headers"].get("x-sourcemap")
    if header:
        return urljoin(exchange["url"], header.strip())
    body = exchange.get("body") or b""
    matches = SOURCEMAP_COMMENT.findall(body[-5000:])
    if matches:
        ref = matches[-1].decode("utf-8", "replace")
        return ref if ref.startswith("data:") else urljoin(exchange["url"], ref)
    return None


def decode_data_url(url: str) -> bytes:
    header, _, payload = url.partition(",")
    return base64.b64decode(payload) if ";base64" in header else unquote(payload).encode()


# ---- session helpers -------------------------------------------------------------------------------------

def _session(ctx: ToolContext):
    from .browser import _open_session
    return _open_session(ctx, create=False)


def _guarded(ctx: ToolContext, seconds: float, action):
    return _session(ctx).guarded(seconds, action)


def _exchange(session, ref) -> dict:
    ref = str(ref).strip().lstrip("#")
    if ref.isdigit():
        i = int(ref)
        if 0 <= i < len(session.exchanges):
            return session.exchanges[i]
        raise ToolError(f"no request #{i} (there are {len(session.exchanges)}); see browser_network")
    for ex in reversed(session.exchanges):
        if ex["url"] == ref or ex["request_url"] == ref:
            return ex
    raise ToolError(f"no captured request for {ref!r}; see browser_network or browser_sources")


def _save_files(ctx: ToolContext, label: str, files: list[tuple[list[str], bytes]]) -> list[str]:
    if ctx.snapshots is not None:
        try:
            ctx.snapshots.snapshot(label)
        except Exception as e:
            raise ToolError(f"workspace snapshot failed, so nothing was saved: {e}")
    from .base import hide_session_secrets
    saved = []
    for parts, data in files:
        if getattr(getattr(ctx, "browser", None), "secret_values", None):
            # A logged-in session's secrets must not land in a workspace file (later tools could read them back).
            try:
                data = hide_session_secrets(data.decode("utf-8"), ctx).encode("utf-8")
            except UnicodeDecodeError:
                pass  # binary: nothing text-shaped to hide
        _write_bytes(ctx, parts, data)
        saved.append("/".join(parts))
    return saved


def _numbered(lines: list[str], start: int) -> str:
    width = len(str(start + len(lines)))
    return "\n".join(f"{start + i:>{width}}| {line}" for i, line in enumerate(lines))


# ---- source code pack ------------------------------------------------------------------------------------

_INLINE_JS = """() => [...document.scripts].map((s, i) => ({i, src: s.src || '', type: s.type || '',
    len: s.src ? 0 : s.textContent.length, head: s.src ? '' : s.textContent.trim().slice(0, 70)}))"""


def browser_sources(args: dict, ctx: ToolContext) -> str:
    def action():
        s = _session(ctx)
        lines = []
        if s.main_doc_id is not None:
            main = s.exchanges[s.main_doc_id]
            lines.append(f"html   #{main['id']:<4} {main['size']:>9,} B  {main['url']}  (the page as served)")
        lines.append("dom          (the live, rendered page; target='dom')")
        for ex in s.exchanges:
            kind = classify(ex["content_type"], ex["url"])
            if ex["type"] in ("script", "stylesheet") or (kind in ("js", "css") and ex["type"] != "document"):
                sm = "  [source map]" if sourcemap_url(ex) else ""
                stored = "" if ex.get("body") is not None else "  (body not stored)"
                lines.append(f"{kind:<6} #{ex['id']:<4} {ex['size']:>9,} B  {ex['url'][:160]}{sm}{stored}")
        try:
            inline = s.page.evaluate(_INLINE_JS)
        except s._PWError:
            inline = []
        for item in inline:
            if not item["src"]:
                lines.append(f"inline:{item['i']:<3}   {item['len']:>9,} B  {item['type'] or 'script'}  "
                             f"{item['head']!r}")
        body = (f"Page: {s.page.url}\n" + "\n".join(lines) +
                "\n\nView one with browser_view_source(target=...) using #id, a URL, 'html', 'dom' or 'inline:N'."
                " Recover original files with browser_sourcemaps.")
        return wrap_untrusted(s.page.url, "browser_sources", body)
    return _guarded(ctx, 30, action)


def browser_view_source(args: dict, ctx: ToolContext) -> str:
    target = str(args.get("target") or "html").strip()

    def action():
        s = _session(ctx)
        url = s.page.url
        if target == "html":
            if s.main_doc_id is None:
                raise ToolError("the main document wasn't captured; try target='dom'")
            ex = s.exchanges[s.main_doc_id]
            raw, kind, url, name = ex.get("body") or b"", "html", ex["url"], "index.html"
        elif target == "dom":
            raw, kind, name = s.page.content().encode(), "html", "dom.html"
        elif target.startswith("inline:"):
            i, text = -1, None
            try:
                i = int(target.split(":", 1)[1])
                text = s.page.evaluate("(i) => document.scripts[i] ? document.scripts[i].textContent : null", i)
            except (ValueError, s._PWError):
                text = None
            if text is None:
                raise ToolError(f"no inline script {target!r}; see browser_sources")
            raw, kind, name = text.encode(), "js", f"inline-{i}.js"
        else:
            ex = _exchange(s, target)
            if ex.get("body") is None:
                raise ToolError("that response's body wasn't stored (binary type or too large)")
            raw, kind, url = ex["body"], classify(ex["content_type"], ex["url"]), ex["url"]
            name = None
        if kind == "binary":
            raise ToolError("that resource is binary; use browser_request for its headers and size")
        text = raw.decode("utf-8", errors="replace")
        note = ""
        if args.get("beautify", True) and kind in ("js", "css", "html", "json"):
            if len(text) <= 1_500_000:
                text = beautify(text, kind)
            else:
                note = " (too large to beautify; shown as-is)"
        lines = text.splitlines()
        header = f"Source: {url}  [{kind}, {len(lines):,} lines{note}]"
        if args.get("save"):
            parts = ["sources", host_of(url)] + (safe_parts(urlsplit(url).path) if name is None else [name])
            if name is None and not re.search(r"\.[A-Za-z0-9]{1,6}$", parts[-1]):
                parts[-1] += {"js": ".js", "css": ".css", "json": ".json", "html": ".html"}.get(kind, ".txt")
            saved = _save_files(ctx, f"browser_view_source save {parts[-1]}", [(parts, text.encode())])
            header += f"\nSaved to workspace: {saved[0]}  (use grep / read_file on it)"
        pattern = args.get("search")
        if pattern:
            try:
                rx = re.compile(pattern, re.IGNORECASE)
            except re.error as e:
                raise ToolError(f"invalid search regex: {e}")
            hits = [i for i, line in enumerate(lines) if rx.search(line)]
            blocks, shown = [], set()
            for i in hits[:60]:
                lo, hi = max(0, i - 2), min(len(lines), i + 3)
                if any(j in shown for j in range(lo, hi)):
                    lo = max(lo, max(shown) + 1)
                shown.update(range(lo, hi))
                blocks.append(_numbered([l[:300] for l in lines[lo:hi]], lo + 1))
            body = f"{header}\n{len(hits)} match(es) for {pattern!r}" + (" (first 60 shown)" if len(hits) > 60 else "")
            body += "\n\n" + "\n--\n".join(blocks) if blocks else ""
        else:
            start = max(1, int(args.get("offset") or 1))
            count = max(1, min(int(args.get("limit") or 300), 2000))
            chunk = [l[:400] for l in lines[start - 1:start - 1 + count]]
            body = f"{header}\n[lines {start}-{start + len(chunk) - 1} of {len(lines)}]\n{_numbered(chunk, start)}"
        return wrap_untrusted(url, "browser_view_source", truncate_middle(body, 40_000))
    return _guarded(ctx, 60, action)


def browser_sourcemaps(args: dict, ctx: ToolContext) -> str:
    def action():
        s = _session(ctx)
        targets = [_exchange(s, args["target"])] if args.get("target") else [
            ex for ex in s.exchanges if ex.get("body") is not None and classify(ex["content_type"], ex["url"]) in ("js", "css")]
        files: list[tuple[list[str], bytes]] = []
        report, total, seen = [], 0, set()
        for ex in targets:
            ref = sourcemap_url(ex)
            if not ref:
                continue
            try:
                if ref.startswith("data:"):
                    raw = decode_data_url(ref)
                else:
                    status, _, raw = s.safe_get(ref)
                    if status >= 400:
                        report.append(f"#{ex['id']} {ref[:120]}: HTTP {status}")
                        continue
                smap = json.loads(raw)
            except (ToolError, ValueError) as e:
                report.append(f"#{ex['id']} {ref[:120]}: could not load ({e})")
                continue
            maps = [sec.get("map", {}) for sec in smap.get("sections", [])] if "sections" in smap else [smap]
            listed = written = missing = 0
            for m in maps:
                root = m.get("sourceRoot") or ""
                contents = m.get("sourcesContent") or []
                for i, src in enumerate(m.get("sources") or []):
                    listed += 1
                    content = contents[i] if i < len(contents) else None
                    if not isinstance(content, str):
                        missing += 1
                        continue
                    parts = ["sources", host_of(ex["url"]), "_original"] + safe_parts(root + "/" + src if root else src)
                    key = "/".join(parts)
                    if key in seen or len(files) >= 3000 or total + len(content) > 60_000_000:
                        continue
                    seen.add(key)
                    data = content.encode()
                    total += len(data)
                    files.append((parts, data))
                    written += 1
            report.append(f"#{ex['id']} {ex['url'][:100]} -> {listed} sources listed, {written} recovered"
                          + (f", {missing} without embedded content" if missing else ""))
        if not report:
            return wrap_untrusted(s.page.url, "browser_sourcemaps",
                                  "No source maps referenced by the captured scripts/styles.")
        saved = _save_files(ctx, "browser_sourcemaps", files) if files else []
        tops: dict[str, int] = {}
        for p in saved:
            top = "/".join(p.split("/")[:5])
            tops[top] = tops.get(top, 0) + 1
        body = "\n".join(report)
        if saved:
            body += (f"\n\nSaved {len(saved)} original source file(s) ({total:,} bytes) into the workspace:\n"
                     + "\n".join(f"  {k}/  ({v} files)" for k, v in sorted(tops.items(), key=lambda kv: -kv[1])[:25])
                     + "\nExplore them with find, grep and read_file.")
        return wrap_untrusted(s.page.url, "browser_sourcemaps", body)
    return _guarded(ctx, 120, action)


# ---- network inspector -----------------------------------------------------------------------------------

def _frames_of(init: dict, depth: int):
    """Yield ('frame', callFrame) / ('async', description) entries of a DevTools initiator stack."""
    stack, n = (init or {}).get("stack"), 0
    while stack and n < depth:
        if stack.get("description") and n:
            yield "async", stack["description"]
        for f in stack.get("callFrames", []):
            if n >= depth:
                return
            yield "frame", f
            n += 1
        stack = stack.get("parent")


def format_initiator(s, init: dict | None, depth: int = 8) -> list[str]:
    from .devtools import _script_label
    if not init:
        return ["(not recorded: e.g. a request from a cross-origin frame, or made by the harness)"]
    kind = init.get("type", "other")
    head = f"type: {kind}"
    if init.get("url"):
        head += f" (from {_script_label(s, init['url'])}" + (f" line {init['lineNumber'] + 1})" if "lineNumber" in init else ")")
    lines = [head]
    for what, item in _frames_of(init, depth):
        if what == "async":
            lines.append(f"  -- async: {item} --")
        else:
            lines.append(f"  at {item.get('functionName') or '(anonymous)'} ({_script_label(s, item.get('url', ''))}:"
                         f"{item.get('lineNumber', 0) + 1}:{item.get('columnNumber', 0) + 1})")
    return lines


def short_initiator(s, init: dict | None) -> str:
    from .devtools import _script_label
    if not init:
        return ""
    for what, f in _frames_of(init, 1):
        return f"<- {f.get('functionName') or 'anon'} @ {_script_label(s, f.get('url', ''))}:{f.get('lineNumber', 0) + 1}"
    return f"<- {init.get('type', 'other')}"

def browser_network(args: dict, ctx: ToolContext) -> str:
    def action():
        s = _session(ctx)
        flt = args.get("filter") or ""
        rx = None
        if len(flt) > 2 and flt.startswith("/") and flt.endswith("/"):
            try:
                rx = re.compile(flt[1:-1], re.IGNORECASE)
            except re.error as e:
                raise ToolError(f"invalid regex: {e}")
        want_type, want_method, want_status = args.get("type"), args.get("method"), args.get("status")
        rows = []
        for ex in s.exchanges:
            if rx and not rx.search(ex["url"]) or (not rx and flt and flt.lower() not in ex["url"].lower()):
                continue
            if want_type and ex["type"] != want_type or want_method and ex["method"] != want_method.upper():
                continue
            if want_status is not None and ex["status"] != int(want_status):
                continue
            who = short_initiator(s, s.initiator_for(ex)) if ex["type"] in ("xhr", "fetch", "websocket", "eventsource", "other") else ""
            tab = f"  [tab {ex['tab']}]" if ex.get("tab") is not None and len(s.tabs) > 1 else ""
            rows.append(f"#{ex['id']:<4} {ex['method']:<6} {ex['status']} {ex['type']:<10} {ex['size']:>9,} B  "
                        f"{ex['content_type'].split(';')[0]:<24} {ex['url'][:180]}" + (f"  {who}" if who else "") + tab)
        limit = max(1, min(int(args.get("limit") or 80), 500))
        body = (f"{len(rows)} of {len(s.exchanges)} captured request(s)" + (f", showing the last {limit}" if len(rows) > limit else "")
                + ":\n" + ("\n".join(rows[-limit:]) or "(none)"))
        if s.guard.blocked:
            body += f"\n\n{len(s.guard.blocked)} request(s) were blocked by the address guard (see browser_read)."
        if s.websockets:
            body += f"\n{len(s.websockets)} WebSocket connection(s): see browser_websockets."
        body += ("\n\nNote: this browser's cache is disabled (every request passes through the address guard), so "
                 "repeat loads re-fetch resources that a normal visitor's browser would serve from cache. Don't draw "
                 "conclusions about caching from this list.")
        body += "\n\nDetails: browser_request(id). Endpoint summary: browser_api_map."
        return wrap_untrusted(s.page.url, "browser_network", body)
    return _guarded(ctx, 30, action)


def _show_body(raw: bytes | None, content_type: str, url: str, limit: int) -> str:
    if raw is None:
        return "(body not stored: binary resource type or too large)"
    if not raw:
        return "(empty)"
    kind = classify(content_type, url)
    if kind == "binary":
        return f"<{len(raw):,} bytes binary>"
    text = raw.decode("utf-8", errors="replace")
    if kind == "json":
        text = beautify(text, "json")
    return truncate_middle(text, limit)


def browser_request(args: dict, ctx: ToolContext) -> str:
    def action():
        s = _session(ctx)
        ex = _exchange(s, args["id"])
        limit = max(500, min(int(args.get("max_body_chars") or 6000), 50_000))
        lines = [f"#{ex['id']} {ex['method']} {ex['url']}", f"type: {ex['type']}" + (" (main document)" if ex["main"] else "")
                 + (f", tab {ex['tab']}" if ex.get("tab") is not None and len(s.tabs) > 1 else "")]
        if ex.get("request_url") and ex["request_url"] != ex["url"] or ex.get("redirects"):
            lines.append(f"requested as {ex.get('request_url')}; redirect chain followed by the browser (each hop "
                         f"checked by the harness egress proxy): {'; '.join(ex.get('redirects') or []) or 'see URL'}")
        lines += ["", "INITIATOR (what sent this request)"] + [f"  {l}" for l in format_initiator(s, s.initiator_for(ex))]
        lines += ["", "REQUEST HEADERS"]
        lines += [f"  {k}: {v[:400]}" for k, v in sorted(ex["req_headers"].items())]
        if ex.get("post_data"):
            post = ex["post_data"]
            ctype = ex["req_headers"].get("content-type", "")
            if "json" in ctype:
                post = beautify(post, "json")
            elif "form" in ctype:
                post = "\n".join(f"{k} = {v}" for k, v in parse_qsl(post, keep_blank_values=True)) or post
            lines += ["", "REQUEST BODY", truncate_middle(post, limit)]
        lines += ["", f"RESPONSE {ex['status']}  ({ex['size']:,} bytes)", "RESPONSE HEADERS"]
        lines += [f"  {k}: {v[:400]}" for k, v in ex["resp_header_list"]]
        if args.get("include_body", True):
            lines += ["", "RESPONSE BODY", _show_body(ex.get("body"), ex["content_type"], ex["url"], limit)]
        return wrap_untrusted(ex["url"], "browser_request", "\n".join(lines))
    return _guarded(ctx, 30, action)


def browser_websockets(args: dict, ctx: ToolContext) -> str:
    def action():
        s = _session(ctx)
        if not s.websockets:
            return wrap_untrusted(s.page.url, "browser_websockets", "No WebSocket connections captured.")
        if args.get("id") is None:
            body = "\n".join(f"ws#{w['id']} {w['url'][:160]}  frames: {len(w['frames'])}"
                             + (f" (+{w['dropped']} older dropped)" if w["dropped"] else "")
                             + ("  [closed]" if w["closed"] else "") for w in s.websockets)
            return wrap_untrusted(s.page.url, "browser_websockets", body + "\n\nShow frames: browser_websockets(id=N).")
        i = int(args["id"])
        if not 0 <= i < len(s.websockets):
            raise ToolError(f"no WebSocket #{i}")
        w = s.websockets[i]
        limit = max(1, min(int(args.get("limit") or 50), 500))
        frames = w["frames"][-limit:]
        body = f"ws#{i} {w['url']}\n" + "\n".join(
            f"{'→' if f['dir'] == 'sent' else '←'} {f['size']:>7} B  {truncate_middle(f['data'], 600)}" for f in frames)
        return wrap_untrusted(w["url"], "browser_websockets", body)
    return _guarded(ctx, 30, action)


def browser_api_map(args: dict, ctx: ToolContext) -> str:
    def action():
        s = _session(ctx)
        return wrap_untrusted(s.page.url, "browser_api_map", api_map(s.exchanges, bool(args.get("include_documents"))))
    return _guarded(ctx, 30, action)


def browser_export_har(args: dict, ctx: ToolContext) -> str:
    def action():
        s = _session(ctx)
        name = re.sub(r"[^A-Za-z0-9._-]", "_", args.get("name") or time.strftime("capture-%Y%m%d-%H%M%S"))[:64]
        har = build_har(s.exchanges, s.page.url, s.page.title())
        from .base import hide_session_secrets  # a logged-in session's cookies must not land in a workspace file
        text = hide_session_secrets(json.dumps(har, indent=1), ctx)
        saved = _save_files(ctx, f"browser_export_har {name}", [(["har", f"{name}.har"], text.encode())])
        return (f"Saved {len(har['log']['entries'])} request(s) to workspace: {saved[0]} "
                "(open it in Chrome DevTools -> Network -> Import HAR, or read it with read_file/grep).")
    return _guarded(ctx, 60, action)


# ---- page intelligence -----------------------------------------------------------------------------------

def browser_page_map(args: dict, ctx: ToolContext) -> str:
    def action():
        s = _session(ctx)
        max_items = max(10, min(int(args.get("max_items") or 150), 500))
        try:
            aria = s.page.locator("body").aria_snapshot(timeout=10_000)
        except s._PWError:
            aria = "(accessibility snapshot unavailable)"
        from .devtools import collect_elements, format_item, frames_summary, hide_passwords, password_values
        aria = hide_passwords(aria, password_values(s))  # the accessibility snapshot shows typed passwords
        layout = bool(args.get("layout"))
        items, notes = collect_elements(s, "interactive", "", max_items)
        if layout:  # reading order: top to bottom, then left to right
            items.sort(key=lambda it: (not it["visible"], it["py"] // 20, it["px"]))
        rows = [format_item(it, layout=layout) for it in items]
        frames = frames_summary(s)
        body = (f"Page: {s.page.url}\nTitle: {s.page.title()}\n"
                + ("Frames:\n" + "\n".join(f"  {f}" for f in frames) + "\n" if len(frames) > 1 else "")
                + f"\n--- Structure (accessibility tree) ---\n{truncate_middle(aria, 8000)}\n\n"
                f"--- Interactive elements ({len(rows)}; all frames and shadow DOM) ---\n" + ("\n".join(rows) or "(none)")
                + "".join(f"\nNote: {n}" for n in notes)
                + "\n\nAct on an element with browser_action(ref=...), look closer with browser_inspect(ref=...)."
                + ("" if layout else " layout=true adds positions (x,y w x h) in reading order."))
        return wrap_untrusted(s.page.url, "browser_page_map", body)
    return _guarded(ctx, 45, action)


BASE_ACTIONS = ("click", "type", "press", "select", "check", "uncheck", "hover", "scroll", "wait", "dialog")
from .interact import EXTRA_ACTIONS  # noqa: E402
ACTIONS = BASE_ACTIONS + EXTRA_ACTIONS


def browser_action(args: dict, ctx: ToolContext) -> str:
    act = (args.get("action") or "").lower()
    if act not in ACTIONS:
        raise ToolError(f"action must be one of {', '.join(ACTIONS)}")
    selector, text, key, ref = args.get("selector"), args.get("text"), args.get("key"), args.get("ref")
    frame_tag = args.get("frame")
    needs_selector = act in ("click", "type", "select", "check", "uncheck", "hover")
    if needs_selector and not (selector or ref):
        raise ToolError(f"'{act}' needs a ref or selector (see browser_find / browser_page_map)")
    if act in ("type", "select") and text is None:
        raise ToolError(f"'{act}' needs text")
    if act == "press" and not key:
        raise ToolError("'press' needs a key, e.g. Enter, Tab, ArrowDown")
    if act == "dialog" and (text or "").lower() not in ("accept", "dismiss"):
        raise ToolError("'dialog' needs text='accept' or text='dismiss' (and optionally key=<text to enter in prompts>)")
    if act in ("upload", "drag") and not (selector or ref) and not (act == "drag" and args.get("x") is not None):
        raise ToolError(f"'{act}' needs a ref or selector" + (" (or x, y)" if act == "drag" else " of the file input"))
    args = dict(args)
    if act == "upload":  # read the files now (workspace-confined) so a bad path fails before anyone is asked
        from .interact import upload_payload
        args["_upload_payload"] = upload_payload(ctx, args.get("files") or "")
    timeout = max(500, min(int(args.get("timeout_ms") or 10_000), 30_000))
    description = " ".join(str(p) for p in (act, ref or selector or "", f"[frame {frame_tag}]" if frame_tag else "",
                                            repr(text) if text is not None else "", key or "",
                                            f"files: {args.get('files')}" if act == "upload" else "",
                                            f"at ({args.get('x')},{args.get('y')})" if args.get("x") is not None else "") if p)
    s = _session(ctx)
    where = s.page.url
    warnings = ["Proposed after reading web content."] if ctx.web_content_this_turn else []
    warnings += s.approval_warnings() if hasattr(s, "approval_warnings") else []
    if act == "upload":
        warnings.append(f"Sends these workspace file(s) to {urlsplit(where).netloc}.")
    # Uploads always ask (sending workspace files to a website is how a hostile page would exfiltrate them).
    from .base import auto_mode
    if act == "upload" or ((ctx.cfg.approve_page_scripts or getattr(s, "strict", False)) and not auto_mode(ctx)):
        try:
            approved = ctx.approver(description, where, warnings, "upload" if act == "upload" else "page_js") is True
        except Exception:
            approved = False
        decision = "approved" if approved else "denied"
    else:
        approved, decision = True, "auto"
        if ctx.display:
            try:
                ctx.display("page_action", where, description, warnings)
            except Exception:
                pass
    if ctx.log:
        ctx.log.event("approval", tool="browser_action", action=description, page=where, decision=decision)
    if not approved:
        return "The user DENIED this page action; it was NOT performed."

    def action():
        from .devtools import frame_by_tag, resolve_ref
        from .interact import report_watch, run_extra_action, start_watch
        page = s.page
        watch = start_watch(s) if args.get("watch") else None
        note = ""
        if act == "dialog":
            s.dialog_policy = {"accept": text.lower() == "accept", "text": key}
            return (f"From now on, confirm/prompt dialogs on this page will be {text.lower()}ed"
                    + (f" (prompts answered with {key!r})" if key and text.lower() == "accept" else "")
                    + ". Alerts and leave-page prompts are always accepted.")
        if act in EXTRA_ACTIONS:
            loc = None
        elif ref:
            _, loc = resolve_ref(s, ref)   # an ElementHandle: same action methods as a locator
        elif selector:
            loc = (frame_by_tag(s, frame_tag) if frame_tag else page.main_frame).locator(selector).first
        else:
            loc = None
        try:
            if act in EXTRA_ACTIONS:
                note = run_extra_action(s, ctx, act, args, timeout)
            elif act == "click":
                loc.click(timeout=timeout)
            elif act == "type":
                loc.fill(text, timeout=timeout)
                if args.get("submit"):
                    loc.press("Enter", timeout=timeout)
            elif act == "press":
                (loc.press(key, timeout=timeout) if loc else page.keyboard.press(key))
            elif act == "select":
                loc.select_option(text, timeout=timeout)
            elif act == "check":
                loc.check(timeout=timeout)
            elif act == "uncheck":
                loc.uncheck(timeout=timeout)
            elif act == "hover":
                loc.hover(timeout=timeout)
            elif act == "scroll":
                if loc:
                    loc.scroll_into_view_if_needed(timeout=timeout)
                else:
                    page.mouse.wheel(0, -2500 if (text or "").lower() == "up" else 2500)
            elif act == "wait":
                if loc is not None and ref:
                    loc.wait_for_element_state("visible", timeout=timeout)
                elif loc:
                    loc.wait_for(state="visible", timeout=timeout)
                elif text:
                    page.get_by_text(text).first.wait_for(state="visible", timeout=timeout)
                else:
                    page.wait_for_load_state("networkidle", timeout=timeout)
        except s._PWError as e:
            lines = str(e).splitlines()
            # Playwright's call log says WHY (not visible, another element intercepts pointer events, not stable...)
            why = [l.strip(" -") for l in lines[1:] if re.search(
                r"intercepts pointer|not visible|not stable|not enabled|outside of the viewport|detached|retrying", l)]
            msg = lines[0][:300] + ("; " + "; ".join(dict.fromkeys(why[-3:]))[:400] if why else "")
            raise ToolError(f"{act} failed: {msg}. Check the element with browser_find or browser_inspect "
                            "(it may be hidden, covered, disabled or in another frame).")
        s._settle(2_000)
        s.let_new_tabs_load()
        body = f"Done: {description}" + (f" ({note})" if note else "") + "\n\n"
        if watch is not None:
            body += report_watch(s, watch) + "\n\n"
        body += s.report(include_text=act in ("back", "forward", "reload"))
        return wrap_untrusted(s.page.url, "browser_action", body)
    from .browser import JS_DEADLINE_S
    return s.guarded(JS_DEADLINE_S, action)


_STORAGE_JS = """async () => {
  const dump = (st) => { const o = {}; try { for (let i = 0; i < st.length; i++) { const k = st.key(i);
      o[k] = String(st.getItem(k)).slice(0, 100000); } } catch (e) { return {error: String(e)}; } return o; };
  let dbs = [];
  try { dbs = indexedDB.databases ? (await indexedDB.databases()).map(d => `${d.name} v${d.version}`) : []; } catch (e) {}
  return {local: dump(localStorage), session: dump(sessionStorage), indexeddb: dbs};
}"""


def browser_storage(args: dict, ctx: ToolContext) -> str:
    def action():
        from .base import hide_session_secrets
        s = _session(ctx)
        if s.logged_in:
            s.refresh_secrets()
        # Hide secrets BEFORE truncating: a cut-off token is no longer an exact match for its full value.
        show = lambda v, n: truncate_middle(hide_session_secrets(str(v), ctx), n)  # noqa: E731
        cookies = s._context.cookies()
        lines = [f"Page: {s.page.url}", "", f"--- Cookies ({len(cookies)}) ---"]
        for c in cookies:
            flags = [f for f, on in (("Secure", c.get("secure")), ("HttpOnly", c.get("httpOnly"))) if on]
            flags.append(f"SameSite={c.get('sameSite', '?')}")
            expires = c.get("expires", -1)
            when = "session" if expires in (-1, None) else time.strftime("%Y-%m-%d", time.gmtime(expires))
            lines.append(f"{c['name']} = {show(c.get('value', ''), 120)}\n"
                         f"    domain {c.get('domain')} path {c.get('path')} · {' '.join(flags)} · expires {when}")
        try:
            st = s.page.evaluate(_STORAGE_JS)
        except s._PWError as e:
            st = {"local": {"error": str(e)[:200]}, "session": {}, "indexeddb": []}
        for label, key in (("localStorage", "local"), ("sessionStorage", "session")):
            entries = st.get(key) or {}
            lines += ["", f"--- {label} ({len(entries)}) ---"]
            lines += [f"{k} = {show(v, 400)}" for k, v in list(entries.items())[:100]]
        lines += ["", f"--- IndexedDB ---", ", ".join(st.get("indexeddb") or []) or "(none)",
                  "", "Tip: tokens that start with eyJ are JWTs; read them with decode."]
        return wrap_untrusted(s.page.url, "browser_storage", "\n".join(lines))
    return _guarded(ctx, 30, action)


_FINGERPRINT_JS = """() => { const d = {}; const w = window; const q = (s) => document.querySelector(s);
  if (w.React || q('[data-reactroot], [data-reactid]') || w.__REACT_DEVTOOLS_GLOBAL_HOOK__ && w.__REACT_DEVTOOLS_GLOBAL_HOOK__.renderers && w.__REACT_DEVTOOLS_GLOBAL_HOOK__.renderers.size) d.React = (w.React && w.React.version) || '';
  if (w.__NEXT_DATA__ || q('#__NEXT_DATA__')) d['Next.js'] = (w.next && w.next.version) || '';
  if (w.Vue || w.__VUE__ || q('[data-v-app]')) d.Vue = (w.Vue && w.Vue.version) || '';
  if (w.__NUXT__ || w.$nuxt) d.Nuxt = '';
  if (w.angular) d.AngularJS = (w.angular.version && w.angular.version.full) || '';
  if (q('[ng-version]')) d.Angular = q('[ng-version]').getAttribute('ng-version');
  if (w.jQuery) d.jQuery = (w.jQuery.fn && w.jQuery.fn.jquery) || '';
  if (q('[class*="svelte-"]')) d.Svelte = '';
  if (w.___gatsby) d.Gatsby = '';
  if (w.Ember) d.Ember = w.Ember.VERSION || '';
  if (w.Alpine) d.Alpine = w.Alpine.version || '';
  if (w.htmx) d.htmx = w.htmx.version || '';
  if (w.Shopify) d.Shopify = '';
  if (q('link[href*="wp-content"], script[src*="wp-includes"]')) d.WordPress = '';
  if (w.dataLayer || w.gtag || w.ga) d['Google Analytics / Tag Manager'] = '';
  if (w.Sentry) d.Sentry = '';
  if (w.Stripe) d['Stripe.js'] = '';
  if (w.grecaptcha) d.reCAPTCHA = '';
  if (w.turnstile) d['Cloudflare Turnstile'] = '';
  const gen = q('meta[name="generator"]'); if (gen) d['meta generator'] = gen.content;
  return d; }"""

HEADER_HINTS = [("cf-ray", "Cloudflare"), ("x-vercel-id", "Vercel"), ("x-amz-cf-id", "Amazon CloudFront"),
                ("x-served-by", "Fastly (likely)"), ("x-github-request-id", "GitHub Pages"),
                ("x-nextjs-cache", "Next.js"), ("x-drupal-cache", "Drupal"), ("x-shopify-stage", "Shopify"),
                ("x-nf-request-id", "Netlify"), ("x-azure-ref", "Azure Front Door"), ("fly-request-id", "Fly.io")]
SECURITY_HEADERS = ["content-security-policy", "strict-transport-security", "x-frame-options",
                    "x-content-type-options", "referrer-policy", "permissions-policy",
                    "cross-origin-opener-policy", "cross-origin-embedder-policy", "cross-origin-resource-policy"]


def security_findings(main: dict, exchanges: list[dict]) -> list[str]:
    h = main["resp_headers"]
    https = main["url"].startswith("https://")
    out = ["--- Security headers (main document) ---"]
    for name in SECURITY_HEADERS:
        out.append(f"{'✓' if name in h else '✗'} {name}" + (f": {truncate_middle(h[name], 160)}" if name in h else ""))
    csp = parse_csp(h.get("content-security-policy", ""))
    if csp:
        notes = []
        for directive, sources in csp.items():
            if "'unsafe-inline'" in sources and directive in ("script-src", "default-src"):
                notes.append(f"{directive} allows 'unsafe-inline'")
            if "'unsafe-eval'" in sources:
                notes.append(f"{directive} allows 'unsafe-eval'")
            if "*" in sources:
                notes.append(f"{directive} allows any origin (*)")
        for needed in ("default-src", "object-src", "base-uri", "frame-ancestors"):
            if needed not in csp:
                notes.append(f"no {needed}")
        out.append("CSP notes: " + ("; ".join(notes) if notes else "none"))
    if https and "strict-transport-security" in h and "max-age=0" in h["strict-transport-security"]:
        out.append("HSTS max-age=0 (disabled)")
    out.append("")
    out.append("--- Cookies set by responses ---")
    seen = 0
    for ex in exchanges:
        for name, value in ex["resp_header_list"]:
            if name.lower() != "set-cookie":
                continue
            seen += 1
            low = value.lower()
            missing = [f for f in ("secure", "httponly", "samesite") if f not in low]
            out.append(f"{value.split('=', 1)[0]} (from {urlsplit(ex['url']).hostname})"
                       + (f": missing {', '.join(missing)}" if missing else ": Secure, HttpOnly, SameSite set"))
            if seen >= 40:
                break
    if not seen:
        out.append("(none seen)")
    mixed = [ex["url"] for ex in exchanges if https and ex["url"].startswith("http://")]
    out += ["", f"--- Mixed content (http:// on an https page): {len(mixed)} ---"] + [f"  {u[:150]}" for u in mixed[:15]]
    cors = sorted({f"{urlsplit(ex['url']).hostname}: {ex['resp_headers'].get('access-control-allow-origin')}"
                   + (" + credentials" if ex["resp_headers"].get("access-control-allow-credentials") == "true" else "")
                   for ex in exchanges if ex["resp_headers"].get("access-control-allow-origin")})
    out += ["", f"--- CORS (Access-Control-Allow-Origin) ---"] + ([f"  {c}" for c in cors[:20]] or ["  (none)"])
    disclosures = [f"{k}: {h[k]}" for k in ("server", "x-powered-by", "x-aspnet-version", "x-generator", "via") if k in h]
    out += ["", "--- Version / platform disclosure ---"] + ([f"  {d}" for d in disclosures] or ["  (none)"])
    return out


def browser_security(args: dict, ctx: ToolContext) -> str:
    def action():
        s = _session(ctx)
        if s.main_doc_id is None:
            raise ToolError("the main document wasn't captured; open the page with browser_open first")
        main = s.exchanges[s.main_doc_id]
        lines = [f"Page: {main['url']}  (HTTP {main['status']})", ""] + security_findings(main, s.exchanges)
        main_host = urlsplit(main["url"]).hostname or ""
        hosts: dict[str, int] = {}
        for ex in s.exchanges:
            host = urlsplit(ex["url"]).hostname or ""
            if host and host != main_host and not host.endswith("." + main_host):
                hosts[host] = hosts.get(host, 0) + 1
        lines += ["", f"--- Third-party hosts ({len(hosts)}) ---"]
        lines += [f"  {h} ({n})" for h, n in sorted(hosts.items(), key=lambda kv: -kv[1])[:30]] or ["  (none)"]
        try:
            tech = s.page.evaluate(_FINGERPRINT_JS)
        except s._PWError:
            tech = {}
        for header, product in HEADER_HINTS:
            if header in main["resp_headers"]:
                tech.setdefault(product, "")
        lines += ["", "--- Technology fingerprint ---"]
        lines += [f"  {k}{' ' + str(v) if v else ''}" for k, v in sorted(tech.items())] or ["  (nothing recognised)"]
        lines += ["", "This is a passive review of what the browser received; it is not a vulnerability scan."]
        return wrap_untrusted(main["url"], "browser_security", "\n".join(lines))
    return _guarded(ctx, 45, action)


# ---- tool definitions ------------------------------------------------------------------------------------

def _t(name, description, properties, required, func):
    return Tool(name, description, {"type": "object", "properties": properties, "required": required}, func,
                returns_web_content=True, needs_session=True)


_INT = {"type": "integer"}
WEBINTEL_TOOLS = [
    _t("browser_sources", "List every script and stylesheet the open page loaded (with ids), its inline scripts, and "
       "which have source maps.", {}, [], browser_sources),
    _t("browser_view_source", "View the source of the page or one of its scripts/styles, beautified (minified code "
       "made readable), with line numbers. Page through it with offset/limit, or search it with a regex. save=true "
       "writes the full beautified file into workspace/sources/ for grep/read_file.",
       {"target": {"type": "string", "description": "'html' (as served), 'dom' (rendered), 'inline:N', a request #id or URL"},
        "beautify": {"type": "boolean", "description": "Default true"},
        "search": {"type": "string", "description": "Regex; show matching lines with context instead of a page of lines"},
        "offset": {"type": "integer", "description": "First line (default 1)"},
        "limit": {"type": "integer", "description": "Number of lines (default 300)"},
        "save": {"type": "boolean", "description": "Save the full (beautified) file into the workspace"}},
       [], browser_view_source),
    _t("browser_sourcemaps", "Recover original (pre-minification) source files from the source maps of the page's "
       "scripts/styles and save them under workspace/sources/<host>/_original/.",
       {"target": {"type": "string", "description": "One script's #id or URL (default: all with source maps)"}},
       [], browser_sourcemaps),
    _t("browser_network", "List captured requests (ids, method, status, type, size, URL). Filter by URL substring or "
       "/regex/, type (document, script, xhr, fetch, stylesheet, image...), method or status.",
       {"filter": {"type": "string"}, "type": {"type": "string"}, "method": {"type": "string"},
        "status": _INT, "limit": _INT}, [], browser_network),
    _t("browser_request", "Full details of one captured request: request headers and body, response status, headers "
       "and body (JSON pretty-printed).",
       {"id": {"type": "string", "description": "Request #id from browser_network, or its URL"},
        "include_body": {"type": "boolean"}, "max_body_chars": _INT}, ["id"], browser_request),
    _t("browser_websockets", "List WebSocket connections the page opened, or show the recent messages of one.",
       {"id": _INT, "limit": _INT}, [], browser_websockets),
    _t("browser_api_map", "Summarize the API endpoints the page called (XHR/fetch/JSON): method, normalized path, "
       "query parameters, request body fields, status codes and response shape.",
       {"include_documents": {"type": "boolean"}}, [], browser_api_map),
    _t("browser_export_har", "Save all captured requests and responses as a HAR file in workspace/har/ "
       "(importable into Chrome DevTools).", {"name": {"type": "string"}}, [], browser_export_har),
    _t("browser_page_map", "Map the open page: its accessibility tree (structure, headings, landmarks) and every "
       "interactive element (links, buttons, inputs, forms) in every frame and shadow DOM, each with a ref for "
       "browser_action / browser_inspect. layout=true adds positions in reading order.",
       {"max_items": _INT, "layout": {"type": "boolean"}}, [], browser_page_map),
    _t("browser_action", "Interact with the page like a user, with real (trusted) events, on an element ref (or a "
       "selector): click, type (fills an input; submit=true presses Enter), press (a key), select (an option), "
       "check, uncheck, hover, scroll (element, or text='up'/'down'), wait (for an element, some text, or network "
       "idle), dialog (text='accept'|'dismiss' sets how confirm/prompt popups are answered; key = prompt text), "
       "back, forward, reload, click_at (x, y), dblclick, right_click, drag (from ref/selector/x,y to "
       "to_ref/to_selector/to_x,to_y), wheel (dx, dy), keys (type text key by key into the focused element), "
       "upload (files = workspace paths into a file input; always asks the user). watch=true reports what changed "
       "(DOM, requests, storage, cookies).",
       {"action": {"type": "string", "description": "|".join(ACTIONS)},
        "ref": {"type": "string", "description": "Element ref from browser_find / browser_page_map / browser_screenshot (preferred)"},
        "selector": {"type": "string", "description": "CSS selector (pierces shadow DOM), if you have no ref"},
        "frame": {"type": "string", "description": "Frame tag for the selector (main, f1...)"},
        "text": {"type": "string"}, "key": {"type": "string"}, "submit": {"type": "boolean"},
        "x": {"type": "number"}, "y": {"type": "number"}, "to_ref": {"type": "string"},
        "to_selector": {"type": "string"}, "to_x": {"type": "number"}, "to_y": {"type": "number"},
        "dx": {"type": "number"}, "dy": {"type": "number"}, "button": {"type": "string"}, "count": _INT,
        "files": {"type": "string", "description": "upload: comma-separated workspace paths"},
        "watch": {"type": "boolean", "description": "Report what changed because of the action"},
        "timeout_ms": _INT}, ["action"], browser_action),
    _t("browser_storage", "Show the page's cookies (with Secure/HttpOnly/SameSite flags), localStorage, "
       "sessionStorage and IndexedDB databases.", {}, [], browser_storage),
    _t("browser_security", "Passive security and technology review of the open page: security headers and CSP "
       "notes, cookie flags, mixed content, CORS, version disclosure, third-party hosts and framework fingerprint.",
       {}, [], browser_security),
]
