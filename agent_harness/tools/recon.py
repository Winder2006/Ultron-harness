"""site_recon: research a whole site, not just one page. Every request goes through fetch_raw (the address guard:
DNS checked, private/loopback/metadata blocked, every redirect hop re-checked); the TLS check connects only to the
vetted IP. Lookups at third parties (crt.sh certificate logs, Google DNS-over-HTTPS, rdap.org, archive.org) reveal
the domain being researched to those services; the tool description says so.

Checks: headers, robots, sitemap, security_txt, tls, dns, rdap, crtsh, wayback, crawl (bounded same-site crawl).
"""
from __future__ import annotations

import json
import re
import socket
import ssl
import time
from collections import Counter
from html import unescape
from urllib.parse import parse_qsl, urljoin, urlsplit

from .. import scope
from ..netguard import BlockedURLError, check_url
from .base import Tool, ToolContext, ToolError, truncate_middle, wrap_untrusted

ALL_CHECKS = ("headers", "robots", "sitemap", "security_txt", "tls", "dns", "rdap", "crtsh", "wayback", "crawl")
TOTAL_BUDGET_S = 150
CRAWL_BUDGET_S = 60
MAX_CRAWL = 100
RESOLVER = socket.getaddrinfo   # tests replace these two
CLIENT = None
_TWO_LEVEL = {"co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au", "org.au", "co.nz", "co.jp", "com.br", "com.cn",
              "co.in", "co.za", "com.mx", "com.tr", "com.sg", "com.hk"}


def registrable(host: str) -> str:
    parts = host.lower().strip(".").split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in _TWO_LEVEL:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _fetch(url: str, max_bytes: int = 2_000_000, kind: str = "agent"):
    """kind: "agent" for requests to the site under study, "read" for external lookup services (scope lists)."""
    from .web import fetch_raw
    return fetch_raw(url, resolver=RESOLVER, client=CLIENT, max_bytes=max_bytes, scope_kind=kind)


def _text(res) -> str:
    return res.body.decode(res.encoding or "utf-8", errors="replace")


def check_headers(base: str) -> list[str]:
    res = _fetch(base)
    lines = [f"GET {base} -> HTTP {res.status}" + (f" (redirected: {' -> '.join(res.redirects)})" if res.redirects else "")]
    interesting = ("server", "x-powered-by", "via", "x-generator", "content-security-policy", "strict-transport-security",
                   "x-frame-options", "x-content-type-options", "referrer-policy", "permissions-policy",
                   "access-control-allow-origin", "set-cookie", "cf-ray", "x-amz-cf-id", "x-served-by", "x-cache")
    lines += [f"  {k}: {truncate_middle(v, 200)}" for k, v in res.headers.items() if k in interesting]
    m = re.search(r"<title[^>]*>(.*?)</title>", _text(res), re.I | re.S)
    if m:
        lines.append(f"  title: {unescape(re.sub(r'\\s+', ' ', m.group(1))).strip()[:150]}")
    return lines


def check_robots(base: str, found: dict) -> list[str]:
    res = _fetch(urljoin(base, "/robots.txt"), 500_000)
    if res.status != 200:
        return [f"/robots.txt: HTTP {res.status}"]
    rules, sitemaps, agents = [], [], set()
    for line in _text(res).splitlines():
        line = line.split("#", 1)[0].strip()
        key, _, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if key == "user-agent":
            agents.add(value)
        elif key in ("disallow", "allow") and value:
            rules.append(f"{key} {value}")
        elif key == "sitemap" and value:
            sitemaps.append(value)
    found["sitemaps"] = sitemaps
    found["robots_paths"] = [r.split(" ", 1)[1] for r in rules]
    return ([f"/robots.txt: {len(rules)} rule(s) for {len(agents)} user-agent(s)"] + [f"  {r}" for r in rules[:60]]
            + [f"  sitemap: {s}" for s in sitemaps[:10]])


def check_sitemap(base: str, found: dict) -> list[str]:
    queue = list(found.get("sitemaps") or [urljoin(base, "/sitemap.xml")])[:3]
    urls, seen, lines = [], set(), []
    while queue and len(seen) < 6:
        sm = queue.pop(0)
        if sm in seen:
            continue
        seen.add(sm)
        try:
            res = _fetch(sm, 5_000_000)
        except ToolError as e:
            lines.append(f"{sm}: {e}")
            continue
        if res.status != 200:
            lines.append(f"{sm}: HTTP {res.status}")
            continue
        locs = [unescape(l.strip()) for l in re.findall(r"<loc>(.*?)</loc>", _text(res), re.S)]
        if "<sitemapindex" in _text(res)[:2000]:
            lines.append(f"{sm}: sitemap index with {len(locs)} sitemap(s)")
            queue += locs[:3]
        else:
            lines.append(f"{sm}: {len(locs)} URL(s)")
            urls += locs
    found["sitemap_urls"] = urls
    paths = Counter("/".join(urlsplit(u).path.split("/")[:2]) or "/" for u in urls)
    if paths:
        lines.append("  sections: " + ", ".join(f"{p} ({n})" for p, n in paths.most_common(15)))
    lines += [f"  {u}" for u in urls[:40]]
    return lines or ["no sitemap found"]


def check_security_txt(base: str) -> list[str]:
    lines = []
    for path in ("/.well-known/security.txt", "/.well-known/openid-configuration"):
        try:
            res = _fetch(urljoin(base, path), 200_000)
        except ToolError as e:
            lines.append(f"{path}: {e}")
            continue
        if res.status == 200 and res.body.strip():
            body = _text(res)
            if path.endswith("openid-configuration"):
                try:
                    d = json.loads(body)
                    body = "\n".join(f"{k}: {d[k]}" for k in ("issuer", "authorization_endpoint", "token_endpoint",
                                                               "userinfo_endpoint", "scopes_supported") if k in d)
                except ValueError:
                    pass
            lines += [f"{path}:"] + [f"  {l}" for l in body.strip().splitlines()[:20]]
        else:
            lines.append(f"{path}: HTTP {res.status}")
    return lines


def check_tls(host: str, port: int = 443) -> list[str]:
    try:
        scope.enforce(f"https://{host}:{port}/", "agent", origin_only=True)
        chk = check_url(f"https://{host}:{port}/", RESOLVER)
    except (BlockedURLError, scope.ScopeError) as e:
        return [f"blocked: {e}"]
    ctx = ssl.create_default_context()
    try:
        with socket.create_connection((chk.ip, port), timeout=10) as raw:
            with ctx.wrap_socket(raw, server_hostname=host) as tls:
                cert = tls.getpeercert()
                version, cipher = tls.version(), tls.cipher()[0]
    except ssl.SSLCertVerificationError as e:
        return [f"certificate did NOT verify: {e.verify_message}"]
    except (OSError, ssl.SSLError) as e:
        return [f"TLS connection failed: {type(e).__name__}: {e}"]
    subject = dict(x[0] for x in cert.get("subject", ()))
    issuer = dict(x[0] for x in cert.get("issuer", ()))
    sans = [v for k, v in cert.get("subjectAltName", ()) if k == "DNS"]
    return [f"{version}, {cipher}", f"subject: {subject.get('commonName', '?')}",
            f"issuer: {issuer.get('organizationName', '?')} ({issuer.get('commonName', '?')})",
            f"valid: {cert.get('notBefore')} -> {cert.get('notAfter')}",
            f"names ({len(sans)}): {', '.join(sans[:40])}"]


def check_dns(host: str) -> list[str]:
    lines = []
    names = {host, registrable(host)}
    for name in sorted(names):
        for rtype in (("A", "AAAA", "CNAME", "MX", "NS", "TXT", "CAA") if name != host or len(names) == 1 else ("A", "AAAA", "CNAME")):
            try:
                res = _fetch(f"https://dns.google/resolve?name={name}&type={rtype}", 200_000, kind="read")
                data = json.loads(_text(res))
            except (ToolError, ValueError):
                continue
            answers = [a.get("data", "") for a in data.get("Answer", []) or []]
            if answers:
                lines.append(f"{name} {rtype}: " + "; ".join(truncate_middle(a, 160) for a in answers[:12]))
    return lines or ["no DNS answers"]


def check_rdap(host: str) -> list[str]:
    dom = registrable(host)
    res = _fetch(f"https://rdap.org/domain/{dom}", 500_000, kind="read")
    if res.status != 200:
        return [f"RDAP {dom}: HTTP {res.status}"]
    d = json.loads(_text(res))
    events = {e.get("eventAction"): e.get("eventDate", "")[:10] for e in d.get("events", [])}
    registrar = ""
    for ent in d.get("entities", []):
        if "registrar" in ent.get("roles", []):
            for item in (ent.get("vcardArray") or [None, []])[1]:
                if item[0] == "fn":
                    registrar = item[3]
    return [f"{dom}: registrar {registrar or '?'}", f"registered {events.get('registration', '?')}, expires "
            f"{events.get('expiration', '?')}, last changed {events.get('last changed', '?')}",
            "status: " + ", ".join(d.get("status", [])),
            "nameservers: " + ", ".join(n.get("ldhName", "") for n in d.get("nameservers", []))]


def check_crtsh(host: str) -> list[str]:
    dom = registrable(host)
    res = _fetch(f"https://crt.sh/?q=%25.{dom}&output=json", 8_000_000, kind="read")
    if res.status != 200:
        return [f"crt.sh: HTTP {res.status}"]
    names = set()
    for row in json.loads(_text(res) or "[]"):
        for n in str(row.get("name_value", "")).split("\n"):
            n = n.strip().lower().lstrip("*.")
            if n.endswith(dom):
                names.add(n)
    return [f"{len(names)} name(s) seen in certificate transparency logs for {dom}:"] + [f"  {n}" for n in sorted(names)[:200]]


def check_wayback(host: str) -> list[str]:
    res = _fetch(f"https://web.archive.org/cdx/search/cdx?url={host}/*&output=json&limit=150&collapse=urlkey"
                 "&fl=original,timestamp,statuscode,mimetype", 3_000_000, kind="read")
    if res.status != 200:
        return [f"Wayback CDX: HTTP {res.status}"]
    rows = json.loads(_text(res) or "[]")[1:]
    if not rows:
        return ["no archived URLs"]
    return [f"{len(rows)} archived URL(s) (first capture shown; old endpoints may still exist):"] + [
        f"  {r[1][:8]} {r[2]} {r[3][:24]:<24} {r[0][:160]}" for r in rows[:150]]


_LINK_RE = re.compile(r"""(?:href|src|action)\s*=\s*["']([^"'#\s>]+)""", re.I)
_FORM_RE = re.compile(r"<form\b[^>]*>", re.I)


def check_crawl(base: str, max_pages: int, found: dict) -> list[str]:
    host = urlsplit(base).hostname
    queue = [base] + [u for u in found.get("sitemap_urls", [])[:20] if urlsplit(u).hostname == host]
    seen, pages, scripts, external, forms, params = set(), [], set(), Counter(), [], Counter()
    deadline = time.monotonic() + CRAWL_BUDGET_S
    while queue and len(pages) < max_pages and time.monotonic() < deadline:
        url = queue.pop(0).split("#")[0]
        if url in seen:
            continue
        seen.add(url)
        try:
            res = _fetch(url, 1_000_000)
        except ToolError as e:
            pages.append(f"  ERR {url[:150]}  ({str(e)[:80]})")
            continue
        ctype = res.content_type.split(";")[0]
        title = ""
        if "html" in ctype:
            text = _text(res)
            m = re.search(r"<title[^>]*>(.*?)</title>", text, re.I | re.S)
            title = unescape(re.sub(r"\s+", " ", m.group(1))).strip()[:80] if m else ""
            for tag in _FORM_RE.findall(text)[:5]:
                action = re.search(r"""action\s*=\s*["']([^"']*)""", tag, re.I)
                method = re.search(r"""method\s*=\s*["']?(\w+)""", tag, re.I)
                forms.append(f"{(method.group(1) if method else 'get').upper()} {urljoin(res.url, action.group(1) if action else '')}"
                             f"  (on {urlsplit(res.url).path})")
            for link in _LINK_RE.findall(text):
                absolute = urljoin(res.url, unescape(link))
                parts = urlsplit(absolute)
                if parts.scheme not in ("http", "https"):
                    continue
                for k, _ in parse_qsl(parts.query):
                    params[k] += 1
                if parts.hostname == host:
                    if parts.path.endswith(".js"):
                        scripts.add(absolute.split("?")[0])
                    elif not re.search(r"\.(png|jpe?g|gif|svg|ico|webp|css|woff2?|ttf|pdf|zip|mp4|mp3)$", parts.path, re.I):
                        queue.append(absolute)
                else:
                    external[parts.hostname] += 1
        pages.append(f"  {res.status} {urlsplit(res.url).path or '/'}{'?' + urlsplit(res.url).query if urlsplit(res.url).query else ''}"
                     f"  [{ctype}]  {title}")
    lines = [f"crawled {len(pages)} page(s) on {host}" + (" (time budget reached)" if time.monotonic() >= deadline else "")]
    lines += pages
    if forms:
        lines += ["forms:"] + [f"  {f}" for f in dict.fromkeys(forms)][:30]
    if params:
        lines.append("query parameters seen: " + ", ".join(f"{k} ({n})" for k, n in params.most_common(30)))
    if scripts:
        lines += [f"scripts ({len(scripts)}):"] + [f"  {s}" for s in sorted(scripts)[:40]]
    if external:
        lines.append("external hosts linked: " + ", ".join(f"{h} ({n})" for h, n in external.most_common(30)))
    return lines


def site_recon(args: dict, ctx: ToolContext) -> str:
    if getattr(ctx, "confirm_phase", False):
        raise ToolError("confirmation phase: the remaining steps are reserved for testing and concluding recorded "
                        "hypotheses; no more reconnaissance in this turn.")
    return _site_recon(args, ctx)


def _site_recon(args: dict, ctx: ToolContext) -> str:
    target = (args.get("target") or "").strip()
    if not target:
        raise ToolError("target is required: a domain (example.com) or URL")
    base = target if "://" in target else f"https://{target}"
    parts = urlsplit(base)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ToolError("target must be a domain or an http(s) URL")
    try:
        check_url(base, RESOLVER)
    except BlockedURLError as e:
        raise ToolError(f"Blocked: {e}")
    host = parts.hostname
    base = f"{parts.scheme}://{parts.netloc}/"
    wanted = [c.strip() for c in (args.get("checks") or "all").split(",") if c.strip()]
    if wanted == ["all"]:
        wanted = list(ALL_CHECKS)
    unknown = [c for c in wanted if c not in ALL_CHECKS]
    if unknown:
        raise ToolError(f"unknown check(s) {unknown}; choose from {', '.join(ALL_CHECKS)} or all")
    max_pages = max(1, min(int(args.get("max_pages") or 30), MAX_CRAWL))
    found: dict = {}
    order = [c for c in ALL_CHECKS if c in wanted]  # robots before sitemap before crawl
    runners = {"headers": lambda: check_headers(base), "robots": lambda: check_robots(base, found),
               "sitemap": lambda: check_sitemap(base, found), "security_txt": lambda: check_security_txt(base),
               "tls": lambda: check_tls(host, parts.port or 443) if parts.scheme == "https" else ["(http target: no TLS)"],
               "dns": lambda: check_dns(host), "rdap": lambda: check_rdap(host), "crtsh": lambda: check_crtsh(host),
               "wayback": lambda: check_wayback(host), "crawl": lambda: check_crawl(base, max_pages, found)}
    deadline = time.monotonic() + TOTAL_BUDGET_S
    sections = [f"Site recon: {host}"]
    for name in order:
        if time.monotonic() > deadline:
            sections += ["", f"=== {name} ===", "skipped: the overall time budget was used up"]
            continue
        try:
            body = runners[name]()
        except ToolError as e:
            body = [f"failed: {e}"]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            body = [f"failed to parse the response: {type(e).__name__}: {e}"]
        sections += ["", f"=== {name} ==="] + body
    sections += ["", "Next: browser_open interesting pages; fetch_url the sitemap or archived URLs; browser_search_code "
                 "for endpoints in the scripts listed."]
    return wrap_untrusted(base, "site_recon", truncate_middle("\n".join(sections), 40_000))


RECON_TOOL = Tool(
    "site_recon", "Research a whole site (no browser needed): response headers, robots.txt, sitemap, security.txt and "
    "OpenID config, TLS certificate, DNS records, domain registration (RDAP), subdomains from certificate logs "
    "(crt.sh), archived URLs (Wayback Machine), and a bounded same-site crawl (pages, forms, query parameters, "
    "scripts, external hosts). checks = comma list or 'all' (default). Note: dns, rdap, crtsh and wayback ask "
    "third-party services (Google DNS, rdap.org, crt.sh, archive.org) about the domain.",
    {"type": "object", "properties": {
        "target": {"type": "string", "description": "Domain or URL, e.g. example.com"},
        "checks": {"type": "string", "description": f"Comma-separated: {', '.join(ALL_CHECKS)} (default all)"},
        "max_pages": {"type": "integer", "description": f"Crawl limit (default 30, max {MAX_CRAWL})"}},
     "required": ["target"]},
    site_recon, returns_web_content=True)
