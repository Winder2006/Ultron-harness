"""web_search (Brave Search API) and fetch_url (SSRF-guarded plain HTTP fetch)."""
from __future__ import annotations

import re
import socket
import time
from dataclasses import dataclass, field
from html import unescape
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

from .. import scope
from ..netguard import BlockedURLError, Resolver, check_url
from .base import Tool, ToolContext, ToolError, truncate_middle, wrap_untrusted

BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"
USER_AGENT = "Mozilla/5.0 (compatible; agent-harness/0.1)"
FETCH_TIMEOUT = 15.0
FETCH_MAX_BYTES = 2_000_000
MAX_REDIRECTS = 5
TEXT_TYPES = ("text/", "application/json", "application/xml", "application/xhtml+xml", "application/rss+xml",
              "application/atom+xml", "application/javascript")


@dataclass
class FetchResult:
    url: str
    status: int
    content_type: str
    body: bytes
    truncated: bool
    redirects: list[str] = field(default_factory=list)
    encoding: str | None = None
    headers: dict = field(default_factory=dict)
    set_cookies: list = field(default_factory=list)


def _new_client() -> httpx.Client:
    # trust_env=False: ignore proxy env vars; redirects are followed manually so every hop is re-checked.
    return httpx.Client(timeout=httpx.Timeout(FETCH_TIMEOUT), follow_redirects=False, trust_env=False)


def fetch_raw(url: str, *, resolver: Resolver = socket.getaddrinfo, client: httpx.Client | None = None,
              max_bytes: int = FETCH_MAX_BYTES, timeout: float = FETCH_TIMEOUT, scope_kind: str = "read") -> FetchResult:
    """GET a URL. Each hop: resolve DNS, require all addresses public, then connect to that exact vetted IP
    (Host header and TLS SNI/certificate check still use the real hostname), so DNS can't be swapped between
    the check and the connection. With an assessment scope active, every hop must also be in scope for
    `scope_kind` (and spends one request of its budget)."""
    deadline = time.monotonic() + timeout
    own_client = client is None
    client = client or _new_client()
    redirects: list[str] = []
    current = url
    try:
        for _ in range(MAX_REDIRECTS + 1):
            if time.monotonic() > deadline:
                raise ToolError(f"timed out after {timeout:.0f}s")
            try:
                scope.enforce(current, scope_kind)
                chk = check_url(current, resolver)
            except (BlockedURLError, scope.ScopeError) as e:
                raise ToolError(f"Blocked: {e}" + (f" (reached via redirect from {url})" if redirects else ""))
            parts = urlsplit(chk.url)
            default_port = 443 if chk.scheme == "https" else 80
            ip_host = f"[{chk.ip}]" if ":" in chk.ip else chk.ip
            netloc = ip_host if chk.port == default_port else f"{ip_host}:{chk.port}"
            target = urlunsplit((chk.scheme, netloc, parts.path or "/", parts.query, ""))
            host_header = chk.host if chk.port == default_port else f"{chk.host}:{chk.port}"
            request = client.build_request(
                "GET", target,
                headers={"Host": host_header, "User-Agent": USER_AGENT,
                         "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5"},
                extensions={"sni_hostname": chk.host} if chk.scheme == "https" else {},
            )
            try:
                response = client.send(request, stream=True)
            except httpx.TimeoutException:
                raise ToolError(f"timed out connecting to {chk.host}")
            except httpx.HTTPError as e:
                raise ToolError(f"request to {chk.host} failed: {type(e).__name__}: {e}")
            try:
                if response.status_code in (301, 302, 303, 307, 308) and response.headers.get("location"):
                    current = urljoin(chk.url, response.headers["location"])
                    redirects.append(current)
                    continue
                chunks: list[bytes] = []
                total = 0
                truncated = False
                for chunk in response.iter_bytes():
                    if time.monotonic() > deadline:
                        raise ToolError(f"timed out after {timeout:.0f}s while reading the response")
                    if total + len(chunk) > max_bytes:
                        chunks.append(chunk[: max_bytes - total])
                        total = max_bytes
                        truncated = True
                        break
                    chunks.append(chunk)
                    total += len(chunk)
                return FetchResult(url=chk.url, status=response.status_code,
                                   content_type=response.headers.get("content-type", ""), body=b"".join(chunks),
                                   truncated=truncated, redirects=redirects, encoding=response.charset_encoding,
                                   headers={k.lower(): v for k, v in response.headers.items()})
            finally:
                response.close()
        raise ToolError(f"too many redirects (more than {MAX_REDIRECTS})")
    finally:
        if own_client:
            client.close()


def html_to_text(html: str, url: str) -> tuple[str, str]:
    """Return (title, readable text). Prefers trafilatura's main-content extraction; falls back to all text."""
    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    title = unescape(re.sub(r"\s+", " ", m.group(1))).strip() if m else ""
    text = ""
    try:
        import trafilatura
        text = trafilatura.extract(html, url=url, output_format="markdown", include_links=True,
                                   include_tables=True, favor_recall=True) or ""
    except Exception:
        text = ""
    if not text.strip():
        try:
            import lxml.html
            doc = lxml.html.fromstring(html)
            for bad in doc.xpath("//script|//style|//noscript"):
                bad.drop_tree()
            text = re.sub(r"\n\s*\n+", "\n\n", doc.text_content())
        except Exception:
            text = re.sub(r"<[^>]+>", " ", html)
    return title, text.strip()


def fetch_url(args: dict, ctx: ToolContext) -> str:
    result = fetch_raw(args["url"])
    ctype = result.content_type.split(";")[0].strip().lower()
    meta = [f"HTTP {result.status}", ctype or "unknown type", f"{len(result.body)} bytes"]
    if result.truncated:
        meta.append(f"body cut at {FETCH_MAX_BYTES} bytes")
    if result.redirects:
        meta.append(f"redirected {len(result.redirects)}x")
    header = " | ".join(meta)
    if ctype and not any(ctype.startswith(t) for t in TEXT_TYPES):
        return wrap_untrusted(result.url, "fetch_url", f"{header}\nNon-text content; not shown.")
    text = result.body.decode(result.encoding or "utf-8", errors="replace")
    title = ""
    if "html" in ctype or (not ctype and "<html" in text[:2000].lower()):
        title, text = html_to_text(text, result.url)
    budget = ctx.cfg.fetch_char_budget
    if len(text) > budget:
        text = text[:budget] + f"\n... [truncated to ~{ctx.cfg.fetch_token_budget} tokens of {len(text)} characters]"
    body = header + (f"\nTitle: {title}" if title else "") + f"\nFinal URL: {result.url}\n\n{text}"
    return wrap_untrusted(result.url, "fetch_url", body)


def web_search(args: dict, ctx: ToolContext) -> str:
    query = args["query"].strip()
    if not query:
        raise ToolError("query is empty")
    if not scope.allows_web_search():
        raise ToolError("web_search is turned off by the assessment scope (set by the user). Ask them if you need it.")
    count = max(1, min(int(args.get("count", 5)), 10))
    try:
        r = httpx.get(BRAVE_URL, params={"q": query, "count": count},
                      headers={"X-Subscription-Token": ctx.cfg.brave_api_key, "Accept": "application/json"},
                      timeout=FETCH_TIMEOUT, trust_env=False)
    except httpx.HTTPError as e:
        raise ToolError(f"Brave Search request failed: {type(e).__name__}")
    if r.status_code in (401, 403):
        raise ToolError(f"Brave Search rejected the API key (HTTP {r.status_code}). Check BRAVE_API_KEY in .env.")
    if r.status_code == 429:
        raise ToolError("Brave Search rate limit reached (HTTP 429). Wait and try again.")
    if r.status_code != 200:
        raise ToolError(f"Brave Search returned HTTP {r.status_code}")
    try:
        results = (r.json().get("web") or {}).get("results") or []
    except ValueError:
        raise ToolError("Brave Search returned invalid JSON")
    lines = []
    for i, item in enumerate(results[:count], 1):
        title = unescape(re.sub(r"<[^>]+>", "", item.get("title", ""))).strip()
        snippet = unescape(re.sub(r"<[^>]+>", "", item.get("description", ""))).strip()
        lines.append(f"{i}. {title}\n   {item.get('url', '')}\n   {truncate_middle(snippet, 300)}")
    return wrap_untrusted(f"Brave search: {query}", "web_search", "\n".join(lines) or "No results.")


SEARCH_TOOL = Tool(
    "web_search", "Search the web with Brave Search. Returns the top results (title, URL, snippet).",
    {"type": "object", "properties": {"query": {"type": "string", "description": "Search query"},
                                      "count": {"type": "integer", "description": "Number of results, 1-10 (default 5)"}},
     "required": ["query"]}, web_search, returns_web_content=True)

FETCH_TOOL = Tool(
    "fetch_url", "Fetch a web page over plain HTTP(S) and return its readable text. Fast; does not run JavaScript. "
    "Use browse instead for JavaScript-heavy pages or to see network requests.",
    {"type": "object", "properties": {"url": {"type": "string", "description": "http:// or https:// URL"}},
     "required": ["url"]}, fetch_url, returns_web_content=True)


def send_request(method: str, url: str, headers: dict | None = None, body: str | bytes | None = None, *,
                 resolver: Resolver = socket.getaddrinfo, client: httpx.Client | None = None,
                 max_bytes: int = FETCH_MAX_BYTES, timeout: float = FETCH_TIMEOUT,
                 scope_kind: str = "agent", harness_credential: bool = False) -> FetchResult:
    """One request, any method, exactly as given (redirects are returned, not followed: for testing, a 302 to the
    login page IS the result). Same checks as fetch_raw: scope (spends one request), address guard, connection to
    the vetted IP with the real Host header and SNI."""
    try:
        if not harness_credential:  # (only the harness's own registration passes this)
            scope.enforce_credential(method, url)  # logins are their own policy class (not just another request)
        scope.enforce(url, scope_kind)
        chk = check_url(url, resolver)
    except (BlockedURLError, scope.ScopeError) as e:
        raise ToolError(f"Blocked: {e}")
    parts = urlsplit(chk.url)
    default_port = 443 if chk.scheme == "https" else 80
    ip_host = f"[{chk.ip}]" if ":" in chk.ip else chk.ip
    netloc = ip_host if chk.port == default_port else f"{ip_host}:{chk.port}"
    target = urlunsplit((chk.scheme, netloc, parts.path or "/", parts.query, ""))
    sent = {k: v for k, v in (headers or {}).items() if k.lower() not in ("host", "content-length")}
    sent["Host"] = chk.host if chk.port == default_port else f"{chk.host}:{chk.port}"
    sent.setdefault("User-Agent", USER_AGENT)
    own_client = client is None
    client = client or _new_client()
    started = time.monotonic()
    try:
        request = client.build_request(method.upper(), target, headers=sent, content=body,
                                       extensions={"sni_hostname": chk.host} if chk.scheme == "https" else {})
        try:
            response = client.send(request, stream=True)
        except httpx.TimeoutException:
            raise ToolError(f"timed out connecting to {chk.host}")
        except httpx.HTTPError as e:
            raise ToolError(f"request to {chk.host} failed: {type(e).__name__}: {e}")
        try:
            chunks, total, truncated = [], 0, False
            for chunk in response.iter_bytes():
                if time.monotonic() - started > timeout:
                    raise ToolError(f"timed out after {timeout:.0f}s while reading the response")
                if total + len(chunk) > max_bytes:
                    chunks.append(chunk[: max_bytes - total])
                    truncated = True
                    break
                chunks.append(chunk)
                total += len(chunk)
            return FetchResult(url=chk.url, status=response.status_code,
                               content_type=response.headers.get("content-type", ""), body=b"".join(chunks),
                               truncated=truncated, encoding=response.charset_encoding,
                               headers={k.lower(): v for k, v in response.headers.items()},
                               set_cookies=list(response.headers.get_list("set-cookie")))
        finally:
            response.close()
    finally:
        if own_client:
            client.close()
