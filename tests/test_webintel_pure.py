"""Web-intelligence helpers that don't need a browser."""
import json

import pytest

from agent_harness.tools.webintel import (api_map, beautify, build_har, classify, normalize_path, parse_csp,
                                          safe_parts, security_findings, sourcemap_url)


def ex(i, url, method="GET", status=200, type_="fetch", ctype="application/json", body=b"", post=None,
       req_headers=None, headers=None):
    headers = headers or [("content-type", ctype)]
    return {"id": i, "method": method, "url": url, "request_url": url, "type": type_, "req_headers": req_headers or {},
            "post_data": post, "status": status, "resp_headers": {k.lower(): v for k, v in headers},
            "resp_header_list": headers, "content_type": ctype, "size": len(body), "body": body, "time": 0, "main": False}


@pytest.mark.parametrize("path,expected", [
    ("/api/users/123/posts", "/api/users/{n}/posts"),
    ("/v1/orders/550e8400-e29b-41d4-a716-446655440000", "/v1/orders/{uuid}"),
    ("/files/0123456789abcdef0123", "/files/{hex}"),
    ("/s/AbCdEfGhIjKlMnOpQrStUvWx", "/s/{token}"),
    ("/", "/"),
])
def test_normalize_path(path, expected):
    assert normalize_path(path) == expected


@pytest.mark.parametrize("raw", ["webpack:///../../../etc/passwd", "/abs/olute/x.js", "..\\..\\win\\x.js",
                                 "file:///home/agent/.pi/agent/auth.json", "a/./b/../../c", "~/.ssh/id_rsa",
                                 "https://evil.test/../../x", ".hidden/.env"])
def test_safe_parts_never_escapes(raw):
    parts = safe_parts(raw)
    assert parts and all(p not in ("", ".", "..") and "/" not in p and "\\" not in p and not p.startswith(".")
                         for p in parts)


def test_safe_parts_keeps_useful_structure():
    assert safe_parts("webpack://my-app/./src/components/Button.tsx") == ["my-app", "src", "components", "Button.tsx"]


def test_api_map_groups_and_describes():
    exchanges = [
        ex(0, "https://shop.test/api/items/1?expand=full", body=b'{"id":1,"name":"a","price":3}'),
        ex(1, "https://shop.test/api/items/2?expand=full&lang=en", body=b'{"id":2,"name":"b","price":4}'),
        ex(2, "https://shop.test/api/login", method="POST", post='{"user":"x","password":"y"}',
           req_headers={"content-type": "application/json"}, status=401, body=b'{"error":"bad"}'),
        ex(3, "https://shop.test/app.js", type_="script", ctype="application/javascript"),
    ]
    out = api_map(exchanges)
    assert "2 endpoint(s)" in out
    assert "GET    /api/items/{n}  x2  status 200  query: expand, lang" in out
    assert "{id, name, price}" in out
    assert "POST   /api/login  x1  status 401  body: password, user" in out
    assert "app.js" not in out


def test_har_is_valid_structure():
    har = build_har([ex(0, "https://a.test/x?q=1", body=b'{"a":1}'), ex(1, "https://a.test/img", body=b"\xff\xd8\xff")],
                    "https://a.test/", "Title")
    entries = har["log"]["entries"]
    assert har["log"]["version"] == "1.2" and len(entries) == 2
    assert entries[0]["request"]["queryString"] == [{"name": "q", "value": "1"}]
    assert entries[0]["response"]["content"]["text"] == '{"a":1}'
    assert entries[1]["response"]["content"]["encoding"] == "base64"
    json.dumps(har)


def test_csp_and_security_findings():
    csp = "default-src 'self'; script-src 'self' 'unsafe-inline' *; img-src *"
    assert parse_csp(csp)["script-src"] == ["'self'", "'unsafe-inline'", "*"]
    main = ex(0, "https://s.test/", type_="document", ctype="text/html", headers=[
        ("content-type", "text/html"), ("content-security-policy", csp), ("server", "nginx/1.25"),
        ("set-cookie", "sid=abc; Path=/"), ("set-cookie", "pref=1; Secure; HttpOnly; SameSite=Lax")])
    mixed = ex(1, "http://cdn.test/lib.js", type_="script")
    out = "\n".join(security_findings(main, [main, mixed]))
    assert "✓ content-security-policy" in out and "✗ strict-transport-security" in out
    assert "script-src allows 'unsafe-inline'" in out and "no object-src" in out
    assert "sid (from s.test): missing secure, httponly, samesite" in out
    assert "pref (from s.test): Secure, HttpOnly, SameSite set" in out
    assert "Mixed content (http:// on an https page): 1" in out and "server: nginx/1.25" in out


def test_sourcemap_detection():
    js = ex(0, "https://a.test/static/app.min.js", type_="script", ctype="application/javascript",
            body=b"var a=1;\n//# sourceMappingURL=app.min.js.map\n")
    assert sourcemap_url(js) == "https://a.test/static/app.min.js.map"
    css = ex(1, "https://a.test/s.css", type_="stylesheet", ctype="text/css", body=b"a{}/*# sourceMappingURL=s.css.map */")
    assert sourcemap_url(css) == "https://a.test/s.css.map"
    hdr = ex(2, "https://a.test/b.js", headers=[("content-type", "text/javascript"), ("SourceMap", "/maps/b.map")])
    assert sourcemap_url(hdr) == "https://a.test/maps/b.map"
    assert sourcemap_url(ex(3, "https://a.test/c.js", body=b"var c;")) is None


def test_classify_and_css_beautify():
    assert classify("application/javascript; charset=utf-8", "x") == "js"
    assert classify("", "https://a.test/x.css") == "css"
    assert classify("image/png", "x") == "binary"
    assert beautify("a{color:red;margin:0}b{x:y}", "css") == "a {\n  color:red;\n  margin:0\n}\nb {\n  x:y\n}"
