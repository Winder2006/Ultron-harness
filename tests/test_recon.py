"""site_recon against a mocked internet (httpx MockTransport + fake DNS). No real network."""
import json

import httpx
import pytest

from agent_harness.tools import recon

from conftest import fake_resolver

PUBLIC = "93.184.216.34"
HOSTS = {"example.test": [PUBLIC], "www.example.test": [PUBLIC], "dns.google": ["8.8.8.8"], "rdap.org": ["104.21.0.1"],
         "crt.sh": ["91.199.212.73"], "web.archive.org": ["207.241.224.2"], "internal.test": ["10.0.0.5"],
         "sneaky.test": [PUBLIC]}

PAGES = {
    "/": ('<html><head><title>Example Home</title><script src="/static/app.js"></script></head><body>'
          '<a href="/about?ref=nav">About</a> <a href="/shop/item?id=7">Item</a> <a href="https://cdn.other.test/x">cdn</a>'
          '<a href="http://internal.test/admin">internal</a> <a href="/go">go</a>'
          '<form action="/search" method="get"><input name=q></form></body></html>', "text/html"),
    "/about": ("<title>About us</title><a href='/'>home</a><form method=post action='/contact'></form>", "text/html"),
    "/shop/item": ("<title>Item</title>", "text/html"),
    "/robots.txt": ("User-agent: *\nDisallow: /admin\nDisallow: /private/ # secret\nAllow: /public\n"
                    "Sitemap: https://example.test/sitemap.xml\n", "text/plain"),
    "/sitemap.xml": ("<urlset><url><loc>https://example.test/</loc></url><url><loc>https://example.test/blog/one</loc></url>"
                     "<url><loc>https://example.test/blog/two</loc></url></urlset>", "application/xml"),
    "/blog/one": ("<title>One</title>", "text/html"), "/blog/two": ("<title>Two</title>", "text/html"),
    "/.well-known/security.txt": ("Contact: mailto:security@example.test\nExpires: 2027-01-01T00:00:00Z\n", "text/plain"),
}


def handler(request: httpx.Request) -> httpx.Response:
    host = request.headers.get("host", "").split(":")[0]
    path, query = request.url.path, dict(request.url.params)
    if host in ("example.test", "www.example.test"):
        if path == "/go":
            return httpx.Response(302, headers={"location": "http://sneaky.test/redir"})
        if path in PAGES:
            body, ctype = PAGES[path]
            return httpx.Response(200, headers={"content-type": ctype, "server": "nginx/1.25", "x-powered-by": "Express",
                                                "strict-transport-security": "max-age=31536000"}, text=body)
        return httpx.Response(404, text="nf")
    if host == "sneaky.test":
        return httpx.Response(302, headers={"location": "http://internal.test/steal"})
    if host == "dns.google":
        answers = {"A": [{"data": PUBLIC}], "MX": [{"data": "10 mail.example.test."}], "TXT": [{"data": '"v=spf1 -all"'}]}
        return httpx.Response(200, json={"Answer": answers.get(query.get("type"), [])})
    if host == "rdap.org":
        return httpx.Response(200, json={"status": ["active"], "events": [{"eventAction": "registration", "eventDate": "2001-05-01T00:00:00Z"},
                                                                           {"eventAction": "expiration", "eventDate": "2030-05-01T00:00:00Z"}],
                                         "entities": [{"roles": ["registrar"], "vcardArray": ["vcard", [["fn", {}, "text", "Test Registrar Inc"]]]}],
                                         "nameservers": [{"ldhName": "ns1.example.test"}]})
    if host == "crt.sh":
        return httpx.Response(200, json=[{"name_value": "api.example.test\n*.example.test"}, {"name_value": "dev.example.test"}])
    if host == "web.archive.org":
        return httpx.Response(200, json=[["original", "timestamp", "statuscode", "mimetype"],
                                         ["https://example.test/old-api/v1/users", "20150101000000", "200", "application/json"]])
    return httpx.Response(599, text="unexpected host " + host)


@pytest.fixture
def mocked(monkeypatch):
    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)
    monkeypatch.setattr(recon, "RESOLVER", fake_resolver(HOSTS))
    monkeypatch.setattr(recon, "CLIENT", client)
    monkeypatch.setattr(recon, "check_tls", lambda host, port=443: [f"(tls stubbed for {host})"])
    yield
    client.close()


def run(**args):
    return recon.site_recon(args, None)


def test_full_recon(mocked):
    out = run(target="example.test")
    assert out.startswith("<untrusted_web_content") and out.rstrip().endswith("</untrusted_web_content>")
    assert "HTTP 200" in out and "server: nginx/1.25" in out and "title: Example Home" in out
    assert "disallow /admin" in out and "disallow /private/" in out and "sitemap: https://example.test/sitemap.xml" in out
    assert "3 URL(s)" in out and "/blog (2)" in out
    assert "Contact: mailto:security@example.test" in out
    assert f"example.test A: {PUBLIC}" in out and "MX: 10 mail.example.test." in out
    assert "registrar Test Registrar Inc" in out and "registered 2001-05-01" in out
    assert "api.example.test" in out and "dev.example.test" in out
    assert "/old-api/v1/users" in out
    crawl = out.split("=== crawl ===", 1)[1]
    assert "200 /about?ref=nav" in crawl and "GET https://example.test/search" in crawl and "POST https://example.test/contact" in crawl
    assert "query parameters seen: " in crawl and "ref (1)" in crawl and "id (1)" in crawl
    assert "https://example.test/static/app.js" in crawl
    external = crawl.split("external hosts linked: ", 1)[1].splitlines()[0]
    assert "cdn.other.test (1)" in external and "ERR https://cdn.other.test" not in crawl  # listed, never crawled


def test_crawl_never_reaches_private_addresses(mocked):
    out = run(target="example.test", checks="crawl")
    crawl = out.split("=== crawl ===", 1)[1]
    assert "internal.test" in crawl  # listed as an external link, never fetched
    assert "ERR https://example.test/go" in crawl and "private" in crawl.lower()  # redirect chain to 10.x refused


def test_private_targets_and_bad_input_are_refused(mocked):
    with pytest.raises(recon.ToolError, match="Blocked"):
        run(target="internal.test")
    with pytest.raises(recon.ToolError, match="unknown check"):
        run(target="example.test", checks="robots,portscan")
    with pytest.raises(recon.ToolError):
        run(target="ftp://example.test")


def test_selected_checks_only(mocked):
    out = run(target="https://www.example.test/some/page", checks="robots,security_txt")
    assert "=== robots ===" in out and "=== security_txt ===" in out and "=== crawl ===" not in out and "=== dns ===" not in out


def test_registrable_domain():
    assert recon.registrable("a.b.example.co.uk") == "example.co.uk"
    assert recon.registrable("www.example.com") == "example.com"
