"""The browser's egress proxy (agent_harness/egress.py), driven with raw sockets: no browser, no internet.

Each test runs a local upstream server and points the proxy's `vet` at it, so what the proxy forwards, refuses and
connects to can be checked directly."""
import base64
import socket
import threading
import time

import pytest

from agent_harness.egress import EgressProxy, _ResponseHead


class Upstream:
    """A TCP server that records each connection's request bytes and answers with a scripted handler."""

    def __init__(self, handler):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.port = self.sock.getsockname()[1]
        self.accepted = 0
        self.requests: list[bytes] = []
        self.handler = handler
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            self.accepted += 1
            threading.Thread(target=self._one, args=(c,), daemon=True).start()

    def _one(self, c):
        c.settimeout(5)
        try:
            data = b""
            while b"\r\n\r\n" not in data:
                more = c.recv(65536)
                if not more:
                    break
                data += more
            self.requests.append(data)
            self.handler(c, data)
        except OSError:
            pass
        finally:
            c.close()

    def close(self):
        self.sock.close()


def ok_handler(c, data):
    c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nConnection: keep-alive\r\nContent-Length: 5\r\n\r\nhello")


def make_proxy(allow=lambda url: True, ip="127.0.0.1", **kw):
    blocked, vetted = [], []

    def vet(url, tunnel=False):
        vetted.append(url)
        return (True, "", ip) if allow(url) else (False, "test: internal", None)

    proxy = EgressProxy(vet, lambda target, why: blocked.append((target, why)), **kw)
    proxy.start()
    return proxy, blocked, vetted


def auth(proxy):
    return "Basic " + base64.b64encode(f"{proxy.username}:{proxy.password}".encode()).decode()


def talk(proxy, raw: bytes, read_until_close=True, timeout=5) -> bytes:
    c = socket.create_connection(("127.0.0.1", proxy.port), timeout=timeout)
    c.sendall(raw)
    out = b""
    try:
        while True:
            d = c.recv(65536)
            if not d:
                break
            out += d
            if not read_until_close and b"\r\n\r\n" in out:
                break
    except socket.timeout:
        pass
    c.close()
    return out


@pytest.fixture
def upstream():
    u = Upstream(ok_handler)
    yield u
    u.close()


def test_requests_without_the_session_credentials_get_407_and_are_never_checked_or_forwarded(upstream):
    proxy, blocked, vetted = make_proxy()
    try:
        for creds in ("", "Proxy-Authorization: Basic dWx0cm9uOndyb25n\r\n"):
            out = talk(proxy, f"GET http://site.test:{upstream.port}/ HTTP/1.1\r\nHost: site.test\r\n{creds}\r\n".encode())
            assert out.startswith(b"HTTP/1.1 407")
            out = talk(proxy, f"CONNECT site.test:{upstream.port} HTTP/1.1\r\n{creds}\r\n".encode())
            assert out.startswith(b"HTTP/1.1 407")
        assert vetted == [] and upstream.accepted == 0
    finally:
        proxy.close()


def test_blocked_tunnel_destination_is_refused_and_nothing_connects(upstream):
    proxy, blocked, vetted = make_proxy(allow=lambda url: False)
    try:
        out = talk(proxy, f"CONNECT internal.test:{upstream.port} HTTP/1.1\r\nProxy-Authorization: {auth(proxy)}\r\n\r\n".encode())
        assert out.startswith(b"HTTP/1.1 403")
        assert vetted == [f"https://internal.test:{upstream.port}/"]
        assert blocked and blocked[0][0] == f"internal.test:{upstream.port} (tunnel)" and "internal" in blocked[0][1]
        time.sleep(0.2)
        assert upstream.accepted == 0
    finally:
        proxy.close()


def test_blocked_plain_http_request_gets_no_fake_response(upstream):
    proxy, blocked, _ = make_proxy(allow=lambda url: False)
    try:
        out = talk(proxy, f"GET http://internal.test:{upstream.port}/x HTTP/1.1\r\nHost: internal.test\r\n"
                          f"Proxy-Authorization: {auth(proxy)}\r\n\r\n".encode())
        assert out == b""  # the browser sees a failed request, not a response that looks like the site's
        assert blocked[0][0] == f"http://internal.test:{upstream.port}/x"
        assert upstream.accepted == 0
    finally:
        proxy.close()


def test_a_failing_check_refuses(upstream):
    def vet(url, tunnel=False):
        raise RuntimeError("boom")

    blocked = []
    proxy = EgressProxy(vet, lambda t, w: blocked.append(w))
    proxy.start()
    try:
        out = talk(proxy, f"CONNECT site.test:{upstream.port} HTTP/1.1\r\nProxy-Authorization: {auth(proxy)}\r\n\r\n".encode())
        assert out.startswith(b"HTTP/1.1 403") and upstream.accepted == 0 and "check failed" in blocked[0]
    finally:
        proxy.close()


def test_tunnel_connects_to_the_vetted_address_not_the_name(upstream):
    # "rebind.invalid" can't resolve: if the proxy looked the name up again (DNS rebinding window) this would fail.
    proxy, _, vetted = make_proxy(ip="127.0.0.1")
    try:
        c = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
        c.sendall(f"CONNECT rebind.invalid:{upstream.port} HTTP/1.1\r\nProxy-Authorization: {auth(proxy)}\r\n\r\n".encode())
        assert c.recv(4096).startswith(b"HTTP/1.1 200")
        c.sendall(b"GET / HTTP/1.1\r\nHost: rebind.invalid\r\n\r\n")
        got = b""
        while b"hello" not in got:
            d = c.recv(4096)
            if not d:
                break
            got += d
        c.close()
        assert b"hello" in got and upstream.accepted == 1
    finally:
        proxy.close()


def test_plain_http_is_rewritten_to_origin_form_without_proxy_credentials(upstream):
    proxy, _, vetted = make_proxy()
    try:
        out = talk(proxy, f"GET http://site.test:{upstream.port}/a/b?q=1 HTTP/1.1\r\nHost: site.test:{upstream.port}\r\n"
                          f"Proxy-Authorization: {auth(proxy)}\r\nProxy-Connection: keep-alive\r\nX-Keep: 1\r\n\r\n".encode())
        sent = upstream.requests[0].decode()
        assert sent.startswith("GET /a/b?q=1 HTTP/1.1\r\n")
        assert "proxy-" not in sent.lower() and proxy.password not in sent
        assert "X-Keep: 1" in sent and "Connection: close" in sent
        head = out.split(b"\r\n\r\n", 1)[0].decode()
        assert out.startswith(b"HTTP/1.1 200") and out.endswith(b"hello")
        assert "Connection: close" in head and "keep-alive" not in head  # the browser won't reuse this connection
        assert vetted == [f"http://site.test:{upstream.port}/a/b?q=1"]
    finally:
        proxy.close()


def test_responses_stream_through_without_waiting_for_the_end():
    release = threading.Event()

    def slow(c, data):
        c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: first\n\n")
        release.wait(10)  # the stream stays open until the test has seen the first event
        c.sendall(b"data: second\n\n")

    up = Upstream(slow)
    proxy, _, _ = make_proxy()
    try:
        for tunnel in (False, True):
            c = socket.create_connection(("127.0.0.1", proxy.port), timeout=3)
            if tunnel:
                release.clear()
                c.sendall(f"CONNECT s.test:{up.port} HTTP/1.1\r\nProxy-Authorization: {auth(proxy)}\r\n\r\n".encode())
                assert c.recv(4096).startswith(b"HTTP/1.1 200")
                c.sendall(b"GET /sse HTTP/1.1\r\nHost: s.test\r\n\r\n")
            else:
                c.sendall(f"GET http://s.test:{up.port}/sse HTTP/1.1\r\nHost: s.test\r\n"
                          f"Proxy-Authorization: {auth(proxy)}\r\n\r\n".encode())
            got = b""
            while b"data: first" not in got:
                d = c.recv(4096)  # times out (3s) if the proxy holds the response back
                assert d, "closed before the first event"
                got += d
            release.set()
            while b"data: second" not in got:
                got += c.recv(4096)
            c.close()
    finally:
        release.set()
        proxy.close()
        up.close()


def test_close_ends_open_tunnels():
    hold = threading.Event()
    up = Upstream(lambda c, d: hold.wait(10))
    proxy, _, _ = make_proxy()
    try:
        c = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
        c.sendall(f"CONNECT s.test:{up.port} HTTP/1.1\r\nProxy-Authorization: {auth(proxy)}\r\n\r\n".encode())
        assert c.recv(4096).startswith(b"HTTP/1.1 200")
        c.sendall(b"GET / HTTP/1.1\r\n\r\n")
        for _ in range(100):  # wait until the tunnel is idle (request delivered, upstream holding the response)
            if up.requests:
                break
            time.sleep(0.02)
        assert up.requests
        proxy.close()
        assert c.recv(4096) == b""  # the tunnel was torn down (a timeout here means it was left open)
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", proxy.port), timeout=2)
    finally:
        hold.set()
        up.close()


def test_connection_limit():
    hold = threading.Event()
    up = Upstream(lambda c, d: hold.wait(10))
    proxy, _, _ = make_proxy(max_connections=2)
    conns = []
    try:
        for _ in range(2):
            c = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
            c.sendall(f"CONNECT s.test:{up.port} HTTP/1.1\r\nProxy-Authorization: {auth(proxy)}\r\n\r\n".encode())
            assert c.recv(4096).startswith(b"HTTP/1.1 200")
            conns.append(c)
        out = talk(proxy, f"CONNECT s.test:{up.port} HTTP/1.1\r\nProxy-Authorization: {auth(proxy)}\r\n\r\n".encode())
        assert out.startswith(b"HTTP/1.1 503")
    finally:
        hold.set()
        for c in conns:
            c.close()
        proxy.close()
        up.close()


def test_response_head_rewrite_handles_interim_responses():
    h = _ResponseHead()
    out = h.feed(b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nConnection: keep-alive\r\nKeep-Alive: timeout=5\r\n")
    assert out == b"HTTP/1.1 100 Continue\r\n\r\n"  # the final head isn't complete yet
    out = h.feed(b"Content-Length: 2\r\n\r\nok")
    assert out == b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
    assert h.feed(b"more") == b"more"  # body bytes after the head pass through untouched
    ws = _ResponseHead()
    assert ws.feed(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n\r\n\x81\x02hi") == \
        b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n\r\n\x81\x02hi"


# ---- the browser session's check (BrowserSession._vet) -----------------------------------------------------------

def test_session_check_requires_both_the_guard_and_a_fresh_public_resolution(monkeypatch):
    from types import SimpleNamespace as NS
    from agent_harness.netguard import BlockedURLError, CheckedURL
    from agent_harness.tools import browser as B
    s = B.BrowserSession(NS())
    resolved = {"site.test": "203.0.113.7"}

    def fake_check(url, resolver=None):
        host = url.split("/")[2].rsplit(":", 1)[0]
        if host not in resolved:
            raise BlockedURLError(f"{host} resolves to a private address")
        return CheckedURL(url=url, scheme="https", host=host, port=443, ip=resolved[host])

    monkeypatch.setattr(B, "check_url", fake_check)
    s.guard.allowed = lambda url: (True, "")
    # The proxy gets the vetted address to connect to, never the name (which could re-resolve elsewhere).
    assert s._vet("https://site.test:443/") == (True, "", "203.0.113.7")
    assert s._vet("https://internal.test:443/")[:2] == (False, "internal.test resolves to a private address")
    # The session guard has the last word even when the address is public (e.g. a scope rule).
    s.guard.allowed = lambda url: (False, "outside the session's rules")
    assert s._vet("https://site.test:443/") == (False, "outside the session's rules", None)


def test_a_failing_request_policy_refuses(upstream):
    def broken(method, url):
        raise RuntimeError("bug")

    blocked = []
    proxy = EgressProxy(lambda url, tunnel=False: (True, "", "127.0.0.1"), lambda t, w: blocked.append(w),
                        check_request=broken)
    proxy.start()
    try:
        out = talk(proxy, f"POST http://site.test:{upstream.port}/x HTTP/1.1\r\nHost: site.test\r\n"
                          f"Proxy-Authorization: {auth(proxy)}\r\nContent-Length: 0\r\n\r\n".encode())
        assert out == b"" and upstream.accepted == 0 and "policy check failed" in blocked[0]
    finally:
        proxy.close()
