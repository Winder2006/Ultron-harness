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


# ---- exactly one request per connection: no smuggling past the per-request policy --------------------------------
# The policy (scope, budgets, credential rules) sees the first request head on a connection. Nothing else may reach
# the site on that connection: not a request pipelined after it, not one hidden in its body by stripping framing
# headers, not one sent after an h2c upgrade.

def recorder(received: list, reply: bytes = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok", first: bool = False):
    """Upstream handler: record everything the proxy sends until it goes quiet, then reply (or reply first)."""
    def handler(c, data):
        if first:
            c.sendall(reply)
        c.settimeout(0.6)
        got = data
        try:
            while True:
                more = c.recv(65536)
                if not more:
                    break
                got += more
        except OSError:
            pass
        received.append(got)
        if not first:
            c.sendall(reply)
    return handler


@pytest.fixture
def recorded():
    received: list[bytes] = []
    u = Upstream(recorder(received))
    yield u, received
    u.close()


def send(proxy, head: str, later: bytes = b"", pause: float = 0.15, read_first: bool = False) -> bytes:
    """Send a request (Proxy-Authorization added), then optionally more bytes after a pause; return the reply."""
    head = head.replace("\r\n\r\n", f"\r\nProxy-Authorization: {auth(proxy)}\r\n\r\n", 1)
    c = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
    c.sendall(head.encode("latin-1") if isinstance(head, str) else head)
    out = b""
    if read_first:
        while b"\r\n\r\n" not in out:
            d = c.recv(65536)
            if not d:
                break
            out += d
    if later:
        time.sleep(pause)
        try:
            c.sendall(later)
        except OSError:
            pass
    try:
        while True:
            d = c.recv(65536)
            if not d:
                break
            out += d
    except OSError:
        pass
    c.close()
    return out


SECOND = b"GET /second HTTP/1.1\r\nHost: site.test\r\n\r\n"


@pytest.mark.parametrize("pause", [0.0, 0.15])  # in the same read as the head, or arriving later
def test_a_request_pipelined_after_the_first_never_reaches_the_site(recorded, pause):
    up, received = recorded
    proxy, _, vetted = make_proxy()
    try:
        url = f"http://site.test:{up.port}"
        out = send(proxy, f"POST {url}/first HTTP/1.1\r\nHost: site.test\r\nContent-Length: 5\r\n\r\nhello",
                   later=SECOND, pause=pause)
        assert out.startswith(b"HTTP/1.1 200") and len(received) == 1
        assert received[0].endswith(b"\r\n\r\nhello") and b"/second" not in received[0]
        out = send(proxy, f"GET {url}/nobody HTTP/1.1\r\nHost: site.test\r\n\r\n", later=SECOND, pause=pause)
        assert len(received) == 2 and received[1].endswith(b"\r\n\r\n") and b"/second" not in received[1]
        assert vetted == [f"{url}/first", f"{url}/nobody"]   # each request was checked; nothing else was sent
    finally:
        proxy.close()


def test_connection_cannot_remove_the_headers_that_frame_the_body(recorded):
    up, received = recorded
    proxy, _, _ = make_proxy()
    try:
        send(proxy, f"POST http://site.test:{up.port}/x HTTP/1.1\r\nHost: site.test\r\n"
                    "Connection: content-length, transfer-encoding, x-drop\r\nX-Drop: 1\r\nContent-Length: 5\r\n\r\n"
                    "hello" + SECOND.decode())
        sent = received[0].decode("latin-1")
        assert "Content-Length: 5\r\n" in sent and "X-Drop" not in sent   # other named headers still go
        assert sent.endswith("\r\n\r\nhello") and "/second" not in sent
    finally:
        proxy.close()


@pytest.mark.parametrize("framing", [
    "Content-Length: 5\r\nTransfer-Encoding: chunked",
    "Content-Length: 5\r\nContent-Length: 6",
    "Transfer-Encoding: gzip, chunked",
    "Transfer-Encoding: xchunked",
    "Content-Length: +5",
    "Content-Length: 5, 5",
])
def test_ambiguous_framing_is_refused_before_anything_is_checked_or_sent(upstream, framing):
    proxy, blocked, vetted = make_proxy()
    try:
        out = send(proxy, f"POST http://site.test:{upstream.port}/x HTTP/1.1\r\nHost: site.test\r\n{framing}\r\n\r\n"
                          "hello")
        assert out.startswith(b"HTTP/1.1 400") and upstream.accepted == 0 and vetted == []
        assert "ambiguous request framing" in blocked[0][1]
    finally:
        proxy.close()


def test_a_chunked_body_passes_exactly_and_nothing_after_it(recorded):
    up, received = recorded
    proxy, _, _ = make_proxy()
    body = b"5\r\nhello\r\n3;ext=1\r\nabc\r\n0\r\nX-Trailer: 1\r\n\r\n"
    try:
        send(proxy, f"POST http://site.test:{up.port}/x HTTP/1.1\r\nHost: site.test\r\nTransfer-Encoding: chunked\r\n\r\n",
             later=body + SECOND)
        assert received[0].endswith(b"\r\n\r\n" + body)
        # A chunk longer than its size line says: the extra bytes (a request in disguise) go nowhere.
        send(proxy, f"POST http://site.test:{up.port}/y HTTP/1.1\r\nHost: site.test\r\nTransfer-Encoding: chunked\r\n\r\n",
             later=b"5\r\nhello" + SECOND)
        assert received[1].endswith(b"\r\n\r\n5\r\nhello") and b"/second" not in received[1]
    finally:
        proxy.close()


def test_request_body_follows_chunks_split_anywhere():
    from agent_harness.egress import _RequestBody
    body = b"a\r\n0123456789\r\n2\r\nok\r\n0\r\n\r\n"
    for size in (1, 2, 3, 7):
        r = _RequestBody("chunked")
        stream = body + SECOND
        passed = b"".join(r.take(stream[i:i + size]) for i in range(0, len(stream), size))
        assert passed == body and r.done
    r = _RequestBody(3)
    assert r.take(b"ab") == b"ab" and r.take(b"cdef") == b"c" and r.done and r.take(b"more") == b""
    for bad in (b"zz\r\n", b"5\n", b" 5\r\n", b"5" * 5000):
        r = _RequestBody("chunked")
        assert r.take(bad + b"hello\r\n0\r\n\r\n") == b"" and r.done   # malformed size line: nothing passes


def test_only_websocket_upgrades_switch_to_pass_through():
    received: list[bytes] = []
    switching = b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: h2c\r\nConnection: Upgrade\r\n\r\n"
    up = Upstream(recorder(received, reply=switching, first=True))  # a site that would accept h2c
    proxy, _, _ = make_proxy()
    try:
        out = send(proxy, f"GET http://site.test:{up.port}/ HTTP/1.1\r\nHost: site.test\r\n"
                          "Connection: Upgrade, HTTP2-Settings\r\nUpgrade: h2c\r\nHTTP2-Settings: AAMAAABkAAQAAP__\r\n\r\n",
                   later=b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\nsmuggled", read_first=True)
        sent = received[0].decode("latin-1")
        assert "Upgrade:" not in sent and "HTTP2-Settings" not in sent and "Connection: close" in sent
        assert "smuggled" not in sent   # even though the site switched protocols, nothing more went to it
        assert out.startswith(b"HTTP/1.1 101")
    finally:
        proxy.close()
        up.close()


def ws_echo(c, data):
    c.sendall(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
    c.settimeout(2)
    try:
        while True:
            more = c.recv(65536)
            if not more:
                break
            c.sendall(b"echo:" + more)
    except OSError:
        pass


def test_an_accepted_websocket_upgrade_still_passes_frames_both_ways():
    up = Upstream(ws_echo)
    proxy, _, _ = make_proxy()
    try:
        c = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
        c.sendall(f"GET http://site.test:{up.port}/ws HTTP/1.1\r\nHost: site.test\r\nConnection: Upgrade\r\n"
                  f"Upgrade: websocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n"
                  f"Proxy-Authorization: {auth(proxy)}\r\n\r\n".encode())
        got = b""
        while b"\r\n\r\n" not in got:
            got += c.recv(65536)
        assert got.startswith(b"HTTP/1.1 101")
        c.sendall(b"\x81\x02hi")
        while b"echo:" not in got:
            d = c.recv(65536)
            if not d:
                break
            got += d
        c.close()
        assert b"echo:\x81\x02hi" in got and b"Upgrade: websocket" in up.requests[0]
    finally:
        proxy.close()
        up.close()


def test_a_refused_websocket_upgrade_does_not_open_a_pass_through(recorded):
    up, received = recorded   # answers 200: no switch
    proxy, _, _ = make_proxy()
    try:
        out = send(proxy, f"GET http://site.test:{up.port}/ws HTTP/1.1\r\nHost: site.test\r\nConnection: Upgrade\r\n"
                          "Upgrade: websocket\r\n\r\n", later=SECOND)
        assert out.startswith(b"HTTP/1.1 200") and b"/second" not in received[0]
    finally:
        proxy.close()


@pytest.mark.parametrize("head", [
    "POST {url} HTTP/1.1\r\nHost: site.test\r\nX-A: a\nContent-Length: 50\r\n\r\n",     # bare LF: a second header?
    "POST {url} HTTP/1.1\r\nHost: site.test\r\nX-A: a\rContent-Length: 50\r\n\r\n",     # bare CR
    "POST {url} HTTP/1.1\nContent-Length: 50\r\nHost: site.test\r\n\r\n",               # bare LF in the request line
    "POST {url} HTTP/1.1\r\nHost: site.test\r\nContent-Length : 50\r\n\r\n",            # space before the colon
    "POST {url} HTTP/1.1\r\nHost: site.test\r\nX-A: a\r\n Content-Length: 50\r\n\r\n",  # folded line
    "POST {url} HTTP/1.1\r\nHost: site.test\r\nX-A: a\x00b\r\n\r\n",                     # NUL
    "POST {url} HTTP/1.1\r\nHost: site.test\r\nX@Y: 1\r\n\r\n",                          # not a header name
    "POST {url} HTTP/1.1x\r\nHost: site.test\r\n\r\n",                                  # odd version
    "PO\x0bST {url} HTTP/1.1\r\nHost: site.test\r\n\r\n",                                # control char in the method
    "PO(ST {url} HTTP/1.1\r\nHost: site.test\r\n\r\n",                                   # not a method name
])
def test_request_heads_a_site_could_read_differently_are_refused(upstream, head):
    proxy, _, vetted = make_proxy()
    try:
        out = send(proxy, head.replace("{url}", f"http://site.test:{upstream.port}/x"))
        assert out.startswith(b"HTTP/1.1 400") and upstream.accepted == 0 and vetted == []
    finally:
        proxy.close()


def test_a_normal_request_is_forwarded_rebuilt_from_its_parsed_parts(recorded):
    up, received = recorded
    proxy, _, _ = make_proxy()
    try:
        send(proxy, f"POST http://site.test:{up.port}/x HTTP/1.0\r\nHost: site.test\r\nX-Tab:\tv1 v2 \r\n"
                    "Content-Length: 2\r\n\r\nhi")
        sent = received[0].decode("latin-1")
        assert sent.startswith("POST /x HTTP/1.0\r\n") and "X-Tab: v1 v2\r\n" in sent and sent.endswith("\r\n\r\nhi")
    finally:
        proxy.close()
