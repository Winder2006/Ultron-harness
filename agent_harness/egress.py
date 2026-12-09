"""Streaming egress proxy for the headless browser.

Chromium is launched with this proxy (bypass list "<-loopback>", so even 127.0.0.1 and localhost go through it)
and nothing else: every connection the browser makes, including each hop of a redirect it follows itself,
arrives here first. For each one the proxy

  1. asks `vet(url)` whether the destination is allowed (address guard, and anything else the session adds),
     which also resolves DNS and returns ONE vetted IP address,
  2. connects to that IP (never re-resolving the name, so DNS rebinding can't swap in a private address),
  3. forwards bytes in both directions as they arrive. Nothing is buffered beyond one read, so server-sent events
     and streamed fetch responses reach the page progressively.

HTTPS and WebSockets arrive as CONNECT host:port tunnels: the destination (host, port, address) is checked, the
encrypted contents are not inspected. Plain http:// requests arrive with the full URL, which is checked; the request
is rewritten to origin form with `Connection: close`, and the response head gets `Connection: close` too, so a
proxy connection never carries a second request to a destination that wasn't checked. Only that one request goes
to the site: its body is passed on by its own framing (ambiguous framing is refused; Connection can't remove
Content-Length or Transfer-Encoding) and anything the client sends after it is dropped. The one exception is a
WebSocket upgrade the site accepts with 101; any other upgrade (h2c) is stripped.

The proxy listens on 127.0.0.1 only and requires per-session credentials (Proxy-Authorization), so other local
processes can't use it to get round the guard.
"""
from __future__ import annotations

import base64
import hmac
import ipaddress
import os
import re
import secrets
import select
import socket
import ssl
import subprocess
import threading
from typing import Callable
from urllib.parse import urlsplit

HEAD_LIMIT = 64 * 1024
HEAD_TIMEOUT_S = 30
CONNECT_TIMEOUT_S = 15
IDLE_TIMEOUT_S = 300          # a tunnel with no traffic either way for this long is closed
MAX_CONNECTIONS = 128
CHUNK = 64 * 1024
HOP_BY_HOP = {"connection", "keep-alive", "proxy-connection", "proxy-authorization", "proxy-authenticate", "te"}
FRAMING = {"content-length", "transfer-encoding"}  # say where a message ends: Connection can never drop them
LINE_LIMIT = 4096                                    # a chunk-size or trailer line
_CHUNK_SIZE = re.compile(rb"[0-9A-Fa-f]{1,16}")

Vet = Callable[[str, bool], "tuple[bool, str, str | None]"]  # (url, is_tunnel) -> (ok, why, vetted ip)
CheckRequest = Callable[[str, str], "tuple[bool, str]"]      # (method, url) -> (ok, why): per-request policy
OPENSSL_TIMEOUT_S = 15
SYSTEM_CAS = "/etc/ssl/certs/ca-certificates.crt"
UPSTREAM_CAFILE: str | None = None   # tests point this at a local test CA; None = the system's trusted CAs


class RunCA:
    """A throwaway certificate authority for ONE network-runner run, made with the openssl command line (no extra
    Python package). The runner proxy uses it to terminate the sandbox's HTTPS and see each request, so the same
    per-request policy (scope, credential policy, budgets) applies to HTTPS as to plain http. The key never enters
    the sandbox (only the certificate, in a CA bundle), and the folder is deleted with the run."""

    def __init__(self, directory: str):
        self.dir = directory
        os.makedirs(directory, mode=0o700, exist_ok=True)
        self.cert, self.key = os.path.join(directory, "ca.crt"), os.path.join(directory, "ca.key")
        self._run(["req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
                   "-keyout", self.key, "-out", self.cert, "-days", "2", "-subj", "/CN=Ultron network runner (one run)",
                   "-addext", "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign,cRLSign"])
        self._contexts: dict[str, ssl.SSLContext] = {}
        self._lock = threading.Lock()

    def _run(self, args: list[str]) -> None:
        r = subprocess.run(["openssl", *args], capture_output=True, text=True, timeout=OPENSSL_TIMEOUT_S,
                           stdin=subprocess.DEVNULL)
        if r.returncode != 0:
            raise OSError(f"openssl failed: {(r.stderr or r.stdout).strip()[:200]}")

    def bundle(self) -> str:
        """System CAs plus this run's CA, for SSL_CERT_FILE / CURL_CA_BUNDLE inside the sandbox."""
        path = os.path.join(self.dir, "bundle.pem")
        with open(path, "w", encoding="utf-8") as out:
            try:
                with open(SYSTEM_CAS, encoding="utf-8") as f:
                    out.write(f.read())
            except OSError:
                pass
            with open(self.cert, encoding="utf-8") as f:
                out.write("\n" + f.read())
        return path

    def server_context(self, host: str) -> ssl.SSLContext:
        with self._lock:
            if host in self._contexts:
                return self._contexts[host]
            safe = "".join(c if c.isalnum() or c in ".-" else "_" for c in host)[:100]
            key, csr, crt, ext = (os.path.join(self.dir, f"{safe}.{x}") for x in ("key", "csr", "crt", "ext"))
            try:
                ipaddress.ip_address(host)
                san = f"IP:{host}"
            except ValueError:
                san = f"DNS:{host}"
            with open(ext, "w", encoding="utf-8") as f:
                f.write(f"subjectAltName={san}\nbasicConstraints=CA:FALSE\nextendedKeyUsage=serverAuth\n")
            self._run(["req", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-keyout", key,
                       "-out", csr, "-subj", f"/CN={safe}"])
            self._run(["x509", "-req", "-in", csr, "-CA", self.cert, "-CAkey", self.key, "-out", crt, "-days", "2",
                       "-set_serial", str(int.from_bytes(os.urandom(8), "big")), "-extfile", ext])
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(crt, key)
            ctx.set_alpn_protocols(["http/1.1"])
            self._contexts[host] = ctx
            return ctx


class _ResponseHead:
    """Rewrites the first (non-1xx) response head of a plain-HTTP exchange to `Connection: close`, then passes
    everything through untouched. 1xx interim heads pass through as they are; a 101 switches to raw pass-through."""

    def __init__(self):
        self.buf = b""
        self.done = False
        self.switched = False  # the site answered 101 Switching Protocols

    def feed(self, data: bytes) -> bytes:
        if self.done:
            return data
        self.buf += data
        out = b""
        while not self.done:
            end = self.buf.find(b"\r\n\r\n")
            if end < 0:
                if len(self.buf) > HEAD_LIMIT:
                    raise ValueError("response head too large")
                return out
            head, self.buf = self.buf[:end], self.buf[end + 4:]
            status_line, *lines = head.split(b"\r\n")
            try:
                code = int(status_line.split()[1])
            except (IndexError, ValueError):
                raise ValueError("malformed response")
            if 100 <= code < 200:
                out += head + b"\r\n\r\n"
                if code == 101:  # protocol switch: from here on it's an opaque stream
                    self.done = self.switched = True
                continue
            kept = [l for l in lines if l.split(b":", 1)[0].strip().lower().decode("latin-1") not in HOP_BY_HOP]
            out += b"\r\n".join([status_line, *kept, b"Connection: close"]) + b"\r\n\r\n"
            self.done = True
        out += self.buf
        self.buf = b""
        return out

    def flush(self) -> bytes:
        rest, self.buf = self.buf, b""
        return rest


def _request_framing(headers: list[tuple[str, str]]) -> int | str:
    """How a request's body ends: its length, or "chunked". ValueError when that's ambiguous (Content-Length with
    Transfer-Encoding, lengths that differ, a coding other than chunked): the site might then read part of the body
    as a second request that no policy check saw."""
    lengths = {v.strip() for k, v in headers if k.lower() == "content-length"}
    codings = [t.strip().lower() for k, v in headers if k.lower() == "transfer-encoding" for t in v.split(",")]
    if codings:
        if lengths or codings != ["chunked"]:
            raise ValueError("ambiguous request framing")
        return "chunked"
    if not lengths:
        return 0
    value = lengths.pop()
    if lengths or not re.fullmatch(r"[0-9]{1,18}", value):
        raise ValueError("ambiguous request framing")
    return int(value)


class _RequestBody:
    """Passes on exactly one request's body and nothing after it, so a second request pipelined on the same
    connection never reaches the site without its own check. Chunked bodies are followed chunk by chunk; anything
    malformed stops the forwarding. Once the site has accepted a WebSocket upgrade (101) the connection is an opaque
    stream and passes through."""

    def __init__(self, framing: int | str, upgrade: bool = False):
        self.upgrade = upgrade
        self.chunked = framing == "chunked"
        self.left = 0 if self.chunked else int(framing)  # bytes still to pass: of the body, or of the current chunk
        self.state = "size" if self.chunked else "data"
        self.line = b""
        self.done = not self.chunked and self.left == 0

    def take(self, data: bytes, switched: bool = False) -> bytes:
        """The part of `data` (the next bytes from the client) that belongs to the request."""
        if switched and self.upgrade:
            return data
        out, i = bytearray(), 0
        while i < len(data) and not self.done:
            if self.state == "data":
                n = min(self.left, len(data) - i)
                out += data[i:i + n]
                i += n
                self.left -= n
                if not self.left:
                    if self.chunked:
                        self.state = "crlf"  # chunk data ends with CRLF
                    else:
                        self.done = True
            elif self.state == "crlf":
                piece = data[i:i + 2 - len(self.line)]
                if not b"\r\n"[len(self.line):].startswith(piece):
                    self.done = True
                    break
                out += piece
                i += len(piece)
                self.line += piece
                if self.line == b"\r\n":
                    self.line, self.state = b"", "size"
            else:  # "size" or "trailer": whole lines, passed on once they check out
                end = data.find(b"\n", i)
                self.line += data[i:] if end < 0 else data[i:end + 1]
                i = len(data) if end < 0 else end + 1
                if len(self.line) > LINE_LIMIT:
                    self.done = True
                    break
                if end < 0:
                    break
                line, self.line = self.line, b""
                if not line.endswith(b"\r\n"):
                    self.done = True
                    break
                if self.state == "size":
                    size = _CHUNK_SIZE.fullmatch(line[:-2].split(b";", 1)[0])
                    if size is None:
                        self.done = True
                        break
                    out += line
                    self.left = int(size.group(0), 16)
                    self.state = "data" if self.left else "trailer"
                else:
                    out += line
                    self.done = line == b"\r\n"
        return bytes(out)


_TOKEN = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")          # RFC 9110 token: methods and header names
_VERSION = re.compile(r"HTTP/1\.[01]")
_CONTROL = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")             # control characters other than tab


def _parse_head(head: bytes) -> tuple[str, str, str, list[tuple[str, str]]]:
    """Strict: anything a site might split into lines or headers differently from this proxy (bare CR or LF, other
    control characters, space before a header's colon, folded lines, an odd version) is refused, because what this
    proxy checks must be exactly what the site reads. The request is forwarded rebuilt from these parsed parts."""
    lines = head.decode("latin-1").split("\r\n")
    if any(_CONTROL.search(line) for line in lines):
        raise ValueError("control character in request head")
    parts = lines[0].split(" ")
    if len(parts) != 3:
        raise ValueError("malformed request line")
    method, target, version = parts
    if not _TOKEN.fullmatch(method) or not target or "\t" in target or not _VERSION.fullmatch(version):
        raise ValueError("malformed request line")
    headers = []
    for line in lines[1:]:
        name, colon, value = line.partition(":")
        if not colon or not _TOKEN.fullmatch(name):  # also refuses folded lines (leading space) and "Name :"
            raise ValueError("malformed header")
        headers.append((name, value.strip(" \t")))
    return method, target, version, headers


def _split_host_port(target: str) -> tuple[str, int]:
    if target.startswith("["):
        host, _, rest = target[1:].partition("]")
        port = rest.lstrip(":")
    else:
        host, _, port = target.rpartition(":")
    if not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError("bad CONNECT target")
    return host, int(port)


class EgressProxy:
    def __init__(self, vet: Vet, on_block: Callable[[str, str], None] | None = None,
                 max_connections: int = MAX_CONNECTIONS, idle_timeout: float = IDLE_TIMEOUT_S,
                 check_request: CheckRequest | None = None, intercept: RunCA | None = None):
        self.vet = vet
        self.check_request = check_request
        self.intercept = intercept
        self.on_block = on_block or (lambda target, why: None)
        self.idle_timeout = idle_timeout
        self.username = "ultron"
        self.password = secrets.token_urlsafe(24)
        self._auth = "Basic " + base64.b64encode(f"{self.username}:{self.password}".encode()).decode()
        self._slots = threading.BoundedSemaphore(max_connections)
        self._lock = threading.Lock()
        self._socks: set[socket.socket] = set()
        self._listener: socket.socket | None = None
        self._closed = False
        self.port = 0
        self.unix_path: str | None = None
        self.tunnels = 0       # connections forwarded (CONNECT or plain HTTP)
        self.refused = 0       # destinations refused by vet

    # ---- lifecycle ---------------------------------------------------------------------------------------
    def start(self, unix_path: str | None = None) -> int:
        """Listen on 127.0.0.1 (random port), or on a Unix socket (mode 600) for the network runner's sandbox."""
        if unix_path:
            ls = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            ls.bind(unix_path)
            os.chmod(unix_path, 0o600)
            self.unix_path = unix_path
        else:
            ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            ls.bind(("127.0.0.1", 0))
        ls.listen(64)
        self._listener = ls
        self.port = 0 if unix_path else ls.getsockname()[1]
        threading.Thread(target=self._accept_loop, name="egress-accept", daemon=True).start()
        return self.port

    @property
    def playwright_proxy(self) -> dict:
        return {"server": f"http://127.0.0.1:{self.port}", "bypass": "<-loopback>",
                "username": self.username, "password": self.password}

    def close(self) -> None:
        self._closed = True
        if self._listener is not None:
            # close() alone doesn't wake a thread blocked in accept() on Linux (the port keeps listening);
            # shutdown() does.
            self._shut(self._listener)
            if self.unix_path:
                try:
                    os.unlink(self.unix_path)
                except OSError:
                    pass
        with self._lock:
            socks, self._socks = list(self._socks), set()
        for s in socks:
            self._shut(s)

    # ---- plumbing ----------------------------------------------------------------------------------------
    def _track(self, s: socket.socket) -> None:
        with self._lock:
            if self._closed:
                raise OSError("proxy closed")
            self._socks.add(s)

    def _untrack(self, *socks) -> None:
        with self._lock:
            for s in socks:
                if s is not None:
                    self._socks.discard(s)
        for s in socks:
            if s is not None:
                self._shut(s)

    @staticmethod
    def _shut(s: socket.socket) -> None:
        try:
            s.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            s.close()
        except OSError:
            pass

    def _accept_loop(self) -> None:
        while not self._closed:
            try:
                client, _ = self._listener.accept()
            except OSError:
                return
            if not self._slots.acquire(blocking=False):
                try:
                    client.sendall(b"HTTP/1.1 503 Too many connections\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                except OSError:
                    pass
                self._shut(client)
                continue
            threading.Thread(target=self._serve, args=(client,), name="egress-conn", daemon=True).start()

    def _serve(self, client: socket.socket) -> None:
        upstream = None
        try:
            self._track(client)
            client.settimeout(HEAD_TIMEOUT_S)
            buf = b""
            while b"\r\n\r\n" not in buf:
                data = client.recv(CHUNK)
                if not data:
                    return
                buf += data
                if len(buf) > HEAD_LIMIT:
                    self._reply(client, 431, "Request header fields too large")
                    return
            head, rest = buf.split(b"\r\n\r\n", 1)
            try:
                method, target, version, headers = _parse_head(head)
            except ValueError:
                self._reply(client, 400, "Bad request")
                return
            supplied = next((v for k, v in headers if k.lower() == "proxy-authorization"), "")
            if not hmac.compare_digest(supplied.encode("latin-1", "replace"), self._auth.encode()):
                client.sendall(b"HTTP/1.1 407 Proxy Authentication Required\r\nProxy-Authenticate: Basic realm=\"harness\""
                               b"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                return
            if method.upper() == "CONNECT":
                opened = self._open_connect(client, target)
                if opened is None:
                    return
                if isinstance(opened, tuple):  # intercepted: one decrypted request, plain-http style
                    tls_client, upstream, body = opened
                    try:
                        self._pump(tls_client, upstream, _ResponseHead(), body)
                    finally:
                        self._untrack(tls_client)
                    return
                upstream = opened
                if rest:
                    upstream.sendall(rest)
                self._pump(client, upstream, None)
            else:
                opened = self._open_http(client, method, target, version, headers, rest)
                if opened is None:
                    return
                upstream, body = opened
                self._pump(client, upstream, _ResponseHead(), body)
        except (OSError, ValueError):
            pass
        finally:
            self._untrack(client, upstream)
            self._slots.release()

    def _reply(self, client: socket.socket, code: int, text: str) -> None:
        body = text.encode()
        try:
            client.sendall(f"HTTP/1.1 {code} {text}\r\nContent-Type: text/plain\r\nContent-Length: {len(body)}\r\n"
                           f"Connection: close\r\n\r\n".encode() + body)
        except OSError:
            pass

    def _check(self, url: str, shown: str, tunnel: bool = False) -> str | None:
        """The vetted IP for `url`, or None (refusal recorded). tunnel: only host and port are known."""
        try:
            ok, why, ip = self.vet(url, tunnel)
        except Exception as e:  # a broken check refuses, never allows
            ok, why, ip = False, f"check failed: {type(e).__name__}", None
        if not ok or not ip:
            self.refused += 1
            self.on_block(shown, why or "no vetted address")
            return None
        return ip

    def _connect(self, ip: str, port: int) -> socket.socket:
        upstream = socket.create_connection((ip, port), timeout=CONNECT_TIMEOUT_S)
        self._track(upstream)
        self.tunnels += 1
        return upstream

    def _open_connect(self, client: socket.socket, target: str) -> socket.socket | None:
        try:
            host, port = _split_host_port(target)
        except ValueError:
            self._reply(client, 400, "Bad CONNECT target")
            return None
        shown_host = f"[{host}]" if ":" in host else host
        ip = self._check(f"https://{shown_host}:{port}/", f"{shown_host}:{port} (tunnel)", tunnel=True)
        if ip is None:
            self._reply(client, 403, "Blocked by harness")
            return None
        if self.intercept is not None:
            return self._intercepted(client, host, port, shown_host)
        try:
            upstream = self._connect(ip, port)
        except OSError:
            self._reply(client, 502, "Bad gateway")
            return None
        client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
        return upstream

    def _intercepted(self, client: socket.socket, host: str, port: int, shown_host: str):
        """Terminate the client's TLS with this run's CA, read ONE request, and handle it like a plain-http request
        (full URL check, per-request policy, counting), forwarding it over verified TLS to the vetted address.
        Returns (client TLS socket, upstream TLS socket, request body limit) or None."""
        try:
            context = self.intercept.server_context(host)
        except OSError as e:
            self.on_block(f"{shown_host}:{port}", f"HTTPS interception unavailable: {e}")
            self._reply(client, 502, "Bad gateway")
            return None
        client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
        try:
            tls = context.wrap_socket(client, server_side=True)
        except (ssl.SSLError, OSError):
            return None  # the client didn't trust the run's CA or gave up
        self._track(tls)
        buf = b""
        while b"\r\n\r\n" not in buf:
            data = tls.recv(CHUNK)
            if not data:
                return None
            buf += data
            if len(buf) > HEAD_LIMIT:
                self._reply(tls, 431, "Request header fields too large")
                return None
        head, rest = buf.split(b"\r\n\r\n", 1)
        try:
            method, target, version, headers = _parse_head(head)
        except ValueError:
            self._reply(tls, 400, "Bad request")
            return None
        if not target.startswith("/"):
            self._reply(tls, 400, "Bad request target")
            return None
        default = port == 443
        url = f"https://{shown_host}{'' if default else f':{port}'}{target}"
        opened = self._open_http(tls, method, url, version, headers, rest, tls_host=host)
        return (tls, *opened) if opened is not None else None

    def _open_http(self, client, method, target, version, headers, rest, tls_host: str | None = None):
        try:
            parts = urlsplit(target)
            port = parts.port or (443 if tls_host else 80)
        except ValueError:
            self._reply(client, 400, "Bad request target")
            return None
        if parts.scheme.lower() != ("https" if tls_host else "http") or not parts.hostname:
            self._reply(client, 400, "Only absolute http:// URLs (use CONNECT for https)")
            return None
        try:
            framing = _request_framing(headers)
        except ValueError:
            self.refused += 1
            self.on_block(f"{method} {target}", "ambiguous request framing (Content-Length / Transfer-Encoding)")
            self._reply(client, 400, "Bad request framing")
            return None
        if self.check_request is not None:
            try:
                ok, why = self.check_request(method, target)
            except Exception as e:  # a broken policy check refuses
                ok, why = False, f"policy check failed: {type(e).__name__}"
            if not ok:
                self.refused += 1
                self.on_block(f"{method} {target}", why)
                return None  # no response: the client sees a failed request; the reason is in the run report
        ip = self._check(target, target)
        if ip is None:
            return None  # closed with no response: the browser reports a failed request, not a fake site reply
        connection_tokens = {t.strip().lower() for k, v in headers if k.lower() == "connection" for t in v.split(",")}
        # Only WebSocket may switch protocols: after a switch bytes pass through unseen, so an h2c (or any other)
        # upgrade would carry requests that no policy check sees.
        upgrade = ("upgrade" in connection_tokens
                   and [v.strip().lower() for k, v in headers if k.lower() == "upgrade"] == ["websocket"])
        # Connection can name headers to drop, but never the ones that say where the message ends.
        drop = HOP_BY_HOP | (connection_tokens - FRAMING - {"upgrade"}) | {"host"} | (set() if upgrade else {"upgrade"})
        kept = [(k, v) for k, v in headers if k.lower() not in drop]
        host_hdr = parts.netloc.rsplit("@", 1)[-1]
        path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        lines = [f"{method} {path} {version}", f"Host: {host_hdr}"] + [f"{k}: {v}" for k, v in kept]
        lines.append("Connection: Upgrade" if upgrade else "Connection: close")
        try:
            upstream = self._connect(ip, port)
            if tls_host:
                verified = ssl.create_default_context(cafile=UPSTREAM_CAFILE)  # the site's certificate is checked
                verified.set_alpn_protocols(["http/1.1"])
                upstream = verified.wrap_socket(upstream, server_hostname=tls_host)
                self._track(upstream)
        except (OSError, ssl.SSLError) as e:
            if tls_host:
                self.on_block(target, f"TLS to the site failed: {type(e).__name__}: {str(e)[:120]}")
            self._reply(client, 502, "Bad gateway")
            return None
        body = _RequestBody(framing, upgrade=upgrade)
        upstream.sendall("\r\n".join(lines).encode("latin-1") + b"\r\n\r\n" + body.take(rest))
        return upstream, body

    def _pump(self, client: socket.socket, upstream: socket.socket, head: _ResponseHead | None,
              body: _RequestBody | None = None) -> None:
        """Copy both directions as data arrives until both sides are done (or idle too long). With `body`, only the
        request's own body goes from the client to the site (see _RequestBody)."""
        client.settimeout(self.idle_timeout)
        upstream.settimeout(self.idle_timeout)
        open_from = {client: True, upstream: True}
        peer = {client: upstream, upstream: client}
        while any(open_from.values()) and not self._closed:
            watch = [s for s, live in open_from.items() if live]
            # TLS sockets can hold decrypted bytes that select() can't see
            ready = [s for s in watch if isinstance(s, ssl.SSLSocket) and s.pending()]
            if not ready:
                ready, _, _ = select.select(watch, [], [], self.idle_timeout)
            if not ready:
                return  # idle
            for s in ready:
                data = s.recv(CHUNK)
                if not data:
                    open_from[s] = False
                    if s is upstream and head is not None:
                        tail = head.flush()
                        if tail:
                            client.sendall(tail)
                        return  # plain HTTP: the response ends when the server closes
                    try:
                        peer[s].shutdown(socket.SHUT_WR)
                    except OSError:
                        pass
                    continue
                if s is upstream and head is not None:
                    data = head.feed(data)
                elif s is client and body is not None:
                    data = body.take(data, switched=head is not None and head.switched)
                if data:
                    peer[s].sendall(data)
