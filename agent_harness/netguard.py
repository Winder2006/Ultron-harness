"""SSRF protection: decide whether a URL may be fetched, based on the IPs its host actually resolves to."""
from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlsplit

ALLOWED_SCHEMES = {"http", "https"}

_BLOCKED_NETS = [ipaddress.ip_network(n) for n in (
    "0.0.0.0/8",        # "this network"
    "10.0.0.0/8",       # private
    "100.64.0.0/10",    # carrier-grade NAT / Tailscale
    "127.0.0.0/8",      # loopback
    "169.254.0.0/16",   # link-local, cloud metadata
    "172.16.0.0/12",    # private (includes the WSL host gateway)
    "192.0.0.0/24",     # IETF protocol assignments
    "192.168.0.0/16",   # private
    "198.18.0.0/15",    # benchmarking
    "224.0.0.0/4",      # multicast
    "240.0.0.0/4",      # reserved, broadcast
    "::/128", "::1/128",  # unspecified, loopback
    "64:ff9b::/96",     # NAT64 (can embed any IPv4)
    "fc00::/7",         # unique local
    "fe80::/10",        # link-local
    "ff00::/8",         # multicast
)]

Resolver = Callable[..., list]


class BlockedURLError(Exception):
    """Raised when a URL is not allowed. The message is safe to show to the model."""


@dataclass
class CheckedURL:
    url: str
    scheme: str
    host: str
    port: int
    ip: str  # the vetted address to connect to


def is_blocked_ip(ip: str | ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address = ipaddress.ip_address(ip) if isinstance(ip, str) else ip
    if isinstance(addr, ipaddress.IPv6Address):
        # Addresses that carry an IPv4 address inside them are judged by that IPv4 address.
        for embedded in (addr.ipv4_mapped, addr.sixtofour, addr.teredo[1] if addr.teredo else None):
            if embedded is not None and is_blocked_ip(embedded):
                return True
    if any(addr in net for net in _BLOCKED_NETS if net.version == addr.version):
        return True
    return bool(addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast
                or addr.is_reserved or addr.is_unspecified)


def resolve(host: str, port: int, resolver: Resolver = socket.getaddrinfo) -> list[str]:
    infos = resolver(host, port, type=socket.SOCK_STREAM)
    ips: list[str] = []
    for info in infos:
        ip = info[4][0].split("%", 1)[0]  # drop IPv6 zone id
        if ip not in ips:
            ips.append(ip)
    return ips


def _owned_lab(scheme: str, host: str, port: int, ips: list[str]) -> bool:
    """The one exception: a loopback origin the user listed as a lab in the active assessment scope (exact scheme,
    IP literal and port; every address loopback). The firewall still blocks the LAN, the host and metadata."""
    from . import scope
    active = scope.active()
    if active is None:
        return False
    try:
        if not all(ipaddress.ip_address(ip).is_loopback for ip in ips):
            return False
    except ValueError:
        return False
    return active.is_lab(scheme, host, port)


def check_url(url: str, resolver: Resolver = socket.getaddrinfo) -> CheckedURL:
    """Validate scheme and host, resolve DNS, and require that EVERY resolved address is public."""
    if not isinstance(url, str) or not url.strip():
        raise BlockedURLError("URL is empty")
    if any(ord(c) < 0x20 for c in url):
        raise BlockedURLError("URL contains control characters")
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError as e:
        raise BlockedURLError(f"Malformed URL: {e}")
    scheme = (parts.scheme or "").lower()
    if scheme not in ALLOWED_SCHEMES:
        raise BlockedURLError(f"Scheme {scheme or '(none)'!r} is not allowed; only http and https")
    if parts.username or parts.password:
        raise BlockedURLError("URLs with embedded credentials are not allowed")
    host = (parts.hostname or "").rstrip(".").lower()
    if not host:
        raise BlockedURLError("URL has no host")
    if host == "localhost" or host.endswith(".localhost"):
        raise BlockedURLError(f"Host {host!r} is a local address")
    port = port or (443 if scheme == "https" else 80)

    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        ips = [str(literal)]
    else:
        try:
            ips = resolve(host, port, resolver)
        except (socket.gaierror, UnicodeError, OSError) as e:
            raise BlockedURLError(f"Could not resolve {host!r}: {e}")
        if not ips:
            raise BlockedURLError(f"{host!r} did not resolve to any address")
    bad = [ip for ip in ips if is_blocked_ip(ip)]
    if bad and _owned_lab(scheme, host, port, ips):
        bad = []
    if bad:
        raise BlockedURLError(f"{host!r} resolves to a private or internal address ({', '.join(bad)}); blocked")
    return CheckedURL(url=url.strip(), scheme=scheme, host=host, port=port, ip=ips[0])
