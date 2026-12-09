"""decode: undo common encodings (base64, hex, URL, HTML, unicode escapes, JWT, gzip/zlib, rot13), including
nested combinations. This is decoding, not decryption: genuinely encrypted data needs its key.

Output is always wrapped as untrusted: encoded payloads are a classic way to smuggle instructions past a model.
"""
from __future__ import annotations

import base64
import binascii
import codecs
import gzip
import html
import json
import re
import zlib
from datetime import datetime, timezone
from urllib.parse import unquote_plus

from .base import Tool, ToolContext, ToolError, truncate_middle, wrap_untrusted

MAX_INPUT = 2_000_000
MAX_OUTPUT = 10_000
METHODS = ("auto", "base64", "base64url", "hex", "url", "html", "unicode", "jwt", "gzip", "zlib", "rot13", "json")

_JWT = re.compile(r"^[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]*$")
_B64 = re.compile(r"^[A-Za-z0-9+/\s]+={0,2}\s*$")
_B64URL = re.compile(r"^[A-Za-z0-9_\-\s]+={0,2}\s*$")
_HEX = re.compile(r"^(0x)?([0-9a-fA-F]{2}[\s:]?)+$")
_PCT = re.compile(r"%[0-9A-Fa-f]{2}")
_ENTITY = re.compile(r"&(#\d+|#x[0-9A-Fa-f]+|[A-Za-z]{2,8});")
_UESC = re.compile(r"\\(u[0-9A-Fa-f]{4}|x[0-9A-Fa-f]{2}|U[0-9A-Fa-f]{8})")


def _printable_ratio(text: str) -> float:
    if not text:
        return 0.0
    ok = sum(1 for c in text if c.isprintable() or c in "\n\r\t")
    return ok / len(text)


def _as_text(data: bytes) -> str | None:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return text if _printable_ratio(text) >= 0.85 else None


def _b64(s: str, url: bool) -> bytes:
    s = re.sub(r"\s+", "", s)
    s += "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s) if url else base64.b64decode(s, validate=True)


def _hex(s: str) -> bytes:
    s = re.sub(r"[\s:]", "", s)
    if s.lower().startswith("0x"):
        s = s[2:]
    return binascii.unhexlify(s)


def _unicode_escapes(s: str) -> str:
    return _UESC.sub(lambda m: codecs.decode("\\" + m.group(1), "unicode_escape"), s)


def _jwt(token: str) -> str:
    header_b64, payload_b64, signature = token.split(".")
    header = json.loads(_b64(header_b64, url=True))
    payload = json.loads(_b64(payload_b64, url=True))
    lines = ["JWT (signature NOT verified)", "header:", json.dumps(header, indent=2), "payload:",
             json.dumps(payload, indent=2)]
    for claim in ("iat", "nbf", "exp"):
        if isinstance(payload.get(claim), (int, float)):
            when = datetime.fromtimestamp(payload[claim], tz=timezone.utc).isoformat()
            lines.append(f"{claim}: {when}")
    lines.append(f"signature: {len(signature)} chars ({header.get('alg', '?')})")
    return "\n".join(lines)


def _decompress(data: bytes) -> tuple[str, bytes] | None:
    if data[:2] == b"\x1f\x8b":
        return "gzip", gzip.decompress(data)[:MAX_INPUT]
    if data[:1] == b"\x78" and len(data) > 2 and data[1] in (0x01, 0x5e, 0x9c, 0xda):
        return "zlib", zlib.decompress(data)[:MAX_INPUT]
    return None


def _apply(method: str, value: str | bytes) -> str | bytes:
    """One explicit decoding step. Raises ValueError (or similar) if it doesn't apply."""
    text = value if isinstance(value, str) else value.decode("latin-1")
    if method == "base64":
        return _b64(text, url=False)
    if method == "base64url":
        return _b64(text, url=True)
    if method == "hex":
        return _hex(text)
    if method == "url":
        return unquote_plus(text)
    if method == "html":
        return html.unescape(text)
    if method == "unicode":
        return _unicode_escapes(text)
    if method == "rot13":
        return codecs.decode(text, "rot13")
    if method == "jwt":
        return _jwt(text.strip())
    if method == "json":
        return json.dumps(json.loads(text), indent=2, ensure_ascii=False)
    if method in ("gzip", "zlib"):
        raw = value if isinstance(value, bytes) else _b64(text, url=False)
        return gzip.decompress(raw) if method == "gzip" else zlib.decompress(raw)
    raise ValueError(f"unknown method {method}")


def _auto_step(value: str | bytes) -> tuple[str, str | bytes] | None:
    """Guess the next decoding step, or None if the value looks fully decoded."""
    if isinstance(value, bytes):
        compressed = _decompress(value)
        if compressed:
            return compressed
        text = _as_text(value)
        if text is None:
            return None
        value = text
    s = value.strip()
    if not s:
        return None
    if _JWT.match(s):
        try:
            return "jwt", _jwt(s)
        except (ValueError, json.JSONDecodeError, binascii.Error):
            pass
    if _PCT.search(s):
        decoded = unquote_plus(s)
        if decoded != s:
            return "url", decoded
    if _ENTITY.search(s):
        decoded = html.unescape(s)
        if decoded != s:
            return "html", decoded
    if _UESC.search(s):
        return "unicode", _unicode_escapes(s)
    compact = re.sub(r"\s+", "", s)
    if len(compact) >= 8 and len(compact.replace(":", "").removeprefix("0x")) % 2 == 0 and _HEX.match(s):
        try:
            raw = _hex(s)
            if _decompress(raw) or _as_text(raw):
                return "hex", raw
        except (binascii.Error, ValueError):
            pass
    if len(compact) >= 8:
        for name, rx, url in (("base64", _B64, False), ("base64url", _B64URL, True)):
            if rx.match(s):
                try:
                    raw = _b64(s, url=url)
                except (binascii.Error, ValueError):
                    continue
                if raw and (_decompress(raw) or _as_text(raw)):
                    return name, raw
    if s[:1] in "{[":
        try:
            pretty = json.dumps(json.loads(s), indent=2, ensure_ascii=False)
            if pretty != s:
                return "json", pretty
        except ValueError:
            pass
    return None


def _render(value: str | bytes) -> str:
    if isinstance(value, str):
        return value
    text = _as_text(value)
    if text is not None:
        return text
    head = value[:256]
    rows = [f"{i:04x}  {head[i:i + 16].hex(' '):<47}  {''.join(chr(b) if 32 <= b < 127 else '.' for b in head[i:i + 16])}"
            for i in range(0, len(head), 16)]
    return f"<{len(value)} bytes of binary data; first {len(head)} shown>\n" + "\n".join(rows)


def decode_chain(data: str, method: str = "auto", max_steps: int = 8) -> tuple[list[str], str]:
    """Return (steps taken, final output)."""
    value: str | bytes = data
    steps: list[str] = []
    if method != "auto":
        try:
            value = _apply(method, value)
        except Exception as e:
            raise ToolError(f"{method} decoding failed: {type(e).__name__}: {e}")
        steps.append(method)
        return steps, _render(value)
    for _ in range(max_steps):
        nxt = _auto_step(value)
        if nxt is None:
            break
        name, value = nxt
        steps.append(name)
        if name == "jwt":
            break
    return steps, _render(value)


def decode(args: dict, ctx: ToolContext) -> str:
    data = args["data"]
    if not data:
        raise ToolError("data is empty")
    if len(data) > MAX_INPUT:
        raise ToolError(f"data is {len(data)} characters; the limit is {MAX_INPUT}")
    method = (args.get("method") or "auto").lower()
    if method not in METHODS:
        raise ToolError(f"method must be one of {', '.join(METHODS)}")
    steps, output = decode_chain(data, method)
    if not steps:
        summary = ("No known encoding detected (it may be plain text, a hash, or genuinely encrypted data; "
                   "encrypted data needs its key, so look for the algorithm and key in the page source).")
        return wrap_untrusted("decoded data", "decode", summary)
    body = f"steps: {' -> '.join(steps)}\n\n{truncate_middle(output, MAX_OUTPUT)}"
    return wrap_untrusted("decoded data", "decode", body)


DECODE_TOOL = Tool(
    "decode", "Decode encoded data: base64/base64url, hex, URL and HTML encoding, \\u escapes, JWTs (header and "
    "payload; signature not verified), gzip/zlib, rot13, JSON pretty-print. method=auto detects and unwraps nested "
    "layers (e.g. URL-encoded base64 of gzip). This is decoding, not decryption.",
    {"type": "object", "properties": {
        "data": {"type": "string", "description": "The encoded text"},
        "method": {"type": "string", "description": f"One of: {', '.join(METHODS)} (default auto)"}},
     "required": ["data"]}, decode)
