"""Assessment scope: which sites Ultron's network tools may reach while the user runs an assessment, and how much.

The user writes SCOPE.toml (outside the workspace, so the model can't edit it) and turns it on; the harness enforces
it in transport, in every network path, on top of the private-address guard:

  targets    sites under test: anything (navigation, replays, recon, fetch_url, page resources)
  resources  third-party origins pages may load (CDNs, fonts, a login provider): page resources only. The agent's
             own tools can't aim at them (no navigation, replay or fetch_url)
  lookups    external services the agent may READ with fetch_url / site_recon (docs, crt.sh, rdap.org...);
             the browser can't load them
  exclude    never touched, whatever the lists say (beats everything)

Entries are origins with an optional path prefix: "https://app.example.com", "https://api.example.com/v2/",
"https://*.example.com" (subdomains only). Budgets (max_requests, max_minutes) cover the whole assessment; when one
runs out every network tool stops with a clear message until the user runs /scope resume.

Where each check happens (kind):
  "agent"  the agent aims at a URL: browser navigations (main frame), replays, recon probes   -> targets
  "page"   a page loads a resource (subresource, iframe, WebSocket, source map)              -> targets + resources
  "read"   fetch_url and recon's external lookups                                            -> targets + lookups
  tunnel   the browser egress proxy's CONNECT (host and port only, path unknown)             -> targets + resources
No scope file (or active = false) means no scope: only the address guard applies, as before.
"""
from __future__ import annotations

import ipaddress
import re
import threading
from collections import Counter
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import unquote, urlsplit

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    tomllib = None  # type: ignore[assignment]

KINDS = {"agent": ("targets",), "page": ("targets", "resources"), "read": ("targets", "lookups"),
         "tunnel": ("targets", "resources")}
KEYS = {"active", "name", "targets", "resources", "lookups", "exclude", "max_requests", "max_minutes", "web_search",
        "labs", "credential_guessing", "credential_attempts", "auth_endpoints", "identities", "session_check",
        "discovery_percent", "registration"}
# Built-in recognition of credential submissions (POST/PUT/PATCH to a login-like path). INCOMPLETE by nature: apps
# name these endpoints anything, so list them explicitly in auth_endpoints for a real assessment.
AUTH_PATH = re.compile(r"(^|/)(log[-_]?in|sign[-_]?in|sign[-_]?on|auth|authenticate|authorize|session|sessions|token|tokens|"
                       r"password|passwd|credentials?|j_security_check|oauth[^/]*)(/|$|\.|;)", re.IGNORECASE)
SUBMIT_METHODS = ("POST", "PUT", "PATCH")
DEFAULT_PORTS = {"http": 80, "https": 443}
PASS_SCHEMES = ("data", "blob", "about")

EXAMPLE = '''# Assessment scope for Ultron. While `active = true`, Ultron's network tools can reach only what is listed.
# Entries: an origin with an optional path prefix, e.g. "https://app.example.com", "https://api.example.com/v2/",
# "https://*.example.com" (subdomains). Edit this file yourself; Ultron can't (it is outside the workspace).
# After editing: /scope reload. Turn it off for a session: /scope off.

active = false
name = "example assessment"

# Sites you are allowed to test.
targets = ["https://staging.example.com"]

# Third-party origins the pages need (CDNs, fonts, the login provider). Loaded by pages only, never tested.
resources = []

# External services Ultron may read with fetch_url / site_recon (not the browser).
# site_recon uses: "https://dns.google", "https://rdap.org", "https://crt.sh", "https://web.archive.org"
lookups = []

# Never touched, whatever the lists above say.
exclude = []

# Credential submissions (logins) are refused unless credential_guessing = true; then credential_attempts is their
# own budget (separate from max_requests). List the app's login endpoints explicitly ("POST https://.../login";
# no method = POST/PUT/PATCH); a built-in pattern for login-like paths also applies but can't know every app.
credential_guessing = false
credential_attempts = 0
auth_endpoints = []

# Saved logins (from browser_handoff) the agent may act as, with their role. Names only: sessions stay hidden.
# identities = { alice = "normal user", admin = "administrator" }
# session_check = "https://staging.example.com/api/me"   # a page a valid session can load (200)

# Share of max_requests that discovery (sweeps, runs without a hypothesis) may use; the rest is for testing.
discovery_percent = 60

# Local lab apps you own, on this machine's loopback: "http://127.0.0.1:<port>" (IP literal and port required).
# Only these exact origins get past the private-address guard; they count as targets.
labs = []

# Whole-assessment budgets (0 = no limit). When one runs out, network tools stop until you run /scope resume.
max_requests = 5000
max_minutes = 240

# Allow web_search (Brave) during the assessment.
web_search = true
'''


class ScopeError(Exception):
    """A request the scope doesn't allow. The message is safe to show to the model."""


class ScopeFileError(Exception):
    """SCOPE.toml is malformed (shown to the user)."""


def _idna(host: str) -> str:
    host = host.rstrip(".").lower()
    try:
        return host.encode("idna").decode("ascii")
    except UnicodeError:
        return host


def _segments(path: str, loose: bool) -> list[str]:
    """Path segments after percent-decoding (repeated, for double encoding) and resolving dot segments.
    loose (for exclusions): also case-insensitive and without ;parameters, so variants that many servers treat as
    the same path still match."""
    p = path or "/"
    for _ in range(3):
        decoded = unquote(p)
        if decoded == p:
            break
        p = decoded
    out: list[str] = []
    for seg in p.replace("\\", "/").split("/"):
        if loose:
            seg = seg.split(";", 1)[0].casefold()
        if seg in ("", "."):
            continue
        if seg == "..":
            if out:
                out.pop()
            continue
        out.append(seg)
    return out


@dataclass(frozen=True)
class Rule:
    text: str
    scheme: str
    host: str          # without the "*." of a wildcard
    wildcard: bool
    port: int
    path: tuple[str, ...]  # prefix segments (empty: the whole origin)

    @classmethod
    def parse(cls, text: str) -> "Rule":
        if not isinstance(text, str) or not text.strip():
            raise ScopeFileError(f"empty scope entry: {text!r}")
        raw = text.strip()
        try:
            parts = urlsplit(raw)
            port = parts.port
        except ValueError as e:
            raise ScopeFileError(f"bad scope entry {raw!r}: {e}")
        scheme = parts.scheme.lower()
        if scheme not in DEFAULT_PORTS:
            raise ScopeFileError(f"scope entry {raw!r} must start with http:// or https://")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ScopeFileError(f"scope entry {raw!r}: only scheme, host, port and path are allowed")
        host = parts.hostname or ""
        wildcard = host.startswith("*.")
        if wildcard:
            host = host[2:]
        if not host or "*" in host:
            raise ScopeFileError(f"scope entry {raw!r}: wildcards only as a leading '*.' (e.g. https://*.example.com)")
        return cls(raw, scheme, _idna(host), wildcard, port or DEFAULT_PORTS[scheme],
                   tuple(_segments(parts.path, loose=False)))

    def host_matches(self, host: str) -> bool:
        return host.endswith("." + self.host) if self.wildcard else host == self.host

    def matches(self, scheme: str | None, host: str, port: int, path: str | None, loose: bool = False) -> bool:
        """scheme None: any (a tunnel doesn't say). path None: origin-level (a tunnel doesn't show the path)."""
        if (scheme is not None and scheme != self.scheme) or port != self.port or not self.host_matches(host):
            return False
        if path is None:
            return True
        segs = _segments(path, loose)
        prefix = [s.casefold() for s in self.path] if loose else list(self.path)
        return segs[:len(prefix)] == prefix


@dataclass
class Scope:
    name: str = ""
    targets: list[Rule] = field(default_factory=list)
    resources: list[Rule] = field(default_factory=list)
    lookups: list[Rule] = field(default_factory=list)
    exclude: list[Rule] = field(default_factory=list)
    labs: list[Rule] = field(default_factory=list)
    max_requests: int = 0
    max_minutes: int = 0
    web_search: bool = True
    active: bool = True
    source: str = ""
    clock: Callable[[], float] = time.monotonic
    requests: int = 0
    blocked: int = 0
    started: float = 0.0
    exhausted: bool = False   # a counted request was refused for budget: from then on everything is refused
    credential_guessing: bool = False
    credential_attempts: int = 0
    auth_endpoints: list = field(default_factory=list)    # [(method or "", Rule)]
    identities: dict = field(default_factory=dict)        # name -> role
    session_check: str = ""
    discovery_percent: int = 60
    registration: dict = field(default_factory=dict)      # endpoint (method, Rule), max_accounts, format, fields, domain
    registrations_used: int = 0
    credential_used: int = 0
    discovery_requests: int = 0
    denials: Counter = field(default_factory=Counter)     # policy class -> refusals ("credential", "discovery")

    def __post_init__(self):
        self._lock = threading.Lock()
        self.started = self.clock()

    # ---- checks ------------------------------------------------------------------------------------------
    def is_lab(self, scheme: str, host: str, port: int) -> bool:
        """An owned loopback lab origin: the only private address the guard lets through (exact origin)."""
        return any(r.scheme == scheme and r.host == host and r.port == port for r in self.labs)

    def check(self, url: str, kind: str, count: bool = True, origin_only: bool = False) -> None:
        """Raise ScopeError unless `url` is allowed for `kind`. count=True spends one request of the budget."""
        if kind not in KINDS:
            raise ValueError(f"unknown scope kind {kind!r}")
        try:
            parts = urlsplit(url)
            scheme = parts.scheme.lower()
            port = parts.port
        except ValueError:
            raise self._refuse("malformed URL")
        if scheme in PASS_SCHEMES:
            return
        scheme = {"ws": "http", "wss": "https"}.get(scheme, scheme)
        if scheme not in DEFAULT_PORTS:
            raise self._refuse(f"scheme {scheme!r} is outside the assessment scope")
        host = _idna(parts.hostname or "")
        port = port or DEFAULT_PORTS[scheme]
        tunnel = kind == "tunnel"
        s = None if tunnel else scheme
        path = None if (tunnel or origin_only) else (parts.path or "/")
        where = f"{scheme}://{host}" + ("" if port == DEFAULT_PORTS[scheme] else f":{port}")
        # Exclusions: a tunnel or origin-level check can only see a whole-origin exclusion.
        for rule in self.exclude:
            if path is None:
                if not rule.path and rule.matches(s, host, port, None):
                    raise self._refuse(f"{where} is excluded by the assessment scope ({rule.text})")
            elif rule.matches(s, host, port, path, loose=True):
                raise self._refuse(f"{url[:200]} is excluded by the assessment scope ({rule.text})")
        lists = KINDS[kind]
        if not any(rule.matches(s, host, port, path) for name in lists for rule in getattr(self, name)):
            what = {"agent": "a listed target", "page": "a listed target or page resource",
                    "read": "a listed target or lookup", "tunnel": "a listed target or page resource"}[kind]
            shown = where if path is None else url[:200]
            raise self._refuse(f"{shown} is outside the assessment scope (not {what})")
        with self._lock:
            self._check_budget(count)
            if count:
                self.requests += 1

    # ---- credential policy and discovery share -------------------------------------------------------------
    def is_auth_request(self, method: str, url: str) -> bool:
        """Is this request a credential submission? Explicit auth_endpoints first, then the built-in pattern."""
        m = (method or "GET").upper()
        try:
            parts = urlsplit(url)
            scheme, port = parts.scheme.lower(), parts.port
        except ValueError:
            return False
        scheme = {"ws": "http", "wss": "https"}.get(scheme, scheme)
        if scheme not in DEFAULT_PORTS:
            return False
        host, path = _idna(parts.hostname or ""), parts.path or "/"
        port = port or DEFAULT_PORTS[scheme]
        for meth, rule in self.auth_endpoints + ([self.registration["endpoint"]] if self.registration else []):
            if (m == meth if meth else m in SUBMIT_METHODS) and rule.matches(scheme, host, port, path, loose=True):
                return True  # (registering an account is a credential submission too: only the harness does it)
        return m in SUBMIT_METHODS and bool(AUTH_PATH.search(path))

    def identity_hint(self) -> str:
        names = ", ".join(self.identities) if self.identities else "the saved logins"
        return (f"The harness adds saved sessions itself: use identity=<name> ({names}). If a session has expired, "
                "ask the user for a browser_handoff to refresh it.")

    def check_credential(self, method: str, url: str) -> None:
        """Raise ScopeError for a credential submission this scope doesn't allow (counted as a policy denial)."""
        if not self.is_auth_request(method, url):
            return
        with self._lock:
            if not self.credential_guessing:
                self.denials["credential"] += 1
                n = self.denials["credential"]
                raise ScopeError(f"credential submission refused ({method.upper()} {url[:150]}): credential guessing "
                                 f"is disabled in this assessment (refused attempt #{n}). {self.identity_hint()}")
            if self.credential_used >= self.credential_attempts:
                self.denials["credential"] += 1
                raise ScopeError(f"the credential-attempt budget is used up ({self.credential_attempts}); further "
                                 f"logins are refused. {self.identity_hint()}")
            self.credential_used += 1

    def discovery_cap(self) -> int:
        return self.max_requests * self.discovery_percent // 100 if self.max_requests else 0

    def check_discovery(self, count: bool = True) -> None:
        """Discovery (sweeps, runner requests without a hypothesis) may use only discovery_percent of the budget."""
        with self._lock:
            cap = self.discovery_cap()
            if cap and self.discovery_requests >= cap:
                self.denials["discovery"] += 1
                raise ScopeError(f"the discovery share of the budget is used up ({cap} requests, "
                                 f"{self.discovery_percent}%). Record hypotheses for your leads and test them "
                                 "(assessment test/control, or run_network with hypothesis=H.. and expect=...).")
            if count:
                self.discovery_requests += 1

    def _check_budget(self, count: bool) -> None:
        # A re-check that spends nothing (the egress proxy seeing a request the route handler already counted) may
        # pass while the budget is exactly used; once a counted request has been refused, nothing passes.
        if self.max_requests and (self.exhausted or (count and self.requests >= self.max_requests)):
            self.exhausted = True
            self.blocked += 1
            raise ScopeError(f"the assessment's request budget is used up ({self.requests} of {self.max_requests}). "
                             "Network tools are stopped until the user runs /scope resume. Report what you have.")
        if self.max_minutes and self.minutes_used() >= self.max_minutes:
            self.blocked += 1
            raise ScopeError(f"the assessment's time limit is reached ({self.max_minutes} min). Network tools are "
                             "stopped until the user runs /scope resume. Report what you have.")

    def _refuse(self, why: str) -> ScopeError:
        with self._lock:
            self.blocked += 1
        return ScopeError(why + ". The user set this scope; ask them if you need more.")

    def minutes_used(self) -> float:
        return (self.clock() - self.started) / 60

    def resume(self) -> None:
        with self._lock:
            self.requests, self.blocked, self.started, self.exhausted = 0, 0, self.clock(), False
            self.credential_used, self.discovery_requests = 0, 0
            self.denials.clear()

    # ---- display -----------------------------------------------------------------------------------------
    def usage(self) -> str:
        req = f"{self.requests}" + (f" of {self.max_requests}" if self.max_requests else "") + " requests"
        mins = f"{self.minutes_used():.0f}" + (f" of {self.max_minutes}" if self.max_minutes else "") + " min"
        extra = f", {self.discovery_requests} discovery" if self.discovery_requests else ""
        if self.denials:
            extra += ", refused by policy: " + ", ".join(f"{k} {v}" for k, v in sorted(self.denials.items()))
        return f"{req}, {mins}, {self.blocked} blocked{extra}"

    def describe(self) -> str:
        def show(rules):
            return ", ".join(r.text for r in rules) or "(none)"
        return "\n".join([
            f"Assessment scope: {self.name or '(unnamed)'}" + (f"  [{self.source}]" if self.source else ""),
            f"  targets:   {show(self.targets)}",
            f"  resources: {show(self.resources)}",
            f"  lookups:   {show(self.lookups)}",
            f"  exclude:   {show(self.exclude)}",
            f"  labs:      {show(self.labs)}",
            f"  web_search: {'allowed' if self.web_search else 'off'}",
            f"  credentials: {'guessing allowed, ' + str(self.credential_attempts) + ' attempts' if self.credential_guessing else 'guessing disabled'}"
            f"; auth endpoints: {', '.join((m + ' ' if m else '') + r.text for m, r in self.auth_endpoints) or '(built-in pattern only)'}",
            f"  identities: {', '.join(f'{k} ({v})' for k, v in self.identities.items()) or '(none listed)'}"
            + (f"; session check: {self.session_check}" if self.session_check else ""),
            f"  discovery share: {self.discovery_percent}%",
            f"  registration: " + (f"{(self.registration['endpoint'][0] + ' ') if self.registration['endpoint'][0] else ''}"
                                   f"{self.registration['endpoint'][1].text}, {self.registrations_used} of "
                                   f"{self.registration['max_accounts']} accounts made" if self.registration else "off"),
            f"  used: {self.usage()}",
        ])

    def prompt_text(self) -> str:
        def show(rules):
            return ", ".join(r.text for r in rules) or "none"
        limits = []
        if self.max_requests:
            limits.append(f"{self.max_requests} requests")
        if self.max_minutes:
            limits.append(f"{self.max_minutes} minutes")
        return "\n".join([
            f"ASSESSMENT SCOPE (set by the user, enforced by the harness on every request): {self.name or 'unnamed'}",
            f"- Targets (you may test these): {show(self.targets)}",
            f"- Page resources (pages may load them; don't test or navigate to them): {show(self.resources)}",
            f"- Lookups (you may read them with fetch_url/site_recon): {show(self.lookups)}",
            f"- Excluded (never touch): {show(self.exclude)}",
            f"- Budget for the whole assessment: {', '.join(limits) or 'no limit'}; discovery may use "
            f"{self.discovery_percent}% of it, the rest is for testing hypotheses. web_search: "
            f"{'allowed' if self.web_search else 'off'}.",
            ("- Identities (saved logins; the harness adds their sessions, you never need their passwords): "
             + ", ".join(f"{k} = {v}" for k, v in self.identities.items()) + ". Use them as identity=<name> in the "
             "assessment tool and run_network, or as browser profiles. Check them with assessment action=identities."
             if self.identities else "- Identities: use saved logins as identity=<name>; check them with assessment "
             "action=identities."),
            ("- Credentials: guessing is DISABLED. Credential submissions (logins) are refused at the request layer "
             "and counted; don't guess passwords or brute-force logins. An expired identity needs a browser_handoff "
             "by the user." if not self.credential_guessing else
             f"- Credentials: guessing allowed, at most {self.credential_attempts} login attempts in total."),
            (f"- Test accounts: the harness may register up to {self.registration['max_accounts']} accounts for you "
             "(assessment action=register); each becomes an identity. Never register accounts yourself."
             if self.registration else "- Test accounts: registration is off; use the identities listed."),
            "Requests outside the scope are blocked. Don't try to get round the scope (other hosts, encodings, the "
            "shell); if the task needs more, stop and ask the user. A full-access shell command is NOT limited by "
            "the scope, so don't use one to reach the network during an assessment.",
        ])


def from_dict(data: dict, source: str = "", clock=time.monotonic) -> Scope:
    unknown = set(data) - KEYS
    if unknown:
        raise ScopeFileError(f"unknown setting(s) in the scope file: {', '.join(sorted(unknown))} "
                             f"(allowed: {', '.join(sorted(KEYS))})")

    def rules(key):
        value = data.get(key, [])
        if not isinstance(value, list):
            raise ScopeFileError(f"{key} must be a list of entries, e.g. {key} = [\"https://example.com\"]")
        return [Rule.parse(v) for v in value]

    def number(key):
        value = data.get(key, 0)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ScopeFileError(f"{key} must be a whole number >= 0 (0 = no limit)")
        return value

    for key in ("active", "web_search"):
        if key in data and not isinstance(data[key], bool):
            raise ScopeFileError(f"{key} must be true or false")
    labs = rules("labs")
    for rule in labs:
        try:
            literal = ipaddress.ip_address(rule.host.strip("[]"))
        except ValueError:
            literal = None
        if literal is None or not literal.is_loopback or rule.wildcard or rule.path or f":{rule.port}" not in rule.text:
            raise ScopeFileError(f"lab entry {rule.text!r} must be a loopback IP with an explicit port, e.g. "
                                 "http://127.0.0.1:8123 (no names, paths or wildcards)")
    for key in ("credential_guessing",):
        if key in data and not isinstance(data[key], bool):
            raise ScopeFileError(f"{key} must be true or false")
    auth = []
    raw_auth = data.get("auth_endpoints", [])
    if not isinstance(raw_auth, list):
        raise ScopeFileError('auth_endpoints must be a list, e.g. ["POST https://app.example.com/login"]')
    for entry in raw_auth:
        text = str(entry).strip()
        method, _, rest = text.partition(" ")
        if rest and method.isalpha() and method.upper() == method:
            auth.append((method, Rule.parse(rest.strip())))
        else:
            auth.append(("", Rule.parse(text)))
    identities = data.get("identities", {})
    if not isinstance(identities, dict) or not all(isinstance(v, str) for v in identities.values()):
        raise ScopeFileError('identities must be a table of name = "role", e.g. { alice = "normal user" }')
    session_check = str(data.get("session_check", "") or "")
    if session_check:
        Rule.parse(session_check)  # validates the URL
    discovery_percent = data.get("discovery_percent", 60)
    if not isinstance(discovery_percent, int) or isinstance(discovery_percent, bool) or not 1 <= discovery_percent <= 100:
        raise ScopeFileError("discovery_percent must be a whole number from 1 to 100")
    registration = {}
    raw_reg = data.get("registration")
    if raw_reg is not None:
        if not isinstance(raw_reg, dict) or not raw_reg.get("endpoint"):
            raise ScopeFileError('registration must be a table with at least endpoint, e.g. { endpoint = "POST '
                                 'https://app.example.com/register", max_accounts = 2, email_domain = "example.test" }')
        unknown_reg = set(raw_reg) - {"endpoint", "max_accounts", "format", "fields", "email_domain"}
        if unknown_reg:
            raise ScopeFileError(f"unknown registration setting(s): {', '.join(sorted(unknown_reg))}")
        method, _, rest = str(raw_reg["endpoint"]).strip().partition(" ")
        endpoint = (method, Rule.parse(rest.strip())) if rest and method.isupper() else ("", Rule.parse(method))
        fields = raw_reg.get("fields") or {"username": "user", "password": "password", "email": "email"}
        if not isinstance(fields, dict) or "password" not in fields:
            raise ScopeFileError('registration.fields maps username/password/email to the form\'s field names; '
                                 'password is required')
        max_accounts = raw_reg.get("max_accounts", 2)
        if not isinstance(max_accounts, int) or isinstance(max_accounts, bool) or not 1 <= max_accounts <= 20:
            raise ScopeFileError("registration.max_accounts must be a whole number from 1 to 20")
        if raw_reg.get("format", "form") not in ("form", "json"):
            raise ScopeFileError('registration.format must be "form" or "json"')
        registration = {"endpoint": endpoint, "max_accounts": max_accounts, "format": raw_reg.get("format", "form"),
                        "fields": {str(k): str(v) for k, v in fields.items()},
                        "email_domain": str(raw_reg.get("email_domain") or "example.invalid")}
    scope = Scope(name=str(data.get("name", "")), targets=rules("targets") + labs, resources=rules("resources"),
                  lookups=rules("lookups"), exclude=rules("exclude"), labs=labs, max_requests=number("max_requests"),
                  max_minutes=number("max_minutes"), web_search=data.get("web_search", True),
                  active=data.get("active", False), source=source, clock=clock,
                  credential_guessing=data.get("credential_guessing", False),
                  credential_attempts=number("credential_attempts"), auth_endpoints=auth,
                  identities={str(k): v for k, v in identities.items()}, session_check=session_check,
                  discovery_percent=discovery_percent, registration=registration)
    if scope.active and not scope.targets:
        raise ScopeFileError("an active scope needs at least one entry in targets")
    return scope


def load_file(path: Path | None) -> Scope | None:
    """The scope in `path` (active or not), or None when there is no file."""
    if path is None or not Path(path).exists():
        return None
    if tomllib is None:
        raise ScopeFileError("reading SCOPE.toml needs Python 3.11+ (tomllib)")
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ScopeFileError(f"could not read {path}: {e}")
    return from_dict(data, str(path))


# ---- the active scope (process-wide: the main agent and sub-agents share it) --------------------------------------
_active: Scope | None = None


def active() -> Scope | None:
    return _active


def activate(scope: Scope | None) -> None:
    global _active
    _active = scope if scope is not None and scope.active else None


def enforce(url: str, kind: str, count: bool = True, origin_only: bool = False) -> None:
    """No-op without an active scope; otherwise raise ScopeError for anything it doesn't allow."""
    scope = _active
    if scope is not None:
        scope.check(url, kind, count=count, origin_only=origin_only)


def enforce_credential(method: str, url: str) -> None:
    """No-op without an active scope; otherwise refuse credential submissions the scope doesn't allow."""
    scope = _active
    if scope is not None:
        scope.check_credential(method, url)


def allows_web_search() -> bool:
    return _active is None or _active.web_search


def command(arg: str, path: Path | None) -> tuple[str, str | None]:
    """The /scope command: show | reload | on | off | resume | init. Returns (text for the user, note for the model or
    None). Raises ScopeFileError for a malformed file (nothing changes then)."""
    sub = arg.strip().lower()
    cur = active()
    if sub in ("", "show", "status"):
        if cur:
            return cur.describe(), None
        if path and Path(path).exists():
            return f"No assessment scope is active. Edit {path} (active = true), then /scope reload.", None
        return f"No assessment scope is active. /scope init writes an example to {path}.", None
    if sub in ("reload", "on"):
        new = load_file(path)
        if new is None:
            return f"No scope file at {path}. /scope init writes an example.", None
        if sub == "on":
            if not new.targets:
                raise ScopeFileError("the scope file has no targets")
            new.active = True
        if not new.active:
            activate(None)
            return ("Scope file read; it says active = false, so no scope is enforced.",
                    "the user turned the assessment scope off" if cur else None)
        if cur is not None:  # editing the lists mid-assessment doesn't reset what has been spent
            new.requests, new.blocked, new.started, new.exhausted = cur.requests, cur.blocked, cur.started, cur.exhausted
        activate(new)
        return new.describe(), ("the user set or changed the assessment scope; the current scope is in your system "
                                "prompt and is enforced on every request")
    if sub == "off":
        activate(None)
        return ("Scope off for this session (the file is unchanged; /scope on to enforce it again).",
                "the user turned the assessment scope off" if cur else None)
    if sub == "resume":
        if cur is None:
            return "No assessment scope is active.", None
        cur.resume()
        return f"Budget reset: {cur.usage()}", "the user reset the assessment budget; network tools work again"
    if sub == "init":
        if path is None:
            return "No SCOPE_FILE is configured.", None
        if Path(path).exists():
            return f"{path} already exists; edit it, then /scope reload.", None
        Path(path).write_text(EXAMPLE, encoding="utf-8")
        return f"Wrote an example scope to {path}. Edit it (targets, active = true), then /scope reload.", None
    return "Usage: /scope [show | reload | on | off | resume | init]", None
