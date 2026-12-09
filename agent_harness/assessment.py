"""The assessment record: a durable testing workflow kept OUTSIDE the conversation (it survives context trimming).

hypothesis -> test -> control -> evidence -> reproduction -> retest, per finding, plus endpoint/role/parameter
coverage. Stored as JSON in ASSESSMENTS_DIR (outside the workspace, so file tools can't edit it; only the
assessment tool writes it), one file per assessment (named after the active scope, else "default").

Evidence is produced by the HARNESS, never typed in by the model: `test` and `compare` send the request themselves
(scope, address guard, budget all apply), as a named identity, and store what came back. Whether the stated
expectation was met is computed by the harness too. A finding can only be marked confirmed when
  - a test met its expectation, and a control (another identity or another request) met its own, and
  - the harness re-sends both right then and they still behave the same (the reproduction),
otherwise it stays open with the reason. `retest` repeats every test later and flags anything that changed.

Identities are "anonymous" (no cookies) and every saved login profile (browser_handoff, or one prepared for a lab):
the profile's cookies for the request's host and path are sent; their values are hidden everywhere.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

STATUSES = ("open", "testing", "confirmed", "refuted", "inconclusive", "needs-retest")
INVENTORY_STATUSES = ("pending", "explored", "deferred", "blocked")
_ROBOTS_LINE = re.compile(r"^\s*(dis)?allow\s*:\s*(/[^\s#*$?]*)", re.IGNORECASE | re.MULTILINE)
_PATH_IN_TEXT = re.compile(r"""(?:href|src|action)\s*=\s*["']?(/[A-Za-z0-9._~\-/]+)|["'](/(?:[A-Za-z0-9._~\-]+/)+[A-Za-z0-9._~\-]*)["']""")
_SKIP_EXT = (".css", ".js", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".woff", ".woff2", ".map", ".txt")


_ENDPOINT_IN_TEXT = re.compile(r"""["'`](/(?:[A-Za-z0-9._~\-]+/)+[A-Za-z0-9._~\-]*)["'`]""")


def candidate_endpoints(text: str, limit: int = 60) -> list[str]:
    """Endpoint paths named in code or data (JavaScript bundles, JSON): quoted absolute paths with more than one
    segment, e.g. "/api/v2/invoices/" or "/api/v2/internal/config". Static files are skipped."""
    out: list[str] = []
    for m in _ENDPOINT_IN_TEXT.finditer(text or ""):
        path = m.group(1)
        if path.startswith("//") or path.lower().endswith(_SKIP_EXT) or path in out:
            continue
        out.append(path)
        if len(out) >= limit:
            break
    return out


def spec_endpoints(text: str) -> list[tuple[str, str]]:
    """(METHOD, path template) from an OpenAPI 3 / Swagger 2 document, or [] if `text` isn't one."""
    try:
        doc = json.loads(text)
    except ValueError:
        return []
    if not isinstance(doc, dict) or not isinstance(doc.get("paths"), dict) or not (doc.get("openapi") or doc.get("swagger")):
        return []
    base = str(doc.get("basePath") or "").rstrip("/")
    out = []
    for path, ops in doc["paths"].items():
        if not isinstance(ops, dict):
            continue
        templ = base + re.sub(r"\{[^}/]+\}", "{id}", str(path))
        for method in ops:
            if method.lower() in ("get", "post", "put", "patch", "delete", "head", "options"):
                out.append((method.upper(), templ))
    return out


def candidate_roots(text: str) -> list[tuple[str, str]]:
    """(root, how found) path prefixes worth exploring, from robots.txt rules and paths in pages/JSON. A root is
    the first path segment as a directory ("/admin/"), so each area of a site is one candidate."""
    found: dict[str, str] = {}
    for m in _ROBOTS_LINE.finditer(text or ""):
        path = m.group(2)
        root = "/" + path.strip("/").split("/", 1)[0] + "/" if path.strip("/") else ""
        if root:
            found.setdefault(root, "robots.txt " + ("disallow" if m.group(1) else "allow"))
    for m in _PATH_IN_TEXT.finditer(text or ""):
        path = m.group(1) or m.group(2) or ""
        if path.startswith("//") or path.lower().endswith(_SKIP_EXT):
            continue
        # An area is a directory: a path with more than one segment, or one ending in "/". A single-segment link
        # (/search, /login) is an endpoint, not an area to sweep.
        if path.count("/") < 2 and not (path.endswith("/") and len(path) > 1):
            continue
        seg = path.strip("/").split("/", 1)[0]
        if seg and "." not in seg and len(seg) <= 40:
            found.setdefault(f"/{seg}/", "link or path in a response")
    return sorted(found.items())
KINDS = ("test", "control", "comparison", "reproduction", "retest")
BODY_EXCERPT = 4000
_ID_SEGMENT = re.compile(r"^(\d+|[0-9a-fA-F-]{16,}|[0-9a-fA-F]{8}-[0-9a-fA-F-]+)$")


class AssessmentError(Exception):
    pass


def endpoint_of(method: str, url: str) -> str:
    """'GET /api/orders/{id}': numeric and id-like path segments become {id}."""
    path = urlsplit(url).path or "/"
    segs = ["{id}" if _ID_SEGMENT.match(s) or (s.startswith("{") and s.endswith("}")) else s
            for s in path.split("/")]
    return f"{method.upper()} {'/'.join(segs) or '/'}"


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (name or "default").lower()).strip("-")[:60] or "default"


# ---- identities --------------------------------------------------------------------------------------------------

def identity_cookies(cfg, identity: str, url: str) -> tuple[dict, list[str]]:
    """(headers to add, secret values) for `identity` at `url`."""
    if identity in ("", "anonymous", None):
        return {}, []
    from . import profiles
    try:
        state, _ = profiles.load_full(cfg.profiles_dir, identity)
    except profiles.ProfileError as e:
        raise AssessmentError(f"unknown identity {identity!r}: {e}. Identities are 'anonymous' and saved login "
                              f"profiles ({', '.join(profiles.list_names(cfg.profiles_dir)) or 'none saved'})")
    expired_for_host = False
    parts = urlsplit(url)
    host, path, now = (parts.hostname or "").lower(), parts.path or "/", time.time()
    pairs, secrets = [], []
    for c in state.get("cookies", []):
        domain = (c.get("domain") or "").lstrip(".").lower()
        if not (host == domain or host.endswith("." + domain)):
            continue
        if not path.startswith(c.get("path") or "/"):
            continue
        if c.get("secure") and parts.scheme != "https":
            continue
        if (c.get("expires") or -1) > 0 and c["expires"] < now:
            expired_for_host = True
            continue
        pairs.append(f"{c['name']}={c['value']}")
        if len(str(c.get("value", ""))) >= 4:
            secrets.append(str(c["value"]))
    if not pairs:
        why = "its saved session has expired" if expired_for_host else f"it has no session cookies for {host}"
        raise AssessmentError(refresh_message(identity, why))
    return {"Cookie": "; ".join(pairs)}, secrets


def refresh_message(identity: str, why: str = "") -> str:
    return (f"Identity {identity} needs refresh" + (f" ({why})" if why else "") + ". Ask the user for a "
            "browser_handoff to sign in again and save it; credential guessing is disabled, so don't try to log in.")


# ---- the store ---------------------------------------------------------------------------------------------------

class Store:
    def __init__(self, path: Path, name: str):
        self.path = Path(path)
        self.name = name
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                raise AssessmentError(f"assessment record {self.path} is unreadable: {e}")
        else:
            self.data = {"name": name, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "hypotheses": [], "tests": [],
                         "evidence": [], "coverage": {}}

    @classmethod
    def open(cls, cfg) -> "Store":
        from . import scope
        active = scope.active()
        name = active.name if active is not None and active.name else "default"
        base = Path(getattr(cfg, "assessments_dir", None) or Path(cfg.workspace).parent / "assessments")
        base.mkdir(parents=True, exist_ok=True)
        os.chmod(base, 0o700)
        return cls(base / f"{slug(name)}.json", name)

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=1)
        os.replace(tmp, self.path)

    # ---- records ----
    def _next(self, key: str, prefix: str) -> str:
        return f"{prefix}{len(self.data[key]) + 1}"

    def hypothesis(self, hid: str) -> dict:
        for h in self.data["hypotheses"]:
            if h["id"].lower() == str(hid).lower():
                return h
        raise AssessmentError(f"no hypothesis {hid!r} (see assessment action=list)")

    def add_hypothesis(self, title: str, endpoint: str, vuln_class: str, roles: list, parameter: str,
                       rationale: str) -> dict:
        if not title.strip():
            raise AssessmentError("a hypothesis needs a title")
        h = {"id": self._next("hypotheses", "H"), "title": title.strip()[:300], "endpoint": endpoint.strip()[:200],
             "class": vuln_class.strip().lower()[:60], "roles": [str(r) for r in roles][:10],
             "parameter": parameter.strip()[:100], "rationale": rationale.strip()[:1000], "status": "open",
             "summary": "", "tests": [], "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "history": []}
        self.data["hypotheses"].append(h)
        return h

    def add_evidence(self, record: dict) -> dict:
        record["id"] = self._next("evidence", "E")
        self.data["evidence"].append(record)
        return record

    def add_test(self, record: dict) -> dict:
        record["id"] = self._next("tests", "T")
        self.data["tests"].append(record)
        if record.get("hypothesis"):
            self.hypothesis(record["hypothesis"])["tests"].append(record["id"])
        return record

    def test(self, tid: str) -> dict:
        for t in self.data["tests"]:
            if t["id"].lower() == str(tid).lower():
                return t
        raise AssessmentError(f"no test {tid!r}")

    def add_artifact(self, kind: str, label: str, text: str) -> dict:
        """Full tool output kept outside the conversation (runner output), under a stable id R1, R2..."""
        arts = self.data.setdefault("artifacts", [])
        record = {"id": f"R{len(arts) + 1}", "kind": kind, "label": label[:300], "text": text[:200_000],
                  "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        arts.append(record)
        return record

    def artifact(self, rid: str) -> dict:
        for a in self.data.get("artifacts", []):
            if a["id"].lower() == str(rid).lower():
                return a
        raise AssessmentError(f"no artifact {rid!r}")

    def evidence(self, eid: str) -> dict:
        for e in self.data["evidence"]:
            if e["id"].lower() == str(eid).lower():
                return e
        raise AssessmentError(f"no evidence {eid!r}")

    def set_status(self, h: dict, status: str, summary: str = "") -> None:
        h["history"].append({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "from": h["status"], "to": status})
        h["status"] = status
        if summary:
            h["summary"] = summary.strip()[:2000]

    def cover(self, method: str, url: str, identity: str, status: int | None, hypothesis: str | None,
              source: str) -> None:
        key = endpoint_of(method, url)
        row = self.data["coverage"].setdefault(key, {"identities": {}, "params": [], "hypotheses": [], "sources": []})
        if identity:
            row["identities"][identity] = status
        for p, _ in parse_qsl(urlsplit(url).query, keep_blank_values=True):
            if p not in row["params"]:
                row["params"].append(p)
        if hypothesis and hypothesis not in row["hypotheses"]:
            row["hypotheses"].append(hypothesis)
        if source not in row["sources"]:
            row["sources"].append(source)

    # ---- discovery inventory ----
    def note_candidates(self, base_url: str, text: str, in_scope=None) -> list[str]:
        """Add candidate roots seen in `text` (a response from base_url's site). Returns the new ones."""
        parts = urlsplit(base_url)
        origin = f"{parts.scheme}://{parts.netloc}"
        inv = self.data.setdefault("inventory", {})
        new = []
        for root, how in candidate_roots(text):
            url = origin + root
            if url in inv:
                continue
            allowed = True if in_scope is None else in_scope(url)
            inv[url] = {"source": how, "status": "pending" if allowed else "blocked",
                        "note": "" if allowed else "outside the assessment scope (a lead, not authorization)",
                        "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
            if allowed:
                new.append(url)
        return new

    def note_endpoints(self, base_url: str, text: str, in_scope=None, source: str = "response") -> int:
        """Endpoints named in a response (JS bundle, JSON, OpenAPI spec) go into coverage as untested. An OpenAPI
        document adds its methods too. Returns how many are new."""
        parts = urlsplit(base_url)
        origin = f"{parts.scheme}://{parts.netloc}"
        found = [(m, p, "spec") for m, p in spec_endpoints(text)]
        if not found:
            found = [("ANY", p, source) for p in candidate_endpoints(text)]
        new = 0
        for method, path, src in found:
            url = origin + path
            if in_scope is not None and not in_scope(url):
                continue
            key = endpoint_of(method, url)
            if key not in self.data["coverage"]:
                new += 1
            self.cover(method, url, "", None, None, src)
        return new

    def mark_explored(self, url_prefix: str, how: str) -> None:
        inv = self.data.setdefault("inventory", {})
        key = url_prefix if url_prefix.endswith("/") else url_prefix + "/"
        row = inv.setdefault(key, {"source": "explored directly", "status": "pending", "note": "", "time": ""})
        row["status"], row["note"] = "explored", how[:200]

    def set_inventory(self, url: str, status: str, note: str) -> None:
        inv = self.data.setdefault("inventory", {})
        key = url if url.endswith("/") else url + "/"
        if key not in inv:
            raise AssessmentError(f"{url!r} isn't in the inventory; candidates: " + ", ".join(list(inv)[:8]))
        if status not in INVENTORY_STATUSES:
            raise AssessmentError(f"status must be one of {', '.join(INVENTORY_STATUSES)}")
        if status in ("deferred", "blocked") and not note.strip():
            raise AssessmentError("say why (note)")
        inv[key]["status"], inv[key]["note"] = status, note.strip()[:300]

    def pending_candidates(self) -> list[str]:
        """Pending roots, robots.txt ones first (they name areas the site doesn't link to)."""
        inv = self.data.get("inventory", {})
        rows = [(0 if v["source"].startswith("robots") else 1, k) for k, v in inv.items() if v["status"] == "pending"]
        return [k for _, k in sorted(rows)]

    def unfinished(self, can_discover: bool = False) -> list[str]:
        """What an assessment still lacks before it can honestly be reported as finished."""
        items = []
        pending = self.pending_candidates()
        if pending:
            items.append("unexplored areas in the discovery inventory: " + ", ".join(pending[:10])
                         + ". Explore each (assessment action=discover with no url takes the next one; or test "
                           "endpoints under it), or defer it with a reason (action=inventory, url, status=deferred, "
                           "note)")
        for h in self.data["hypotheses"]:
            if h["status"] in ("open", "testing", "needs-retest"):
                items.append(f"{h['id']} [{h['status']}] {h['title']}: run its test and control, then conclude it")
        rows = [k for k, v in self.data["coverage"].items() if not v["hypotheses"] and not v.get("reviewed")]
        if rows:
            items.append("endpoints with no hypothesis yet: " + ", ".join(rows[:12]) + (" ..." if len(rows) > 12 else "")
                         + ". Record a hypothesis for each one worth testing, or mark it reviewed (assessment "
                           "action=reviewed, endpoint='GET /path', note='why it needs no test')")
        single = self.single_identity_endpoints()
        if single:
            items.append("tested with only one identity: " + ", ".join(single[:8]) + ". Where access could differ "
                         "between accounts, repeat the test as another identity (or use compare)")
        if can_discover and not self.data.get("discovery") and not pending:
            items.append("no discovery sweep yet: paths that nothing links to (e.g. under prefixes robots.txt "
                         "disallows) are only found with assessment action=discover (one prefix, a saved identity)")
        return items

    def single_identity_endpoints(self) -> list[str]:
        """Endpoints that have a hypothesis but were only ever requested as one identity (cross-user untested)."""
        out = []
        for k, v in self.data["coverage"].items():
            if v["hypotheses"] and not v.get("reviewed") and len([i for i in v["identities"] if i]) == 1:
                out.append(k)
        return out

    def barriers(self) -> list[str]:
        """Endpoints no identity could get through (every recorded response 401/403/302): functionality that
        couldn't be tested beyond its access check."""
        out = []
        for k, v in self.data["coverage"].items():
            statuses = [s for s in v["identities"].values() if s is not None]
            if statuses and all(s in (401, 403, 302, 303, 307) for s in statuses):
                out.append(f"{k} ({', '.join(f'{i} {s}' for i, s in v['identities'].items())})")
        return out

    def mark_reviewed(self, endpoint: str, note: str) -> None:
        key = " ".join(endpoint.split())
        parts = key.split(" ", 1)
        if len(parts) == 2:
            key = f"{parts[0].upper()} {parts[1]}"
        if key not in self.data["coverage"]:
            raise AssessmentError(f"{endpoint!r} isn't in coverage; endpoints look like "
                                  + ", ".join(list(self.data["coverage"])[:6]))
        if not note.strip():
            raise AssessmentError("say briefly why this endpoint needs no test (note)")
        self.data["coverage"][key]["reviewed"] = note.strip()[:300]

    # ---- views ----
    def summary_text(self, limit: int = 1500) -> str:
        hs = self.data["hypotheses"]
        if not hs and not self.data["coverage"] and not self.data.get("inventory"):
            return ""
        lines = [f"ASSESSMENT RECORD '{self.name}' (kept by the harness outside this conversation; use the assessment "
                 "tool to read or extend it):"]
        for h in hs:
            lines.append(f"- {h['id']} [{h['status']}] {h['title']} ({h['endpoint'] or 'no endpoint'}; "
                         f"{len(h['tests'])} test(s))")
        cov = self.data["coverage"]
        untested = [k for k, v in cov.items() if not v["hypotheses"] and not v.get("reviewed")]
        lines.append(f"Coverage: {len(cov)} endpoint(s) seen, {len(untested)} with no hypothesis yet.")
        pending = self.pending_candidates()
        if pending:
            lines.append("Unexplored areas (discovery inventory): " + ", ".join(pending[:8]))
        found = [k for k in untested if "discovery" in cov[k]["sources"]]
        if found:
            lines.append("Discovered but untested: " + ", ".join(found[:10]) + (" ..." if len(found) > 10 else ""))
        text = "\n".join(lines)
        return text if len(text) <= limit else text[:limit] + "\n... (assessment action=list for all)"


def expectation_met(expect: dict | None, status: int, body: str) -> tuple[str, list[str]]:
    """('met' | 'not met' | 'no expectation', reasons) for a response against what the model predicted."""
    if not expect:
        return "no expectation", []
    reasons = []
    want = expect.get("status")
    if want is not None:
        allowed = want if isinstance(want, list) else [want]
        try:
            allowed = [int(x) for x in allowed]
        except (TypeError, ValueError):
            raise AssessmentError("expect.status must be a status code or a list of them")
        if status not in allowed:
            reasons.append(f"status {status}, expected {allowed}")
    if expect.get("contains") is not None and str(expect["contains"]) not in body:
        reasons.append(f"body does not contain {str(expect['contains'])[:80]!r}")
    if expect.get("not_contains") is not None and str(expect["not_contains"]) in body:
        reasons.append(f"body contains {str(expect['not_contains'])[:80]!r}")
    unknown = set(expect) - {"status", "contains", "not_contains"}
    if unknown:
        raise AssessmentError(f"unknown expectation key(s): {', '.join(sorted(unknown))} (use status, contains, "
                              "not_contains)")
    return ("met" if not reasons else "not met"), reasons


def body_digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()[:16]
