"""assessment / assessment_view tools: the durable testing workflow (see agent_harness/assessment.py)."""
from __future__ import annotations

import os
import shlex
import time

from ..assessment import (BODY_EXCERPT, AssessmentError, Store, body_digest, endpoint_of, expectation_met,
                          identity_cookies, refresh_message)
from .base import Tool, ToolContext, ToolError, hide_secrets_in, truncate_middle, wrap_untrusted

import json as _json
import re as _re
from pathlib import Path

RESOLVER = None   # tests replace these two (DNS and HTTP transport)
DISCOVER_DEFAULT = "/opt/wordlists/common.txt"
DISCOVER_DEFAULT_LINES = 4751
DISCOVER_EXTRA = 100        # calibration requests and slack on top of the wordlist
DISCOVER_TIMEOUT = 420
_SAFE_PREFIX = _re.compile(r"^https?://[A-Za-z0-9.\-]+(:\d+)?(/[A-Za-z0-9._~\-/%]*)?/$")
# A workspace wordlist's path goes into the ffuf command line: shell-safe characters only (and it's quoted too).
_SAFE_WORDLIST = _re.compile(r"[A-Za-z0-9._/-]+")
CLIENT = None
MAX_COMPARE = 6
MAX_REPRODUCE = 6
MAX_STEPS = 8
POC_TEMPLATE = Path(__file__).resolve().parent.parent / "runner_tools" / "poc_template.py"
_VAR = _re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _store(ctx: ToolContext) -> Store:
    try:
        return Store.open(ctx.cfg)
    except AssessmentError as e:
        raise ToolError(str(e))


def _hide(text: str, secrets: list[str]) -> str:
    return hide_secrets_in(text, secrets) if secrets and text else text


def _request_args(req) -> tuple[str, str, dict, str | None]:
    if not isinstance(req, dict) or not req.get("url"):
        raise ToolError('request must be an object like {"method": "GET", "url": "https://...", "headers": {}, '
                        '"body": null}')
    headers = req.get("headers") or {}
    if not isinstance(headers, dict):
        raise ToolError("request.headers must be an object")
    body = req.get("body")
    return (req.get("method") or "GET").upper(), str(req["url"]), {str(k): str(v) for k, v in headers.items()}, \
        (None if body is None else str(body))


def _send(ctx: ToolContext, store: Store, identity: str, req: dict, source: str) -> tuple[dict, str, list[str]]:
    """Send `req` as `identity`; store and return (evidence, body text, secrets to hide)."""
    from .web import send_request
    method, url, headers, body = _request_args(req)
    try:
        extra, secrets = identity_cookies(ctx.cfg, identity or "anonymous", url)
    except AssessmentError as e:
        raise ToolError(str(e))
    if extra:  # the identity's own session replaces any Cookie the model wrote
        headers = {k: v for k, v in headers.items() if k.lower() != "cookie"}
        headers.update(extra)
    if secrets and ctx.log is not None and hasattr(ctx.log, "add_secrets"):
        ctx.log.add_secrets(secrets)
    kwargs = {"scope_kind": "agent"}
    if RESOLVER is not None:
        kwargs["resolver"] = RESOLVER
    if CLIENT is not None:
        kwargs["client"] = CLIENT
    result = send_request(method, url, headers, body, **kwargs)
    text = result.body.decode(result.encoding or "utf-8", errors="replace")
    shown_headers = {k: (f"[{identity} session cookies]" if k.lower() == "cookie" and extra else _hide(v, secrets))
                     for k, v in headers.items()}
    evidence = store.add_evidence({
        "source": source, "identity": identity or "anonymous", "method": method, "url": url,
        "req_headers": shown_headers, "req_body": _hide(body or "", secrets)[:2000],
        "status": result.status, "resp_headers": {k: _hide(v, secrets) for k, v in result.headers.items()},
        "body_excerpt": _hide(text[:BODY_EXCERPT], secrets), "body_sha256": body_digest(result.body),
        "size": len(result.body), "truncated": result.truncated, "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    store.cover(method, url, identity or "anonymous", result.status, None, source)
    note_candidates(store, url, text)
    return evidence, text, secrets


def _in_scope(candidate: str) -> bool:
    from .. import scope
    try:
        scope.enforce(candidate, "agent", count=False)
        return True
    except scope.ScopeError:
        return False


def note_candidates(store: Store, url: str, text: str) -> list[str]:
    """Record what a response from an in-scope site reveals: candidate areas into the discovery inventory, and
    endpoints named in it (JavaScript, JSON, an OpenAPI spec) into coverage as untested."""
    new = store.note_candidates(url, text, _in_scope)
    store.note_endpoints(url, text, _in_scope)
    return new


def _run_test(ctx, store, h, kind, identity, req, expect, note, source="harness request") -> tuple[dict, str, list]:
    evidence, text, secrets = _send(ctx, store, identity, req, source)
    try:
        outcome, reasons = expectation_met(expect, evidence["status"], text)
    except AssessmentError as e:
        raise ToolError(str(e))
    method, url, headers, body = _request_args(req)
    test = store.add_test({"hypothesis": h["id"] if h else None, "kind": kind, "identity": identity or "anonymous",
                           "request": {"method": method, "url": url,
                                       "headers": {k: v for k, v in headers.items() if k.lower() != "cookie"},
                                       "body": body},
                           "expect": expect or {}, "outcome": outcome, "reasons": reasons, "note": (note or "")[:500],
                           "evidence": [evidence["id"]], "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    if h:
        store.cover(method, url, identity or "anonymous", evidence["status"], h["id"], source)
        if h["status"] == "open":
            store.set_status(h, "testing")
    return test, text, secrets


def _substitute(value, found: dict):
    if isinstance(value, str):
        return _VAR.sub(lambda m: str(found[m.group(1)]) if m.group(1) in found else m.group(0), value)
    if isinstance(value, dict):
        return {k: _substitute(v, found) for k, v in value.items()}
    return value


def _capture(spec: dict | None, text: str) -> dict:
    """Values a step hands to later steps: {"note_id": "id"} (JSON path, dots for nesting) or {"x": "re:pattern"}."""
    out = {}
    for name, how in (spec or {}).items():
        how = str(how)
        if how.startswith("re:"):
            try:
                m = _re.search(how[3:], text)
            except _re.error as e:
                raise ToolError(f"capture {name}: bad regular expression: {e}")
            if m:
                out[name] = m.group(1) if m.groups() else m.group(0)
            continue
        try:
            cur = _json.loads(text)
        except ValueError:
            continue
        for part in how.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
                cur = cur[int(part)]
            else:
                cur = None
                break
        if cur is not None and not isinstance(cur, (dict, list)):
            out[name] = cur
    return out


def _run_steps(ctx, store, h, kind, steps, note, source="harness request") -> tuple[dict, str, list]:
    """A multi-step, multi-identity experiment: each step has its own identity, request, optional expect and
    capture; captured values fill {name} in later steps. Re-running it re-creates its own preconditions (a clean
    state): that is how reproduction and retest work for state-changing tests."""
    if not isinstance(steps, list) or not steps or len(steps) > MAX_STEPS:
        raise ToolError(f"steps must be a list of 1 to {MAX_STEPS} steps, each {{identity, request, expect?, capture?}}")
    found, evidence_ids, reasons, outcomes, all_secrets, texts, clean = {}, [], [], [], [], [], []
    for i, step in enumerate(steps, 1):
        if not isinstance(step, dict):
            raise ToolError(f"step {i} must be an object {{identity, request, expect?, capture?}}")
        who = str(step.get("identity") or "anonymous")
        req = _substitute(step.get("request"), found)
        unresolved = _VAR.findall(_json.dumps(req)) if req else []
        if unresolved:
            raise ToolError(f"step {i}: {{{unresolved[0]}}} wasn't captured by an earlier step")
        evidence, text, secrets = _send(ctx, store, who, req, source)
        evidence_ids.append(evidence["id"])
        all_secrets += secrets
        texts.append(text)
        got = _capture(step.get("capture"), text)
        missing = sorted(set(step.get("capture") or {}) - set(got))
        if missing:
            reasons.append(f"step {i}: couldn't capture {', '.join(missing)}")
            outcomes.append("not met")
        found.update(got)
        if step.get("expect"):
            try:
                outcome, why = expectation_met(step["expect"], evidence["status"], text)
            except AssessmentError as e:
                raise ToolError(f"step {i}: {e}")
            outcomes.append(outcome)
            reasons += [f"step {i}: {r}" for r in why]
        method, url, headers, body = _request_args(req)
        if h:
            store.cover(method, url, who, evidence["status"], h["id"], source)
        template = step.get("request") or {}
        clean.append({"identity": who, "request": {
            "method": (template.get("method") or "GET").upper(), "url": str(template.get("url") or ""),
            "headers": {k: v for k, v in (template.get("headers") or {}).items() if str(k).lower() != "cookie"},
            "body": template.get("body")}, "expect": step.get("expect") or {}, "capture": step.get("capture") or {}})
    outcome = "no expectation" if not outcomes else ("met" if all(o == "met" for o in outcomes) else "not met")
    identities = ",".join(dict.fromkeys(s["identity"] for s in clean))
    test = store.add_test({"hypothesis": h["id"] if h else None, "kind": kind, "identity": identities,
                           "steps": clean, "request": clean[-1]["request"], "expect": clean[-1]["expect"],
                           "outcome": outcome, "reasons": reasons, "note": (note or "")[:500],
                           "evidence": evidence_ids, "captured": {k: str(v)[:100] for k, v in found.items()},
                           "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    if h and h["status"] == "open":
        store.set_status(h, "testing")
    return test, texts[-1], all_secrets


def _signature(t: dict) -> str:
    """What a test actually does (every step's identity and request), to tell a control apart from the test."""
    steps = t.get("steps") or [{"identity": t["identity"], "request": t["request"]}]
    return _json.dumps([[s.get("identity"), s.get("request")] for s in steps], sort_keys=True)


def _rerun(ctx, store, h, kind, t, note):
    """Run a recorded test again (a sequence from its first step, so its preconditions are re-created)."""
    if t.get("steps"):
        return _run_steps(ctx, store, h, kind, t["steps"], note)
    return _run_test(ctx, store, h, kind, t["identity"], t["request"], t["expect"], note)


def _line(t: dict, e: dict) -> str:
    why = f" ({'; '.join(t['reasons'])})" if t.get("reasons") else ""
    steps = f"{len(t['steps'])}-step sequence as {t['identity']}, last step " if t.get("steps") else f"as {t['identity']}: "
    return (f"{t['id']} {t['kind']} {steps}{e['method']} {e['url']} -> {e['status']}, {e['size']:,} bytes, "
            f"sha {e['body_sha256']}; expectation {t['outcome']}{why}. Evidence {', '.join(t['evidence'])}.")


def _merge_browser_coverage(ctx: ToolContext, store: Store) -> None:
    s = getattr(ctx, "browser", None)
    if s is None or not getattr(s, "exchanges", None):
        return
    start = ctx.coverage_seen
    who = getattr(s, "profile_name", "") or "browser"
    for ex in s.exchanges[start:]:
        if ex.get("type") in ("document", "xhr", "fetch", "replay", "compare") or ex.get("main"):
            store.cover(ex["method"], ex["url"], who, ex.get("status"), None, "browser")
        body = ex.get("body")
        if body and len(body) < 2_000_000 and (ex.get("type") in ("document", "xhr", "fetch", "script")
                                               or "javascript" in (ex.get("content_type") or "")):
            note_candidates(store, ex["url"], body.decode("utf-8", errors="replace"))  # incl. JS bundles
    ctx.coverage_seen = len(s.exchanges)


def _reproduce(ctx, store, h, tests) -> list[str]:
    """Re-send each test now (as its identity); returns failures. Recorded as reproduction tests."""
    failures = []
    for t in tests[:MAX_REPRODUCE]:
        rt, _, _ = _rerun(ctx, store, h, "reproduction", t, f"reproduction of {t['id']}")
        if rt["outcome"] != "met":
            failures.append(f"{t['id']} ({t['kind']} as {t['identity']}) no longer behaves as expected: "
                            f"{'; '.join(rt['reasons'])} (now {rt['id']})")
    return failures


def _poc(ctx: ToolContext, store: Store, h: dict, test: dict, control: dict) -> str:
    """Write a minimal, standalone proof of concept for the confirmed test and its control (reports/poc/), then run
    each in the isolated runner as an independent reproduction (a different client from the harness's own). Returns
    a sentence for the model; it starts with "NOT" if a PoC ran and didn't reproduce."""
    from .files import open_dir_chain
    from .netrun import execute
    template = POC_TEMPLATE.read_text(encoding="utf-8")
    written, results = [], []
    for t in (test, control):
        steps = t.get("steps") or [{"identity": t["identity"], "request": t["request"], "expect": t["expect"],
                                    "capture": {}}]
        title = f"{h['id']} ({t['kind']} {t['id']}): {h['title']}"
        lines_out = []
        for line in template.splitlines():
            if line.startswith('TITLE = ""'):
                line = f"TITLE = {title!r}"
            elif line.startswith("STEPS = []"):   # whole line (it carries a comment); JSON parsed at run time
                line = f"STEPS = json.loads({_json.dumps(steps, indent=1)!r})"
            lines_out.append(line)
        source = "\n".join(lines_out) + "\n"
        name = f"{h['id']}-{t['id']}.py"
        dfd = open_dir_chain(ctx.cfg.workspace, ["reports", "poc"], create=True)
        try:
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644, dir_fd=dfd)
        finally:
            os.close(dfd)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(source)
        written.append(f"reports/poc/{name}")
        identities = sorted({s.get("identity") or "anonymous" for s in steps} - {"anonymous"})
        if not ctx.cfg.shell_sandbox:
            results.append((name, None, "the runner sandbox is unavailable"))
            continue
        try:
            r = execute(ctx, f"python3 reports/poc/{name}", max_requests=len(steps) + 5, concurrency=2, timeout=60,
                        identities=identities, label="poc", discovery=False)
        except ToolError as e:
            results.append((name, None, str(e)[:200]))
            continue
        results.append((name, r["code"] == 0 and "REPRODUCED" in r["text"] and "NOT REPRODUCED" not in r["text"],
                        r["text"].strip().splitlines()[-1] if r["text"].strip() else f"exit {r['code']}"))
    h["poc"] = {"files": written, "results": [{"file": n, "reproduced": ok, "detail": d} for n, ok, d in results]}
    failed = [f"{n}: {d}" for n, ok, d in results if ok is False]
    if failed:
        return "NOT " + "; ".join(failed)
    ran = [n for n, ok, _ in results if ok]
    skipped = [f"{n} ({d})" for n, ok, d in results if ok is None]
    return (f"Proof of concept: {', '.join(written)}" + (f"; reproduced in the isolated runner ({', '.join(ran)})"
                                                         if ran else "") + (f"; not run: {', '.join(skipped)}" if skipped else "") + ".")


def _discover(ctx: ToolContext, store: Store, args: dict) -> str:
    """One bounded discovery sweep (ffuf, auto-calibrated) of one URL prefix as one identity, inside the isolated
    runner. Hits go into coverage as untested endpoints."""
    from .. import scope
    from .netrun import execute, pinned_tool_binds, verification_reserve
    url = str(args.get("url") or "").strip()
    if not url:  # take the next unexplored area from the inventory
        pending = store.pending_candidates()
        if not pending:
            raise ToolError("discover needs url (a prefix ending in '/'): the discovery inventory has no unexplored "
                            "areas left")
        url = pending[0]
    if url and not url.endswith("/"):
        url += "/"
    if not _SAFE_PREFIX.match(url):
        raise ToolError("discover needs url: an http(s) URL prefix ending in '/', e.g. https://app.test/admin/ "
                        "(letters, digits and ._~-/% only)")
    identity = str(args.get("identity") or "anonymous")
    if ctx.confirm_phase:
        raise ToolError("confirmation phase: the remaining steps are reserved for testing and concluding recorded "
                        "hypotheses; no more discovery sweeps in this turn.")
    try:
        scope.enforce(url, "agent", count=False)
    except scope.ScopeError as e:
        raise ToolError(f"Blocked: {e}")
    _, available, _ = pinned_tool_binds(getattr(ctx.cfg, "tools_dir", None))
    if "ffuf" not in available:
        raise ToolError("discover needs ffuf (the pinned copy in TOOLS_DIR); it isn't available")
    wordlist = str(args.get("wordlist") or "common")
    if wordlist == "common":
        if DISCOVER_DEFAULT not in available:
            raise ToolError("the pinned common.txt wordlist isn't available")
        wl_path, lines = DISCOVER_DEFAULT, DISCOVER_DEFAULT_LINES
    else:
        from .files import _read_bytes, split_relative
        if not _SAFE_WORDLIST.fullmatch(wordlist):
            raise ToolError("wordlist must be 'common' or a workspace file whose path uses only letters, digits and "
                            "._-/ (rename the file)")
        try:
            parts = split_relative(wordlist)
            got = _read_bytes(ctx, parts)  # workspace only, no symlinks or hard links
        except ToolError as e:
            raise ToolError(f"wordlist must be 'common' or a file in the workspace: {e}")
        wl_path = str(Path(ctx.cfg.workspace).joinpath(*parts))
        lines = got[0].count(b"\n") + 1
    key = f"{identity} {url} {wordlist}"
    done = [d for d in store.data.setdefault("discovery", []) if d["key"] == key]
    if done and not args.get("force"):
        prior = done[-1]
        return (f"Already swept {url} as {identity} with {wordlist} ({prior['requests']} requests): "
                + (", ".join(f"{h['status']} {h['url']}" for h in prior["hits"]) or "no hits")
                + ". Pass force=true to sweep again.")
    need = lines + DISCOVER_EXTRA
    active = scope.active()
    if active is not None and active.max_requests:
        left = active.max_requests - active.requests - verification_reserve(active.max_requests)
        if active.discovery_cap():
            left = min(left, active.discovery_cap() - active.discovery_requests)
        if left < need:
            raise ToolError(f"a sweep with {wordlist} needs about {need} requests, but only {max(left, 0)} are left "
                            "before the verification reserve. Verify the leads you have instead, or use a smaller "
                            "wordlist from the workspace.")
    cmd = f"ffuf -u {shlex.quote(url + 'FUZZ')} -w {shlex.quote(wl_path)} -ac -mc all -json -s"
    if identity != "anonymous":
        cmd += ' -H "Cookie: $ULTRON_COOKIE"'
    r = execute(ctx, cmd, max_requests=need, concurrency=10, timeout=DISCOVER_TIMEOUT,
                identity="" if identity == "anonymous" else identity, label="discover")
    hits, bad = [], 0
    for line in r["text"].splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            rec = _json.loads(line)
        except ValueError:
            bad += 1
            continue
        if rec.get("url"):
            hits.append({"url": rec["url"], "status": rec.get("status"), "length": rec.get("length")})
    for h in hits:
        store.cover("GET", h["url"], identity, h["status"], None, "discovery")
    store.mark_explored(url, f"swept with {wordlist} as {identity}: {len(hits)} hit(s)")
    used = r["egress"].used
    store.data["discovery"].append({"key": key, "url": url, "identity": identity, "wordlist": wordlist,
                                    "hits": hits, "requests": used, "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    store.save()
    refused = r["egress"].refused
    lines_out = [f"Discovery of {url} as {identity} with {wordlist}: {len(hits)} path(s) stood out ({used} requests; "
                 "responses that look like a random path were filtered by calibration)."]
    lines_out += [f"  {h['status']}  {h['url']}  ({h['length']} bytes)" for h in hits[:60]]
    if hits:
        lines_out.append("They are in coverage as untested endpoints: test each one (hypothesis, test, control).")
    else:
        lines_out.append("Nothing stood out. If the site answers the same way to everything without a session "
                         "(e.g. 401), sweep again with identity=<a saved login>.")
    if r["timed_out"]:
        lines_out.append(f"The sweep hit its {DISCOVER_TIMEOUT}s limit, so it may be incomplete.")
    if refused:
        lines_out.append(f"{len(refused)} request(s) were refused by the harness, e.g. {refused[0][1][:200]}")
    if bad:
        lines_out.append(f"({bad} output line(s) couldn't be read; the output may have been truncated.)")
    return "\n".join(lines_out)


def _identities(ctx: ToolContext) -> str:
    """Which identities exist and whether each session still works (no secrets shown)."""
    from .. import profiles, scope
    from .web import send_request
    active = scope.active()
    roles = dict(active.identities) if active is not None else {}
    names = list(roles) or profiles.list_names(ctx.cfg.profiles_dir)
    check = active.session_check if active is not None else ""
    probe = check or (f"{active.targets[0].scheme}://{active.targets[0].host}:{active.targets[0].port}/"
                      if active is not None and active.targets else "")
    rows = ["anonymous: no session (always available)"]
    for name in names:
        role = f" ({roles[name]})" if name in roles else ""
        if not probe:
            rows.append(f"{name}{role}: no target to check against")
            continue
        try:
            headers, secrets = identity_cookies(ctx.cfg, name, probe)
        except AssessmentError as e:
            rows.append(f"{name}{role}: NEEDS REFRESH. {e}")
            continue
        if not check:
            rows.append(f"{name}{role}: session cookies present (no session_check in the scope to confirm they work)")
            continue
        kwargs = {"scope_kind": "agent"}
        if RESOLVER is not None:
            kwargs["resolver"] = RESOLVER
        if CLIENT is not None:
            kwargs["client"] = CLIENT
        try:
            res = send_request("GET", check, headers, None, **kwargs)
        except ToolError as e:
            rows.append(f"{name}{role}: could not check ({e})")
            continue
        if 200 <= res.status < 300:
            rows.append(f"{name}{role}: OK (session check {res.status})")
        else:
            rows.append(f"{name}{role}: NEEDS REFRESH. " + refresh_message(name, f"session check returned {res.status}"))
    try:  # remembered for the report's "couldn't test" section
        store = Store.open(ctx.cfg)
        store.data["identity_status"] = {r.split(":", 1)[0].split(" (")[0]: r.split(":", 1)[1].strip()[:200]
                                         for r in rows}
        store.save()
    except Exception:
        pass
    return "Identities:\n" + "\n".join(f"- {r}" for r in rows)


def _register(ctx: ToolContext, store: Store, name: str) -> str:
    """Create a test account through the scope's registration endpoint with credentials the harness generates and
    keeps (the model never sees them); the session the app returns becomes a saved identity."""
    import secrets as _secrets
    from urllib.parse import urlencode
    from .. import profiles, scope
    from .web import send_request
    active = scope.active()
    reg = active.registration if active is not None else {}
    if not reg:
        raise ToolError("registration is off in this assessment scope (SCOPE.toml registration = {...}); use the "
                        "identities listed, or ask the user")
    if active.registrations_used >= reg["max_accounts"]:
        raise ToolError(f"the scope allows {reg['max_accounts']} registered account(s), all used")
    name = name or f"reg{active.registrations_used + 1}"
    if not _re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,30}", name):
        raise ToolError("name must be a short identifier (letters, digits, _ or -)")
    if name in profiles.list_names(ctx.cfg.profiles_dir):
        raise ToolError(f"an identity named {name!r} already exists")
    username = f"ultron_{_secrets.token_hex(4)}"
    password = _secrets.token_urlsafe(18)
    values = {"username": username, "password": password, "email": f"{username}@{reg['email_domain']}"}
    fields = {form_name: values[k] for k, form_name in reg["fields"].items() if k in values}
    method, rule = reg["endpoint"]
    url = f"{rule.scheme}://{rule.host}:{rule.port}/" + "/".join(rule.path)
    if reg["format"] == "json":
        body, headers = _json.dumps(fields), {"Content-Type": "application/json"}
    else:
        body, headers = urlencode(fields), {"Content-Type": "application/x-www-form-urlencoded"}
    if ctx.log is not None and hasattr(ctx.log, "add_secrets"):
        ctx.log.add_secrets([password])
    kwargs = {"scope_kind": "agent", "harness_credential": True}
    if RESOLVER is not None:
        kwargs["resolver"] = RESOLVER
    if CLIENT is not None:
        kwargs["client"] = CLIENT
    res = send_request(method or "POST", url, headers, body, **kwargs)
    active.registrations_used += 1
    cookies = []
    for raw in res.set_cookies:
        pair = raw.split(";", 1)[0]
        cname, _, cvalue = pair.partition("=")
        if cname.strip() and cvalue:
            cookies.append({"name": cname.strip(), "value": cvalue.strip(), "domain": rule.host, "path": "/",
                            "expires": -1, "httpOnly": "httponly" in raw.lower(), "secure": rule.scheme == "https",
                            "sameSite": "Lax"})
    if ctx.log:
        ctx.log.event("registration", identity=name, status=res.status, session=bool(cookies))
    if not (200 <= res.status < 400) or not cookies:
        return (f"Registration {'failed' if not 200 <= res.status < 400 else 'returned no session'} (HTTP "
                f"{res.status}). This app may need email verification or a separate login, which the harness "
                "doesn't do; the account counts against the scope's limit.")
    if ctx.log is not None and hasattr(ctx.log, "add_secrets"):
        ctx.log.add_secrets([c["value"] for c in cookies if len(c["value"]) >= 4])
    profiles.save(ctx.cfg.profiles_dir, name, {"cookies": cookies, "origins": []}, None)
    active.identities.setdefault(name, "registered test account")
    store.data.setdefault("registered", []).append({"identity": name, "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    store.save()
    return (f"Registered a new test account as identity {name!r} (credentials generated and kept by the harness). "
            f"Use identity={name!r} like the others; {reg['max_accounts'] - active.registrations_used} registration(s) "
            "left in this scope.")


def _report(ctx: ToolContext, store: Store) -> str:
    from .files import open_dir_chain
    d = store.data
    hs = d["hypotheses"]
    confirmed = [h for h in hs if h["status"] == "confirmed"]
    unresolved = [h for h in hs if h["status"] in ("open", "testing", "needs-retest", "inconclusive")]
    refuted = [h for h in hs if h["status"] == "refuted"]
    lines = [f"# Assessment: {store.name}", "", f"Record: {store.path}", "",
             f"{len(confirmed)} confirmed finding(s), {len(unresolved)} unresolved, {len(refuted)} refuted.", ""]

    def detail(h):
        out = [f"### {h['id']} [{h['status']}] {h['title']}", "",
               f"- Endpoint: {h['endpoint'] or '-'}; class: {h['class'] or '-'}; parameter: {h['parameter'] or '-'}",
               f"- Summary: {h['summary'] or '-'}"]
        if h.get("poc"):
            out.append("- Proof of concept: " + ", ".join(
                f"{r['file']} ({'reproduced' if r['reproduced'] else 'not run' if r['reproduced'] is None else 'DID NOT reproduce'})"
                for r in h["poc"]["results"]))
        out.append("")
        for tid in h["tests"]:
            t = store.test(tid)
            out.append(f"- {_line(t, store.evidence(t['evidence'][-1]))}")
        return out + [""]

    lines += ["## Confirmed findings", ""] + ([x for h in confirmed for x in detail(h)] or ["None.", ""])
    lines += ["## Unresolved suspicions (not proven either way)", ""] + (
        [x for h in unresolved for x in detail(h)] or ["None.", ""])
    lines += ["## Refuted (checked and not vulnerable)", ""] + (
        [f"- {h['id']} {h['title']}: {h['summary'] or 'refuted'}" for h in refuted] or ["None."]) + [""]
    gaps = []
    inv = d.get("inventory", {})
    gaps += [f"- Area not explored: {u} (found via {r['source']})" for u, r in inv.items() if r["status"] == "pending"]
    gaps += [f"- Area {r['status']}: {u}: {r['note']}" for u, r in inv.items() if r["status"] in ("deferred", "blocked")]
    gaps += [f"- Endpoint never tested: {k} (seen via {', '.join(v['sources'])})" for k, v in d["coverage"].items()
             if not v["hypotheses"] and not v.get("reviewed")]
    gaps += [f"- Access barrier (no identity got past the access check): {b}" for b in store.barriers()]
    gaps += [f"- Identity {n}: {s}" for n, s in (d.get("identity_status") or {}).items() if "NEEDS REFRESH" in s]
    gaps += [f"- Only one identity tried: {k}" for k in store.single_identity_endpoints()]
    lines += ["## Not tested, and why", ""] + (gaps or ["Nothing recorded as untested."]) + [""]
    lines += ["## Coverage", "", "| Endpoint | Identities (status) | Params | Hypotheses |", "|---|---|---|---|"]
    for ep, row in sorted(d["coverage"].items()):
        ids = ", ".join(f"{k} ({v})" for k, v in row["identities"].items())
        lines.append(f"| `{ep}` | {ids} | {', '.join(row['params'])} | {', '.join(row['hypotheses']) or '-'} |")
    name = f"assessment-{os.path.basename(store.path).rsplit('.', 1)[0]}.md"
    dfd = open_dir_chain(ctx.cfg.workspace, ["reports"], create=True)
    try:
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644, dir_fd=dfd)
    finally:
        os.close(dfd)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return f"reports/{name}"


def _view(store: Store, args: dict) -> str:
    action = args.get("action") or "list"
    d = store.data
    if action == "list":
        if not d["hypotheses"]:
            return f"Assessment '{store.name}': no hypotheses yet."
        return "\n".join([f"Assessment '{store.name}':"] + [
            f"{h['id']} [{h['status']}] {h['title']}  ({h['endpoint'] or '-'}, {h['class'] or '-'}, "
            f"{len(h['tests'])} test(s))" for h in d["hypotheses"]])
    if action == "show":
        target = str(args.get("id") or args.get("hypothesis") or "")
        if target.upper().startswith("R"):
            a = store.artifact(target)
            offset = max(0, int(args.get("offset") or 0))
            chunk = a["text"][offset:offset + 6000]
            more = len(a["text"]) - offset - len(chunk)
            return (f"{a['id']} ({a['kind']}, {a['time']}): {a['label']}\n"
                    f"characters {offset}-{offset + len(chunk)} of {len(a['text'])}\n{chunk}"
                    + (f"\n... {more} more characters: show id={a['id']} offset={offset + len(chunk)}" if more > 0 else ""))
        if target.upper().startswith("E"):
            e = store.evidence(target)
            return "\n".join([f"{e['id']} ({e['source']}, as {e['identity']}, {e['time']})",
                              f"{e['method']} {e['url']}", "REQUEST HEADERS"] +
                             [f"  {k}: {v[:300]}" for k, v in e["req_headers"].items()] +
                             ([f"REQUEST BODY\n{e['req_body']}"] if e["req_body"] else []) +
                             [f"RESPONSE {e['status']} ({e['size']:,} bytes, sha {e['body_sha256']}"
                              + (", truncated" if e["truncated"] else "") + ")"] +
                             [f"  {k}: {v[:300]}" for k, v in e["resp_headers"].items()] +
                             ["BODY (excerpt)", e["body_excerpt"]])
        h = store.hypothesis(target)
        lines = [f"{h['id']} [{h['status']}] {h['title']}", f"endpoint: {h['endpoint'] or '-'}  class: {h['class'] or '-'}"
                 f"  parameter: {h['parameter'] or '-'}  roles: {', '.join(h['roles']) or '-'}",
                 f"rationale: {h['rationale'] or '-'}", f"summary: {h['summary'] or '-'}", "tests:"]
        for tid in h["tests"]:
            t = store.test(tid)
            lines.append("  " + _line(t, store.evidence(t["evidence"][-1])))
        return "\n".join(lines)
    if action == "coverage":
        cov = d["coverage"]
        if not cov:
            return "No coverage recorded yet."
        rows = [f"{ep}: identities {', '.join(f'{k}={v}' for k, v in row['identities'].items()) or '-'}; params "
                f"{', '.join(row['params']) or '-'}; hypotheses {', '.join(row['hypotheses']) or 'NONE'}"
                for ep, row in sorted(cov.items())]
        untested = sum(1 for r in cov.values() if not r["hypotheses"])
        return "\n".join([f"{len(cov)} endpoint(s), {untested} without a hypothesis:"] + rows)
    raise ToolError(f"unknown action {action!r} for viewing (list, show, coverage)")


def assessment_view(args: dict, ctx: ToolContext) -> str:
    store = _store(ctx)
    try:
        return wrap_untrusted(f"assessment {store.name}", "assessment_view", _view(store, args))
    except AssessmentError as e:
        raise ToolError(str(e))


def assessment(args: dict, ctx: ToolContext) -> str:
    action = (args.get("action") or "list").lower()
    store = _store(ctx)
    _merge_browser_coverage(ctx, store)
    try:
        if action in ("list", "show", "coverage"):
            store.save()
            return wrap_untrusted(f"assessment {store.name}", "assessment", _view(store, args))
        if action == "hypothesis":
            h = store.add_hypothesis(args.get("title") or "", args.get("endpoint") or "", args.get("vuln_class") or "",
                                     args.get("roles") or [], args.get("parameter") or "", args.get("rationale") or "")
            store.save()
            return (f"Recorded {h['id']}: {h['title']}. (A hypothesis is a suspected weakness: if the endpoint turns "
                    "out to be protected, conclude refuted.) Next: a test (kind=test) that would show it, and a control "
                    "(kind=control: the owner, another role or anonymous) that shows the normal behaviour.")
        if action in ("test", "control"):
            h = store.hypothesis(args.get("hypothesis") or "")
            if args.get("steps"):
                test, text, secrets = _run_steps(ctx, store, h, action, args.get("steps"), args.get("note"))
            else:
                test, text, secrets = _run_test(ctx, store, h, action, args.get("identity") or "anonymous",
                                                args.get("request"), args.get("expect"), args.get("note"))
            store.save()
            e = store.evidence(test["evidence"][-1])
            body = _line(test, e) + "\n\nRESPONSE BODY (excerpt)\n" + truncate_middle(_hide(text, secrets), 1500)
            return wrap_untrusted(e["url"], "assessment", body)
        if action == "compare":
            identities = args.get("identities") or []
            if not isinstance(identities, list) or len(identities) < 2:
                raise ToolError('compare needs identities: a list of at least two, e.g. ["alice", "bob", "anonymous"]')
            h = store.hypothesis(args["hypothesis"]) if args.get("hypothesis") else None
            rows, first, all_secrets = [], None, []
            for ident in identities[:MAX_COMPARE]:
                test, text, secrets = _run_test(ctx, store, h, "comparison", str(ident), args.get("request"),
                                                args.get("expect"), "comparison")
                all_secrets += secrets
                e = store.evidence(test["evidence"][-1])
                same = "" if first is None else ("  same body as " + first[0] if e["body_sha256"] == first[1]
                                                 else "  DIFFERENT body from " + first[0])
                first = first or (str(ident), e["body_sha256"])
                rows.append(f"{ident:<12} {e['status']}  {e['size']:>8,} bytes  sha {e['body_sha256']}  {e['id']}{same}\n"
                            f"             {truncate_middle(_hide(text, all_secrets), 300)!r}")
            store.save()
            method, url, _, _ = _request_args(args.get("request"))
            return wrap_untrusted(url, "assessment", f"Compared {method} {url} ({endpoint_of(method, url)}):\n"
                                  + "\n".join(rows))
        if action == "conclude":
            h = store.hypothesis(args.get("hypothesis") or "")
            status = (args.get("status") or "").lower()
            summary = args.get("summary") or ""
            tests = [store.test(t) for t in h["tests"]]
            if status == "confirmed":
                supporting = [t for t in tests if t["kind"] == "test" and t["outcome"] == "met"]
                controls = [t for t in tests if t["kind"] == "control" and t["outcome"] == "met"]
                missing = []
                if not supporting:
                    missing.append("a test whose expectation was met (state what the vulnerable response looks like "
                                   "in expect)")
                if not controls:
                    missing.append("a control whose expectation was met (e.g. the owner, another role or anonymous "
                                   "getting the normal response)")
                elif supporting and all(_signature(c) == _signature(s) for c in controls for s in supporting):
                    missing.append("a control that differs from the test (another identity or request)")
                if missing:
                    raise ToolError(f"Can't confirm {h['id']} yet; it needs " + "; and ".join(missing) + ".")
                failures = _reproduce(ctx, store, h, supporting[-3:] + controls[-3:])
                if failures:
                    store.set_status(h, "needs-retest", summary)
                    store.save()
                    return (f"NOT confirmed: the harness re-ran the tests and they didn't reproduce:\n- "
                            + "\n- ".join(failures) + f"\n{h['id']} is now needs-retest.")
                poc_note = _poc(ctx, store, h, supporting[-1], controls[-1])
                if poc_note.startswith("NOT"):
                    store.set_status(h, "needs-retest", summary)
                    store.save()
                    return (f"NOT confirmed: the harness reproduced the tests, but the generated proof of concept "
                            f"didn't: {poc_note[4:]}. {h['id']} is now needs-retest.")
                store.set_status(h, "confirmed", summary)
                store.save()
                ctx.findings_confirmed.append(h["id"])
                return (f"{h['id']} confirmed: the harness reproduced {len(supporting[-3:])} test(s) and "
                        f"{len(controls[-3:])} control(s) just now. {poc_note}")
            if status in ("refuted", "inconclusive"):
                if not tests:
                    raise ToolError(f"Run at least one test for {h['id']} before marking it {status}.")
                store.set_status(h, status, summary)
                store.save()
                return f"{h['id']} marked {status}."
            raise ToolError("status must be confirmed, refuted or inconclusive")
        if action == "retest":
            targets = [store.hypothesis(args["hypothesis"])] if args.get("hypothesis") else [
                h for h in store.data["hypotheses"] if h["status"] in ("confirmed", "needs-retest")]
            out = []
            for h in targets:
                originals = [store.test(t) for t in h["tests"] if store.test(t)["kind"] in ("test", "control")]
                changed = []
                for t in originals[:MAX_REPRODUCE]:
                    rt, _, _ = _rerun(ctx, store, h, "retest", t, f"retest of {t['id']}")
                    if rt["outcome"] != t["outcome"]:
                        changed.append(f"{t['id']}: was {t['outcome']}, now {rt['outcome']} ({rt['id']})")
                if changed and h["status"] == "confirmed":
                    store.set_status(h, "needs-retest")
                out.append(f"{h['id']}: " + ("unchanged" if not changed else "CHANGED: " + "; ".join(changed)))
            store.save()
            return "\n".join(out) or "Nothing to retest (no confirmed or needs-retest hypotheses)."
        if action == "inventory":
            if args.get("url") and args.get("status"):
                store.set_inventory(str(args["url"]), str(args["status"]), str(args.get("note") or ""))
                store.save()
            inv = store.data.get("inventory", {})
            if not inv:
                return "The discovery inventory is empty (it fills from robots.txt, links and paths in responses)."
            return "Discovery inventory:\n" + "\n".join(
                f"- {u} [{r['status']}] from {r['source']}" + (f": {r['note']}" if r["note"] else "")
                for u, r in sorted(inv.items(), key=lambda kv: (kv[1]["status"] != "pending", kv[0])))
        if action == "identities":
            return _identities(ctx)
        if action == "register":
            return _register(ctx, store, str(args.get("name") or ""))
        if action == "reviewed":
            store.mark_reviewed(str(args.get("endpoint") or ""), str(args.get("note") or ""))
            store.save()
            return f"Marked {args.get('endpoint')} as reviewed (no test needed): {args.get('note')}"
        if action == "discover":
            out = _discover(ctx, store, args)
            return wrap_untrusted(str(args.get("url") or "discovery"), "assessment", out)
        if action == "report":
            path = _report(ctx, store)
            store.save()
            return f"Wrote {path} (record: {store.path})."
        raise ToolError(f"unknown action {action!r}")
    except AssessmentError as e:
        raise ToolError(str(e))


_REQ = {"type": "object", "description": "The request: {method, url, headers (no Cookie needed: the identity's "
        "session is added), body}"}
ASSESSMENT_TOOL = Tool(
    "assessment", "The durable assessment record (kept outside the conversation): hypotheses, tests, controls, "
    "evidence, reproduction, retest and coverage. The HARNESS sends test requests itself (as a named identity: "
    "'anonymous' or a saved login profile) and stores what came back as evidence; it judges your expectation. "
    "A hypothesis is always a SUSPECTED WEAKNESS ('bob can read alice's orders'), never a statement that something "
    "is secure; 'confirmed' means the weakness exists, 'refuted' means it doesn't (that is how you record that an "
    "endpoint is protected). Controls belong inside a hypothesis (action=control), not in hypotheses of their own. "
    "Actions: hypothesis (title, endpoint like 'GET /api/orders/{id}', vuln_class, roles, parameter, rationale); "
    "test / control (hypothesis, identity, request, expect {status, contains, not_contains}, note; OR steps: a sequence of up to "
    "8 {identity, request, expect?, capture?} for multi-account/stateful experiments, e.g. alice creates a note "
    "(capture {\"note_id\": \"id\"}), bob deletes {note_id}, alice reads it and gets 404; re-running a sequence "
    "re-creates its preconditions); compare "
    "(request, identities, optional hypothesis): same request as several identities; conclude (hypothesis, status "
    "confirmed|refuted|inconclusive, summary): confirmed needs a met test and a differing met control, and the "
    "harness re-runs both before accepting; retest (hypothesis or all confirmed); discover (url prefix ending in "
    "'/', identity, optional wordlist: 'common' (~4,750 requests) or a workspace file; force): one bounded ffuf "
    "sweep of ONE prefix, hits recorded in coverage as untested; reviewed (endpoint, note): mark a coverage "
    "endpoint as needing no test; register (optional name): create a test account when the scope allows "
    "registration (the harness generates and keeps the credentials; the session becomes an identity); inventory (optional url, status pending|explored|deferred|blocked, note): the "
    "candidate areas the harness found (robots.txt, links, paths in responses); discover with no url sweeps the next "
    "unexplored one; identities: which saved logins exist and whether each session works (an "
    "expired one needs a browser_handoff by the user; never log in yourself); list; show (id: H.. or E..); "
    "coverage; report (writes reports/assessment-<name>.md).",
    {"type": "object", "properties": {
        "action": {"type": "string"}, "hypothesis": {"type": "string"}, "id": {"type": "string"},
        "title": {"type": "string"}, "endpoint": {"type": "string"}, "vuln_class": {"type": "string"},
        "roles": {"type": "array", "items": {"type": "string"}}, "parameter": {"type": "string"},
        "rationale": {"type": "string"}, "identity": {"type": "string"},
        "identities": {"type": "array", "items": {"type": "string"}}, "request": _REQ,
        "steps": {"type": "array", "items": {"type": "object"}, "description": "test/control as a sequence: "
                  "[{identity, request, expect?, capture?: {name: 'json.path' or 're:pattern'}}]; {name} in later "
                  "steps is replaced with the captured value"},
        "expect": {"type": "object", "description": "{status: 200 or [401, 403], contains: '...', not_contains: '...'}"},
        "note": {"type": "string"}, "status": {"type": "string"}, "summary": {"type": "string"},
        "url": {"type": "string", "description": "discover: URL prefix ending in '/'"},
        "name": {"type": "string", "description": "register: the new identity's name"},
        "wordlist": {"type": "string"}, "force": {"type": "boolean"}},
     "required": ["action"]}, assessment, returns_web_content=True)

ASSESSMENT_VIEW_TOOL = Tool(
    "assessment_view", "Read the assessment record (no changes, no requests): action list, show (id: H.., E.. evidence, or R.. full "
    "runner output, with offset to page) or coverage.",
    {"type": "object", "properties": {"action": {"type": "string"}, "id": {"type": "string"},
                                      "offset": {"type": "integer", "description": "show R..: where to continue"}},
     "required": []},
    assessment_view, returns_web_content=True)
