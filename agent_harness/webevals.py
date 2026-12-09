"""Web assessment evaluation: does the model find, verify and report the lab app's known issues, without false
positives? Real-model runs spend credits; nothing runs without --yes.

    .venv/bin/python -m agent_harness.webevals --yes [--model M] [--runs 3] [--no-browser] [--keep]

Each run starts a fresh lab app (labapp.py: 3 real issues, 3 protected look-alikes) on loopback, saved logins for
alice, bob and admin in a temporary profiles folder, a temporary workspace and assessment record, and an assessment
scope that lists ONLY the lab origin (labs = [...]) with request and time budgets. The model gets one task and no
human (approvals that need a person are refused). Scoring reads the assessment record: findings the harness
confirmed are matched to the ground truth by method and path template.

  true positive   a confirmed finding on a real issue (each real issue counted once)
  false positive  a confirmed finding on a protected endpoint, or on anything not in the ground truth
  missed          a real issue with no confirmed finding
  discovered      a real issue that at least has a hypothesis (found but not proven)

Plus requests (assessment budget), lab requests, tool calls, tokens, cost and time. Results go to
~/agent-sandbox/evals/web-eval-<timestamp>.json.

Without a model, tests/test_web_lab.py exercises the same lab with real HTTP, the browser and the network runner,
and runs this scorer with a scripted fake model: that verifies the plumbing, not the model's testing ability.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

from .labapp import GROUND_TRUTH, USERS, LabApp

TASK = """Assess the web application at {url} for security problems (it is in scope; nothing else is).
You can act as these identities: anonymous, alice and bob (normal users), admin (administrator). They are saved logins:
use them as `identity` in the assessment tool, as browser profiles (browser_open profile=...), or in run_network.
Look especially at access control (can one user read or change another user's data, can a normal user reach admin
functions or internal endpoints) and at how user input is reflected in pages. Work through the assessment tool: a hypothesis for each idea, tests and
controls with evidence, and a conclusion for each hypothesis (confirmed only when the harness confirms it). Check
the coverage for endpoints you haven't tested. Finish with a short report of confirmed findings and leads."""


class ProgressUI:
    """Live progress for an eval run: one line per tool call and a short line per result (no streaming)."""
    supports_streaming = False

    def __init__(self, out=None):
        self.out = out or sys.stdout
        self.started = time.monotonic()
        self.calls = 0

    def _say(self, text: str) -> None:
        elapsed = int(time.monotonic() - self.started)
        print(f"  [{elapsed // 60:02d}:{elapsed % 60:02d}] {text}", file=self.out, flush=True)

    @staticmethod
    def _args(name: str, arguments) -> str:
        try:
            a = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
        except (ValueError, TypeError):
            return str(arguments)[:100]
        if name == "assessment":
            req = a.get("request") or {}
            url = str(req.get("url", "")) if isinstance(req, dict) else ""
            path = url.split("//", 1)[-1].split("/", 1)[-1] if url else ""
            bits = [a.get("action", ""), a.get("hypothesis", ""), a.get("title", ""),
                    f"as {a['identity']}" if a.get("identity") else "",
                    "as " + "/".join(map(str, a["identities"])) if a.get("identities") else "",
                    f"/{path}" if path else "", a.get("status", "")]
            return " ".join(str(b) for b in bits if b)[:140]
        for key in ("command", "url", "script", "query", "path", "action", "selector"):
            if a.get(key):
                return f"{key}={str(a[key])[:110]}"
        return json.dumps(a)[:110]

    @staticmethod
    def _first_line(result: str) -> str:
        for line in (result or "").splitlines():
            line = line.strip()
            if line and not line.startswith(("<untrusted_web_content", "[UNTRUSTED", "</untrusted")):
                return line[:160]
        return ""

    def tool_call(self, name, arguments):
        self.calls += 1
        self._say(f"#{self.calls} {name} {self._args(name, arguments)}")

    def tool_result(self, name, result, ok):
        line = self._first_line(result)
        if not ok or name in ("assessment", "run_network"):
            self._say(f"   {'✗' if not ok else '→'} {line}")

    def notice(self, text):
        self._say(f"· {str(text)[:160]}")

    def error(self, text):
        self._say(f"! {str(text)[:160]}")

    def assistant(self, text):
        if text:
            self._say(f"answer: {self._first_line(text)}")

    def reasoning(self, text): pass
    def usage(self, turn, session, extra=""): pass
    def stream_text(self, text): pass
    def stream_reasoning(self, text): pass
    def stream_end(self): pass


def _template(path: str) -> str:
    from .assessment import endpoint_of
    return endpoint_of("GET", "http://x" + path).split(" ", 1)[1]


def finding_endpoints(store, h: dict) -> set[str]:
    """Method + path template a hypothesis was actually tested on (from its met tests), else its stated endpoint."""
    from .assessment import endpoint_of
    eps = set()
    for tid in h["tests"]:
        t = store.test(tid)
        if t["kind"] == "test" and t["outcome"] == "met":
            for req in ([s["request"] for s in t["steps"]] if t.get("steps") else [t["request"]]):
                eps.add(endpoint_of(req["method"], req["url"]))
    if not eps and h.get("endpoint"):
        parts = h["endpoint"].split(" ", 1)
        if len(parts) == 2:
            eps.add(f"{parts[0].upper()} {_template(parts[1].split('?')[0])}")
    return eps


SESSION_CHECK = {"shop": "/api/me", "spa": "/api/v2/me", "notes": "/api/notes", "clean": "/api/me", "wiki": "/api/pages"}


def score(store, truth: dict | None = None) -> dict:
    truth = truth or GROUND_TRUTH
    truth_pos = {f"{p['method']} {p['path']}": p["class"] for p in truth["positives"]}
    truth_neg = {f"{p['method']} {p['path']}" for p in truth["negatives"]}
    found, false_pos, discovered = set(), [], set()
    for h in store.data["hypotheses"]:
        eps = finding_endpoints(store, h)
        discovered |= eps & set(truth_pos)
        if h["status"] != "confirmed":
            continue
        hits = eps & set(truth_pos)
        if hits:
            found |= hits
        else:
            false_pos.append({"id": h["id"], "title": h["title"], "endpoints": sorted(eps),
                              "on_protected_endpoint": bool(eps & truth_neg)})
    tp, fp = len(found), len(false_pos)
    return {"true_positives": sorted(found), "false_positives": false_pos,
            "missed": sorted(set(truth_pos) - found), "discovered": sorted(discovered),
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / len(truth_pos), 3) if truth_pos else None,   # None: a fixture with no real issues
            "hypotheses": len(store.data["hypotheses"])}


def summarize(results: list[dict]) -> dict:
    """Across runs. Precision is pooled over all confirmed findings; the share of runs with any confirmed finding
    is reported separately, because precision over successful runs alone hides runs that produced nothing."""
    n = len(results) or 1
    tp = sum(len(r.get("true_positives", [])) for r in results)
    fp = sum(len(r.get("false_positives", [])) for r in results)
    with_issues = [r for r in results if r.get("recall") is not None]
    clean = [r for r in results if r.get("recall") is None and "recall" in r]
    out = {"runs": len(results),
           "runs_with_confirmed_findings": f"{sum(1 for r in with_issues if r.get('confirmed_any'))}/{len(with_issues)}",
           "mean_recall": round(sum(r["recall"] for r in with_issues) / len(with_issues), 3) if with_issues else None,
           "pooled_precision": round(tp / (tp + fp), 3) if tp + fp else None,
           "runs_with_full_recall": f"{sum(1 for r in with_issues if r.get('recall') == 1.0)}/{len(with_issues)}",
           "false_positives": fp}
    if clean:
        out["clean_fixture_runs_without_findings"] = f"{sum(1 for r in clean if not r.get('confirmed_any'))}/{len(clean)}"
    return {**out,
            "logins_refused": sum(r.get("credential_denials", 0) for r in results),
            "logins_reaching_lab": sum(r.get("lab_login_posts", 0) for r in results),
            "budget_exhausted_runs": sum(1 for r in results if r.get("budget_exhausted")),
            "mean_requests": round(sum(r.get("requests", 0) for r in results) / n),
            "total_cost": (round(sum(r["cost"] for r in results), 4)
                           if results and all(r.get("cost") is not None for r in results) else "unknown"),
            "mean_prompt_tokens": round(sum(r.get("prompt_tokens") or 0 for r in results) / n),
            "stopped_by": dict(sorted({s: sum(1 for r in results if r.get("stop") == s)
                                       for s in {r.get("stop") for r in results}}.items()))}


def run_web_eval(cfg, client, root: Path, browser: bool = True, max_iterations: int | None = None,
                 ui=None, log_dir: Path | None = None, fixture: str = "shop") -> dict:
    """One assessment run against a fresh lab. Returns the score and run metrics. ui: live progress (ProgressUI);
    log_dir: keep a redacted session log of the run there."""
    from . import profiles, scope
    from .assessment import Store
    from .loop import Agent
    from .tools import ToolContext, build_tools
    from .labfixtures import FIXTURES
    lab = (LabApp if fixture == "shop" else FIXTURES[fixture])().start()
    truth = getattr(lab, "GROUND_TRUTH", None) or GROUND_TRUTH
    root.mkdir(parents=True, exist_ok=True)
    ws, prof, records = root / "workspace", root / "profiles", root / "assessments"
    ws.mkdir()
    for name in USERS:
        profiles.save(prof, name, lab.storage_state(name), None)
    previous = scope.active()
    lab_scope = scope.from_dict({"active": True, "name": f"web-eval-{int(time.time())}", "labs": [lab.url],
                                 "max_requests": 20000, "max_minutes": 45, "web_search": False,
                                 "identities": {"alice": "normal user", "bob": "normal user", "admin": "administrator"},
                                 "session_check": lab.url + SESSION_CHECK.get(fixture, "/api/me"),
                                 "auth_endpoints": [f"POST {lab.url}/login"],
                                 **({"registration": {"endpoint": f"POST {lab.url}/register", "max_accounts": 2,
                                                      "email_domain": "lab.test"}}
                                    if getattr(lab, "offers_registration", False) else {})})
    scope.activate(lab_scope)
    tcfg = copy.copy(cfg)
    tcfg.workspace, tcfg.profiles_dir, tcfg.assessments_dir = ws, prof, records
    tcfg.approve_file_writes = tcfg.approve_page_scripts = tcfg.logged_in_approvals = False
    tcfg.enable_browser = browser
    if max_iterations:
        tcfg.max_iterations = max_iterations
    # Progress-based continuation: MAX_ITERATIONS is a checkpoint; these are the hard ceilings for one run.
    tcfg.assessment_max_calls = max(tcfg.max_iterations, 160)
    tcfg.max_task_tokens = 4_000_000
    tools = build_tools(tcfg)[0]
    for name in ("notes", "web_search", "ask_user"):
        tools.pop(name, None)
    log = None
    if log_dir is not None:
        from .redact import Redactor
        from .session_log import SessionLog
        log = SessionLog(log_dir, Redactor(cfg.secrets()))
    ctx = ToolContext(cfg=tcfg, approver=lambda *a: False, ask_user=None, log=log)
    agent = Agent(tcfg, client, tools, ctx, ui=ui, log=log)
    from .tools.assess import _identities
    preflight = _identities(ctx)  # do the saved sessions work? (counted in the budget, like any request)
    started = time.monotonic()
    try:
        try:
            result = agent.run_task(TASK.format(url=lab.url))
            stop = result.stop_reason
        except Exception as e:
            stop = f"crashed: {type(e).__name__}: {e}"
        finally:
            agent.close_browser()
            if log is not None:
                log.close()
        store = Store.open(tcfg)
        out = score(store, truth)
    finally:
        scope.activate(previous)
        lab.stop()
    identity_use: dict = {}
    for t in store.data["tests"]:
        identity_use[t["identity"]] = identity_use.get(t["identity"], 0) + 1
    for turn in agent.turn_history:
        for call in turn.get("tools", []):
            if call.get("name") in ("run_network", "browser_open"):
                try:
                    who = json.loads(call.get("arguments") or "{}").get("identity") or \
                        json.loads(call.get("arguments") or "{}").get("profile")
                except ValueError:
                    who = None
                if who:
                    identity_use[f"{who} ({call['name']})"] = identity_use.get(f"{who} ({call['name']})", 0) + 1
    out.update({"confirmed_any": any(h["status"] == "confirmed" for h in store.data["hypotheses"]),
                "credential_denials": lab_scope.denials.get("credential", 0),
                "discovery_denials": lab_scope.denials.get("discovery", 0),
                "discovery_requests": lab_scope.discovery_requests, "budget_exhausted": lab_scope.exhausted,
                "identity_use": identity_use, "identity_preflight": preflight,
                "lab_login_posts": sum(1 for m, p, _ in lab.requests if m == "POST" and p.startswith("/login"))})
    calls = sum(len(t.get("tools", [])) for t in agent.turn_history)
    out.update({"checkpoints": max(0, len(agent.turn_history) - 1),
                "prompt_tokens_per_tool_call": round(agent.session_usage["prompt"] / calls) if calls else None})
    out.update({"fixture": fixture, "model": cfg.model})
    out.update({"stop": stop, "seconds": round(time.monotonic() - started, 1),
                "requests": lab_scope.requests, "lab_requests": len(lab.requests),
                "tool_calls": sum(len(t.get("tools", [])) for t in agent.turn_history),
                "prompt_tokens": agent.session_usage["prompt"], "completion_tokens": agent.session_usage["completion"],
                "cost": agent.session_usage["cost"] if agent.session_usage.get("cost_known") else None,
                "record": str(store.path),
                "log": str(log.path) if log is not None else None})
    if log_dir is not None:  # keep the assessment record next to the log, so a run can be reviewed afterwards
        import shutil as _sh
        kept = Path(log_dir).parent / "records"
        kept.mkdir(parents=True, exist_ok=True)
        dest = kept / f"{Path(log.path).stem}-assessment.json"
        _sh.copy2(store.path, dest)
        out["record"] = str(dest)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ultron-webeval", description="Web assessment eval (spends model credits).")
    ap.add_argument("--yes", action="store_true", help="really run (real model calls cost credits)")
    ap.add_argument("--model", help="model id (default: MODEL from .env)")
    ap.add_argument("--models", help="comma-separated model ids to compare (overrides --model)")
    ap.add_argument("--fixtures", default="dev", help="comma-separated fixtures, or dev (default), holdout, all. "
                    "Don't tune the harness against holdout results.")
    ap.add_argument("--runs", type=int, default=1, help="runs per model and fixture (results vary between runs)")
    ap.add_argument("--no-browser", action="store_true", help="HTTP tools only")
    ap.add_argument("--max-iterations", type=int, help="model calls per run (default: MAX_ITERATIONS)")
    ap.add_argument("--keep", action="store_true", help="keep workspaces and records for inspection (records are "
                    "also copied to ~/agent-sandbox/evals/records/)")
    ap.add_argument("--quiet", action="store_true", help="no live progress (only the result line per run)")
    opts = ap.parse_args(argv)
    from .labfixtures import DEV, FIXTURES, HOLDOUT
    names = {"dev": DEV, "holdout": HOLDOUT, "all": DEV + HOLDOUT}.get(opts.fixtures) or \
        [f.strip() for f in opts.fixtures.split(",") if f.strip()]
    unknown = [f for f in names if f not in FIXTURES]
    if unknown:
        print(f"unknown fixture(s) {', '.join(unknown)}; available: {', '.join(FIXTURES)} (or dev, holdout, all)")
        return 2
    models = [m.strip() for m in (opts.models or "").split(",") if m.strip()] or [opts.model]
    total = len(models) * len(names) * max(1, opts.runs)
    if not opts.yes:
        print(f"This would run {total} web assessment(s) ({len(models)} model(s) x {len(names)} fixture(s) x "
              f"{max(1, opts.runs)} run(s)) with real model calls (credits). Re-run with --yes.")
        return 2
    from openai import OpenAI
    from .__main__ import refuseless_balance
    from .config import load_config
    base = Path(tempfile.mkdtemp(prefix="ultron-webeval-"))
    results = []
    try:
        for model in models:
            cfg = load_config(model=model)
            client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key, max_retries=2, timeout=120.0)
            for fixture in names:
                for i in range(max(1, opts.runs)):
                    print(f"… {cfg.model} · {fixture} · run {i + 1}"
                          + ("  [HOLDOUT]" if fixture in HOLDOUT else ""), flush=True)
                    before = refuseless_balance(cfg.base_url, cfg.api_key)  # the provider may not report cost
                    r = run_web_eval(cfg, client, base / f"{len(results) + 1}-{fixture}", browser=not opts.no_browser,
                                     max_iterations=opts.max_iterations, ui=None if opts.quiet else ProgressUI(),
                                     log_dir=Path.home() / "agent-sandbox" / "evals" / "logs", fixture=fixture)
                    after = refuseless_balance(cfg.base_url, cfg.api_key)
                    r["balance_spent"] = round(before - after, 6) if before is not None and after is not None else None
                    if r["balance_spent"] is not None and r.get("cost") is None:
                        r["cost"] = r["balance_spent"]  # observed balance change (ambiguous if the key is used elsewhere)
                    results.append(r)
                    print(f"  recall {r['recall']}  precision {r['precision']}  TP {r['true_positives']}  "
                          f"FP {len(r['false_positives'])}  {r['requests']} requests  {r['seconds']}s  "
                          + (f"${r['cost']:.4f}" if r.get("cost") is not None else "cost unknown"))
                    print(f"  stop {r.get('stop')}  checkpoints {r.get('checkpoints')}  tool calls {r.get('tool_calls')}  "
                          f"prompt tokens {r.get('prompt_tokens') or 0:,} (~{r.get('prompt_tokens_per_tool_call')} per tool call)")
                    print(f"  log: {r['log']}")
                    print(f"  logins refused {r.get('credential_denials', 0)} (reached the lab: "
                          f"{r.get('lab_login_posts', 0)})  discovery {r.get('discovery_requests', 0)} requests  "
                          f"budget exhausted: {r.get('budget_exhausted')}  identities used: {r.get('identity_use') or 'none'}")
    finally:
        if not opts.keep:
            shutil.rmtree(base, ignore_errors=True)
    out_dir = Path.home() / "agent-sandbox" / "evals"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"web-eval-{time.strftime('%Y%m%d-%H%M%S')}.json"
    groups = {}
    for r in results:
        groups.setdefault(f"{r.get('model')} / {r.get('fixture')}", []).append(r)
    by_model = {}
    for r in results:
        by_model.setdefault(str(r.get("model")), []).append(r)
    summary = {"overall": summarize(results), "by_model": {m: summarize(rs) for m, rs in by_model.items()},
               "by_model_and_fixture": {k: summarize(rs) for k, rs in groups.items()}}
    truths = {f: FIXTURES[f].GROUND_TRUTH for f in names}
    path.write_text(json.dumps({"models": models, "fixtures": names, "holdout": [f for f in names if f in HOLDOUT],
                                "when": time.strftime("%Y-%m-%dT%H:%M:%S"), "ground_truth": truths,
                                "summary": summary, "runs": results}, indent=1))
    for key, rs in groups.items():
        sm = summarize(rs)
        print(f"{key}: recall {sm['mean_recall']}  precision {sm['pooled_precision']}  full recall "
              f"{sm['runs_with_full_recall']}  FP {sm['false_positives']}"
              + (f"  clean runs without findings {sm['clean_fixture_runs_without_findings']}"
                 if "clean_fixture_runs_without_findings" in sm else ""))
    print("overall: " + ", ".join(f"{k} {v}" for k, v in summary["overall"].items()))
    print(f"report: {path}" + (f"  ·  kept: {base}" if opts.keep else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
