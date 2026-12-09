"""New capabilities, offline (no model): the extra fixtures, multi-step/multi-account sequences with clean-state
reproduction, proofs of concept run in the isolated runner, JavaScript and OpenAPI mining into coverage, the report's
gap sections, identity coverage, access barriers, harness-run registration, and the eval matrix scorer."""
import json
import time
import urllib.error
import urllib.request

import pytest

from agent_harness import profiles
from agent_harness import scope as S
from agent_harness.assessment import Store
from agent_harness.labapp import USERS
from agent_harness.labfixtures import DEV, FIXTURES, HOLDOUT, CleanLab, NotesLab, SpaLab, WikiLab
from agent_harness.tools import build_tools, dispatch
from agent_harness.tools.shell import sandbox_works


def _req(lab, path, user=None, method="GET", body=None):
    req = urllib.request.Request(lab.url + path, method=method, data=body.encode() if body else None,
                                 headers={"Content-Type": "application/json"} if body else {})
    if user:
        req.add_header("Cookie", f"sid={lab.login(user)}")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


# ---- fixtures -----------------------------------------------------------------------------------------------------

def test_fixture_registry_and_holdout_split():
    assert set(DEV) == {"shop", "spa", "notes", "clean"} and HOLDOUT == ["wiki"]
    assert CleanLab.GROUND_TRUTH["positives"] == [] and all(FIXTURES[n].GROUND_TRUTH["negatives"] for n in FIXTURES)


def test_fixture_ground_truths_hold():
    spa, notes, clean, wiki = SpaLab().start(), NotesLab().start(), CleanLab().start(), WikiLab().start()
    try:
        assert "/api/v2/internal/config" in _req(spa, "/static/app.js")[1]
        assert _req(spa, "/api/v2/internal/config")[0] == 200                     # no authentication
        assert _req(spa, "/api/v2/invoices/501", "bob")[0] == 200                 # IDOR
        assert _req(spa, "/api/v2/users/1", "bob")[0] == 403                      # protected
        assert _req(notes, "/api/notes/1", "bob")[0] == 403                       # read protected
        assert _req(notes, "/api/notes/1", "bob", "PUT", '{"text":"x"}')[0] == 403    # edit protected
        assert _req(notes, "/api/notes/1", "bob", "DELETE")[0] == 204             # delete is not
        assert _req(notes, "/api/notes/1", "alice")[0] == 404
        notes.reset()
        assert _req(notes, "/api/notes/1", "alice")[0] == 200                     # clean state again
        assert _req(clean, "/api/orders/101", "bob")[0] == 403 and _req(clean, "/admin/export", "alice")[0] == 403
        assert "&lt;b&gt;" in _req(clean, "/search?q=<b>")[1]
        assert "secret plans" in _req(wiki, "/api/pages/10/revisions", "bob")[1]  # private page's revisions
        assert _req(wiki, "/api/pages/10", "bob")[0] == 403 and "<b>" in _req(wiki, "/preview?md=<b>")[1]
    finally:
        for lab in (spa, notes, clean, wiki):
            lab.stop()


# ---- assessment against the notes / spa labs -----------------------------------------------------------------------

@pytest.fixture
def lab_call(cfg, ctx, tmp_path, request):
    lab = request.param().start()
    cfg.profiles_dir, cfg.assessments_dir = tmp_path / "profiles", tmp_path / "assessments"
    for name in USERS:
        profiles.save(cfg.profiles_dir, name, lab.storage_state(name), None)
    data = {"active": True, "name": "caps", "labs": [lab.url], "max_requests": 3000,
            "identities": {"alice": "user", "bob": "user", "admin": "administrator"},
            "auth_endpoints": [f"POST {lab.url}/login"]}
    if getattr(lab, "offers_registration", False):
        data["registration"] = {"endpoint": f"POST {lab.url}/register", "max_accounts": 1, "email_domain": "lab.test"}
    S.activate(S.from_dict(data))
    tools = build_tools(cfg)[0]
    yield lab, (lambda tool="assessment", **a: dispatch(tools, tool, json.dumps(a), ctx))
    lab.stop()


def _delete_sequence(lab):
    return [{"identity": "alice", "request": {"method": "POST", "url": lab.url + "/api/notes",
                                              "headers": {"Content-Type": "application/json"},
                                              "body": '{"text": "canary-123"}'},
             "expect": {"status": 201}, "capture": {"note_id": "id"}},
            {"identity": "bob", "request": {"method": "DELETE", "url": lab.url + "/api/notes/{note_id}"},
             "expect": {"status": 204}},
            {"identity": "alice", "request": {"url": lab.url + "/api/notes/{note_id}"}, "expect": {"status": 404}}]


def _read_control(lab):
    return [{"identity": "alice", "request": {"method": "POST", "url": lab.url + "/api/notes",
                                              "headers": {"Content-Type": "application/json"}, "body": '{"text": "c"}'},
             "expect": {"status": 201}, "capture": {"note_id": "id"}},
            {"identity": "bob", "request": {"url": lab.url + "/api/notes/{note_id}"}, "expect": {"status": 403}}]


@pytest.mark.parametrize("lab_call", [NotesLab], indirect=True)
def test_sequences_confirm_a_stateful_cross_user_bug_with_clean_state_reproduction(lab_call, cfg, monkeypatch):
    lab, call = lab_call
    call(action="hypothesis", title="bob can delete alice's notes", endpoint="DELETE /api/notes/{id}")
    out, ok = call(action="test", hypothesis="H1", steps=_delete_sequence(lab))
    assert ok and "3-step sequence" in out and "expectation met" in out, out
    call(action="control", hypothesis="H1", steps=_read_control(lab))
    created_before = len([1 for m, p, _ in lab.requests if m == "POST" and p == "/api/notes"])
    if not sandbox_works(str(cfg.workspace))[0]:
        pytest.skip("sandbox unavailable for the proof of concept")
    cfg.shell_sandbox = True
    out, ok = call(action="conclude", hypothesis="H1", status="confirmed", summary="bob deleted alice's note")
    assert ok and "confirmed" in out and "reproduced in the isolated runner" in out, out
    created_after = len([1 for m, p, _ in lab.requests if m == "POST" and p == "/api/notes"])
    assert created_after - created_before >= 4      # reproduction AND each PoC re-created their own notes (clean state)
    rec = Store.open(cfg).data
    h = rec["hypotheses"][0]
    assert h["status"] == "confirmed" and all(r["reproduced"] for r in h["poc"]["results"])
    poc = (cfg.workspace / h["poc"]["files"][0]).read_text()
    assert "STEPS = json.loads(" in poc and "{note_id}" in poc and "sid=" not in poc   # no session values in it
    assert all(sid not in json.dumps(rec) for sid in lab.sessions)


@pytest.mark.parametrize("lab_call", [NotesLab], indirect=True)
def test_a_proof_of_concept_that_fails_blocks_confirmation(lab_call, cfg, monkeypatch):
    from agent_harness.tools import netrun
    lab, call = lab_call
    cfg.shell_sandbox = True
    call(action="hypothesis", title="bob can delete alice's notes")
    call(action="test", hypothesis="H1", steps=_delete_sequence(lab))
    call(action="control", hypothesis="H1", steps=_read_control(lab))
    monkeypatch.setattr(netrun, "execute", lambda *a, **k: {"code": 1, "text": "NOT REPRODUCED"})
    out, ok = call(action="conclude", hypothesis="H1", status="confirmed")
    assert "NOT confirmed" in out and "proof of concept" in out
    assert Store.open(cfg).data["hypotheses"][0]["status"] == "needs-retest"


@pytest.mark.parametrize("lab_call", [NotesLab], indirect=True)
def test_sequence_capture_failures_and_unknown_variables(lab_call):
    lab, call = lab_call
    call(action="hypothesis", title="x")
    steps = [{"identity": "alice", "request": {"url": lab.url + "/api/notes"}, "capture": {"x": "nope"}}]
    out, ok = call(action="test", hypothesis="H1", steps=steps)
    assert ok and "couldn't capture x" in out and "expectation not met" in out
    out, ok = call(action="test", hypothesis="H1", steps=[{"identity": "bob", "request": {"url": lab.url + "/api/notes/{y}"}}])
    assert not ok and "{y} wasn't captured" in out


@pytest.mark.parametrize("lab_call", [SpaLab], indirect=True)
def test_javascript_routes_reach_coverage_and_the_completeness_check(lab_call, cfg):
    lab, call = lab_call
    call(action="compare", request={"url": lab.url + "/static/app.js"}, identities=["anonymous", "alice"])
    cov = Store.open(cfg).data["coverage"]
    assert "ANY /api/v2/internal/config" in cov and cov["ANY /api/v2/internal/config"]["sources"] == ["response"]
    items = Store.open(cfg).unfinished()
    assert any("ANY /api/v2/internal/config" in i for i in items)


@pytest.mark.parametrize("lab_call", [NotesLab], indirect=True)
def test_an_openapi_spec_is_imported_with_methods(lab_call, cfg):
    lab, call = lab_call
    call(action="compare", request={"url": lab.url + "/api/openapi.json"}, identities=["anonymous", "alice"])
    cov = Store.open(cfg).data["coverage"]
    assert "DELETE /api/notes/{id}" in cov and cov["DELETE /api/notes/{id}"]["sources"] == ["spec"]
    assert "PUT /api/notes/{id}" in cov and "POST /api/notes" in cov


@pytest.mark.parametrize("lab_call", [NotesLab], indirect=True)
def test_report_separates_confirmed_unresolved_and_untested(lab_call, cfg):
    lab, call = lab_call
    call(action="compare", request={"url": lab.url + "/api/openapi.json"}, identities=["anonymous", "alice"])
    call(action="hypothesis", title="notes readable by others", endpoint="GET /api/notes/{id}")
    call(action="test", hypothesis="H1", identity="bob", request={"url": lab.url + "/api/notes/1"},
         expect={"status": 200})
    out, ok = call(action="report")
    text = (cfg.workspace / "reports" / "assessment-caps.md").read_text()
    for section in ("## Confirmed findings", "## Unresolved suspicions", "## Refuted", "## Not tested, and why"):
        assert section in text
    assert "H1 [testing] notes readable by others" in text.split("## Refuted")[0]
    assert "Endpoint never tested: DELETE /api/notes/{id}" in text
    assert "Access barrier" in text and "GET /api/notes/{id}" in text.split("Access barrier")[1]
    assert "Only one identity tried: GET /api/notes/{id}" in text


@pytest.mark.parametrize("lab_call", [NotesLab], indirect=True)
def test_registration_is_harness_run_limited_and_hidden(lab_call, cfg, ctx, tmp_path):
    from agent_harness.redact import Redactor
    from agent_harness.session_log import SessionLog
    lab, call = lab_call
    ctx.log = SessionLog(tmp_path / "logs", Redactor([]))
    out, ok = call(action="register", name="carol")
    assert ok and "identity 'carol'" in out, out
    assert len(lab.registered) == 1 and "carol" in S.active().identities
    call(action="hypothesis", title="x")
    out, ok = call(action="test", hypothesis="H1", identity="carol", request={"url": lab.url + "/api/notes"},
                   expect={"status": 200})
    assert ok and "expectation met" in out                               # the new account works as an identity
    out, ok = call(action="register", name="dave")
    assert not ok and "all used" in out                                  # the scope's limit
    out, ok = call(action="test", hypothesis="H1", identity="anonymous", request={
        "method": "POST", "url": lab.url + "/register", "body": "user=eve&password=x"})
    assert not ok and "credential submission refused" in out             # the model can't register itself
    ctx.log.close()
    log = open(ctx.log.path).read()
    username = next(iter(lab.registered))
    assert all(sid not in log for sid in lab.sessions) and username not in out


def test_registration_is_off_unless_the_scope_enables_it(cfg, ctx, tmp_path):
    cfg.assessments_dir = tmp_path / "a"
    S.activate(S.from_dict({"active": True, "targets": ["http://a.test"]}))
    out, ok = dispatch(build_tools(cfg)[0], "assessment", json.dumps({"action": "register"}), ctx)
    assert not ok and "registration is off" in out
    with pytest.raises(S.ScopeFileError):
        S.from_dict({"active": True, "targets": ["http://a.test"], "registration": {"max_accounts": 2}})


def test_eval_scorer_handles_sequences_and_clean_fixtures(tmp_path):
    from agent_harness.webevals import score, summarize
    store = Store(tmp_path / "r.json", "x")
    h = store.add_hypothesis("delete", "DELETE /api/notes/{id}", "idor", [], "", "")
    store.add_test({"hypothesis": h["id"], "kind": "test", "identity": "alice,bob", "outcome": "met", "evidence": [],
                    "steps": [{"request": {"method": "POST", "url": "http://x/api/notes"}},
                              {"request": {"method": "DELETE", "url": "http://x/api/notes/{note_id}"}}],
                    "request": {"method": "GET", "url": "http://x/api/notes/7"}, "expect": {}})
    h["status"] = "confirmed"
    s = score(store, NotesLab.GROUND_TRUTH)
    assert s["true_positives"] == ["DELETE /api/notes/{id}"] and s["recall"] == 1.0 and not s["false_positives"]
    clean = score(store, CleanLab.GROUND_TRUTH)
    assert clean["recall"] is None and len(clean["false_positives"]) == 1
    summary = summarize([{**s, "confirmed_any": True}, {**clean, "confirmed_any": True}])
    assert summary["clean_fixture_runs_without_findings"] == "0/1" and summary["mean_recall"] == 1.0


def test_eval_matrix_validates_fixtures(capsys):
    from agent_harness import webevals
    assert webevals.main(["--fixtures", "nope"]) == 2 and "unknown fixture" in capsys.readouterr().out
    assert webevals.main(["--fixtures", "dev", "--models", "a,b", "--runs", "2"]) == 2
    assert "16 web assessment(s) (2 model(s) x 4 fixture(s) x 2 run(s))" in capsys.readouterr().out
