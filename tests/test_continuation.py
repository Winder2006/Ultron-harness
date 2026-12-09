"""Assessment orchestration (no model, no credits): progress-based continuation instead of a fixed call limit, the
discovery inventory, runner output kept outside the conversation, assessment-mode context trimming, and per-call
token logging."""
import json

import pytest

from agent_harness import profiles
from agent_harness import scope as S
from agent_harness.assessment import Store, candidate_roots
from agent_harness.labapp import USERS, LabApp
from agent_harness.tools import build_tools, dispatch
from conftest import FakeClient, response, tool_call


@pytest.fixture
def lab_env(cfg, ctx, tmp_path):
    lab = LabApp().start()
    cfg.profiles_dir, cfg.assessments_dir = tmp_path / "profiles", tmp_path / "assessments"
    for name in USERS:
        profiles.save(cfg.profiles_dir, name, lab.storage_state(name), None)
    S.activate(S.from_dict({"active": True, "name": "orchestration", "labs": [lab.url], "max_requests": 2000}))
    cfg.critic = False
    yield lab
    lab.stop()


def _hyp(i):
    return response(tool_calls=[tool_call("assessment", json.dumps({"action": "hypothesis", "title": f"idea {i}"}),
                                          id=f"h{i}")])


def _idle(i):
    return response(tool_calls=[tool_call("assessment_view", json.dumps({"action": "list"}), id=f"v{i}")])


def test_progress_earns_more_batches_instead_of_stopping_at_the_call_limit(lab_env, cfg, ctx):
    from agent_harness.loop import Agent
    cfg.max_iterations, cfg.assessment_batch, cfg.assessment_max_calls = 6, 5, 40
    # 15 calls that each record a hypothesis, then a final answer: needs checkpoints past the first 6 calls.
    script = [_hyp(i) for i in range(15)] + [response(content="report")] * 10
    agent = Agent(cfg, FakeClient(lambda n: script[n - 1]), build_tools(cfg)[0], ctx)
    result = agent.run_task("assess")
    assert result.stop_reason == "final" and len(Store.open(cfg).data["hypotheses"]) == 15
    checkpoints = [m["content"] for m in agent.messages if m["role"] == "user" and "Harness checkpoint" in m["content"]]
    assert len(checkpoints) >= 2 and "hypotheses +" in checkpoints[0]


def test_stalled_batches_end_the_assessment(lab_env, cfg, ctx):
    from agent_harness.loop import MAX_STALLED_BATCHES, Agent
    cfg.max_iterations, cfg.assessment_batch, cfg.assessment_max_calls = 5, 5, 100
    agent = Agent(cfg, FakeClient(lambda n: _idle(n)), build_tools(cfg)[0], ctx)
    result = agent.run_task("assess")
    assert result.stop_reason == "max_iterations"
    checkpoints = [m["content"] for m in agent.messages if m["role"] == "user" and "Harness checkpoint" in m["content"]]
    assert len(checkpoints) == MAX_STALLED_BATCHES - 1 and "no progress" in checkpoints[0]
    assert len(agent.turn_history) == MAX_STALLED_BATCHES            # first batch + one more, then stop


def test_hard_ceiling_holds_even_while_progressing(lab_env, cfg, ctx):
    from agent_harness.loop import Agent
    cfg.max_iterations, cfg.assessment_batch, cfg.assessment_max_calls = 5, 5, 12
    agent = Agent(cfg, FakeClient(lambda n: _hyp(n)), build_tools(cfg)[0], ctx)
    result = agent.run_task("assess")
    calls = sum(len(t["tools"]) for t in agent.turn_history)
    assert result.stop_reason == "max_iterations" and calls == 11   # + 1 final wrap-up report = 12 model calls
    assert len(agent.turn_history) == 3            # 5 + 5 + 2, then a clean stop (no empty zero-call batches)


def test_inventory_extraction_and_completeness(lab_env, cfg, ctx):
    lab = lab_env
    assert candidate_roots("Disallow: /admin/\nAllow: /public/x") == [("/admin/", "robots.txt disallow"),
                                                                        ("/public/", "robots.txt allow")]
    assert candidate_roots('<a href=/search?q=1> <a href="/static/a.js"> "/api/orders/101"') == \
        [("/api/", "link or path in a response")]
    tools = build_tools(cfg)[0]

    def call(**a):
        return dispatch(tools, "assessment", json.dumps(a), ctx)
    call(action="compare", request={"url": lab.url + "/robots.txt"}, identities=["anonymous", "alice"])
    out, _ = call(action="inventory")
    assert f"{lab.url}/admin/ [pending] from robots.txt disallow" in out
    store = Store.open(cfg)
    assert store.pending_candidates()[0].endswith("/admin/")         # robots.txt areas come first
    assert any(i.startswith("unexplored areas") for i in store.unfinished())
    out, ok = call(action="inventory", url=lab.url + "/api/", status="deferred", note="covered by tests")
    assert ok and "[deferred]" in out
    out, ok = call(action="inventory", url=lab.url + "/admin/", status="deferred")
    assert not ok and "say why" in out
    store = Store.open(cfg)
    store.note_candidates(lab.url + "/", "Disallow: /elsewhere/", in_scope=lambda u: False)
    assert store.data["inventory"][lab.url + "/elsewhere/"]["status"] == "blocked"   # a lead, not authorization


def test_discover_without_url_takes_the_next_candidate(lab_env, cfg, ctx):
    from pathlib import Path
    from agent_harness.config import SANDBOX_DIR
    from agent_harness.tools.shell import sandbox_works
    tools_dir = next((d for d in (SANDBOX_DIR / "tools", Path.home() / "agent-sandbox" / "tools")
                      if (d / "bin" / "ffuf").is_file()), None)
    if tools_dir is None or not sandbox_works(str(cfg.workspace))[0]:
        pytest.skip("ffuf or the sandbox is unavailable")
    lab = lab_env
    cfg.shell_sandbox, cfg.tools_dir = True, tools_dir
    (cfg.workspace / "w.txt").write_text("export\nusers\nnope\n")
    tools = build_tools(cfg)[0]

    def call(**a):
        return dispatch(tools, "assessment", json.dumps(a), ctx)
    call(action="compare", request={"url": lab.url + "/robots.txt"}, identities=["anonymous", "alice"])
    out, ok = call(action="discover", identity="alice", wordlist="w.txt")
    assert ok and f"Discovery of {lab.url}/admin/" in out and "/admin/export" in out, out
    assert Store.open(cfg).data["inventory"][lab.url + "/admin/"]["status"] == "explored"


def test_runner_output_is_kept_in_the_record_and_excerpted(lab_env, cfg, ctx):
    from agent_harness.tools.shell import sandbox_works
    if not sandbox_works(str(cfg.workspace))[0]:
        pytest.skip("bubblewrap sandbox unavailable")
    lab = lab_env
    cfg.shell_sandbox = True
    cfg.shell_output_chars = 50_000
    tools = build_tools(cfg)[0]
    out, ok = dispatch(tools, "run_network", json.dumps({"command": f"curl -s {lab.url}/robots.txt; seq 1 3000"}), ctx)
    assert "characters not shown; the full output is R1" in out and len(out) < 6000, out[:500]
    full = Store.open(cfg).artifact("R1")["text"]
    assert "2999" in full and "Disallow: /admin/" in full
    assert Store.open(cfg).pending_candidates()                      # the runner output fed the inventory
    page, _ = dispatch(tools, "assessment_view", json.dumps({"action": "show", "id": "R1", "offset": 6000}), ctx)
    assert "characters 6000-" in page


def test_assessment_mode_trims_old_outputs_without_an_llm_summary(lab_env, cfg, ctx):
    from agent_harness.loop import ASSESS_STUB, Agent
    fake = FakeClient([])
    agent = Agent(cfg, fake, build_tools(cfg)[0], ctx)
    for i in range(20):
        agent.messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"t{i}", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}]})
        agent.messages.append({"role": "tool", "tool_call_id": f"t{i}", "content": "x" * 6000})
    agent._fit_context()
    tool_msgs = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert tool_msgs[0] == ASSESS_STUB and tool_msgs[-1] == "x" * 6000      # recent outputs stay whole
    assert fake.requests == []                                         # no summary call was made


def test_each_model_call_logs_its_token_usage(lab_env, cfg, ctx, tmp_path):
    from agent_harness.loop import Agent
    from agent_harness.redact import Redactor
    from agent_harness.session_log import SessionLog
    log = SessionLog(tmp_path / "logs", Redactor([]))
    agent = Agent(cfg, FakeClient([response(content="hi", prompt=1234, completion=56)]), build_tools(cfg)[0], ctx,
                  log=log)
    agent.run_turn("hello")
    log.close()
    events = [json.loads(line) for line in open(log.path)]
    usage = [e for e in events if (e.get("type") or e.get("event")) == "llm_usage"]
    assert usage and usage[0]["prompt"] == 1234 and usage[0]["completion"] == 56 and usage[0]["tool_schema_chars"] > 0


def test_robots_candidates_are_queued_before_link_candidates(tmp_path):
    store = Store(tmp_path / "r.json", "x")
    store.note_candidates("http://a.test/", '<a href="/aaa/page">x</a>')      # found in a link, sorts first
    store.note_candidates("http://a.test/", "Disallow: /zzz/")                # robots.txt: an unlinked area
    assert store.pending_candidates() == ["http://a.test/zzz/", "http://a.test/aaa/"]
