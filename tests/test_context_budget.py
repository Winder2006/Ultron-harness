"""Context budget behaviour in long sessions: trimming leaves headroom (so it is rare), older tool-call arguments are
shortened but stay valid, the plan is restated only when it was trimmed away, a long request is condensed while the
request itself and its newest steps stay word for word, and the summary is never dropped."""
import json

from agent_harness import sessions
from agent_harness.context import (ARG_MARK, DROPPED_NOTE, KEEP_RECENT_CALLS, SUMMARY_HEADER, estimate_tokens,
                                   message_text, stub_old_tool_arguments, trim_context)
from agent_harness.loop import COMPACT_KEEP_STEPS, SUMMARIZER_PROMPT, Agent
from agent_harness.tools.planning import render_plan
from conftest import FakeClient, RecordingUI, response


def pairs_intact(msgs):
    called = {tc["id"] for m in msgs if m.get("tool_calls") for tc in m["tool_calls"]}
    answered = {m["tool_call_id"] for m in msgs if m["role"] == "tool"}
    return called == answered


def write_calls(n, size=5000):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "build it"}]
    for i in range(n):
        args = json.dumps({"path": f"pkg/mod{i}.py", "content": f"# module {i}\n" + "x = 1\n" * (size // 6)})
        msgs.append({"role": "assistant", "content": None,
                     "tool_calls": [{"id": f"w{i}", "type": "function", "function": {"name": "write_file",
                                                                                      "arguments": args}}]})
        msgs.append({"role": "tool", "tool_call_id": f"w{i}", "content": f"Wrote pkg/mod{i}.py"})
    return msgs


def test_older_tool_call_arguments_are_shortened_but_stay_valid_json():
    msgs = write_calls(10)
    before = estimate_tokens(msgs)
    notes = stub_old_tool_arguments(msgs, budget=1)
    assert notes and estimate_tokens(msgs) < before / 2
    calls = [m for m in msgs if m.get("tool_calls")]
    for i, m in enumerate(calls):
        args = json.loads(m["tool_calls"][0]["function"]["arguments"])          # still valid JSON
        assert args["path"] == f"pkg/mod{i}.py"                                  # short values are kept
        if i < len(calls) - KEEP_RECENT_CALLS:
            assert ARG_MARK in args["content"] and args["content"].startswith(f"# module {i}")
        else:
            assert ARG_MARK not in args["content"] and len(args["content"]) > 4000
    assert pairs_intact(msgs)
    again = json.dumps(msgs)
    stub_old_tool_arguments(msgs, budget=1)
    assert json.dumps(msgs) == again                                             # idempotent


def test_arguments_that_are_not_json_are_left_alone():
    msgs = write_calls(6)
    msgs[2]["tool_calls"][0]["function"]["arguments"] = "not json " * 200
    stub_old_tool_arguments(msgs, budget=1)
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == "not json " * 200


def test_the_summary_is_never_dropped():
    msgs = [{"role": "system", "content": "s"},
            {"role": "user", "content": SUMMARY_HEADER + "Goal: the scraper. Done: a.py."},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": "old question " + "Q" * 20_000},
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": "current question"}]
    notes = trim_context(msgs, budget=2_000)
    assert any("dropped 1" in n for n in notes)
    assert msgs[1]["content"].startswith(SUMMARY_HEADER)
    assert msgs[-1]["content"] == DROPPED_NOTE + "current question" and len(msgs) == 4


def _grow(agent, steps, chars=4000, start=0):
    for i in range(start, start + steps):
        agent.messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"r{i}", "type": "function", "function": {"name": "read_file", "arguments": f'{{"path": "f{i}"}}'}}]})
        agent.messages.append({"role": "tool", "tool_call_id": f"r{i}", "content": f"file {i}\n" + "y" * chars})
        agent._fit_context()


def _trims(ui):
    return sum(1 for name, args in ui.events if name == "notice" and "Context reduced" in args[0])


def test_trimming_leaves_headroom_so_it_happens_now_and_then(cfg, ctx, tools):
    cfg.context_token_budget = 20_000
    ui = RecordingUI()
    agent = Agent(cfg, FakeClient([]), tools, ctx, ui=ui)
    agent.messages.append({"role": "user", "content": "read everything"})
    sizes = []
    for i in range(60):
        _grow(agent, 1, start=i)
        sizes.append(estimate_tokens(agent.messages))
    assert max(sizes) <= 20_000
    assert 3 <= _trims(ui) <= 15                    # trimming to just under the budget would trim ~45 times
    assert pairs_intact(agent.messages) and agent.messages[1]["content"] == "read everything"


def test_the_plan_is_restated_when_it_was_trimmed_away_and_never_piles_up(cfg, ctx, tools):
    cfg.context_token_budget = 12_000
    ui = RecordingUI()
    agent = Agent(cfg, FakeClient([]), tools, ctx, ui=ui)
    agent.ctx.plan = [{"step": f"step number {i}: do a fairly long piece of the work on module {i} and check it twice",
                       "status": "pending"} for i in range(6)]
    plan_text = render_plan(agent.ctx.plan)
    steps = "\n".join(plan_text.splitlines()[1:])
    assert len("Plan saved.\n" + plan_text) > 450      # long enough to be trimmed, which loses most of the steps
    agent.messages.append({"role": "user", "content": "go"})
    agent.messages.append({"role": "assistant", "content": None, "tool_calls": [
        {"id": "p", "type": "function", "function": {"name": "update_plan", "arguments": "{}"}}]})
    agent.messages.append({"role": "tool", "tool_call_id": "p", "content": "Plan saved.\n" + plan_text})
    restatements = []
    original = agent._append_note
    agent._append_note = lambda note: (restatements.append(note) if "Your current plan" in note else None,
                                       original(note))
    _grow(agent, 40)
    texts = [message_text(m) for m in agent.messages]
    assert restatements and len(restatements) <= _trims(ui)        # only on trims that lost it
    assert sum(t.count("Your current plan") for t in texts) <= 2   # old restatements get trimmed, they don't pile up
    assert any(steps in t for t in texts)                          # and the plan is visible now


def test_the_plan_is_not_restated_while_it_is_still_visible(cfg, ctx, tools):
    cfg.context_token_budget = 12_000
    agent = Agent(cfg, FakeClient([]), tools, ctx, ui=RecordingUI())
    agent.ctx.plan = [{"step": "only step", "status": "in_progress"}]
    agent.messages.append({"role": "user", "content": "go " + render_plan(agent.ctx.plan)})   # never trimmed
    _grow(agent, 30)
    assert not any("Your current plan" in message_text(m) for m in agent.messages)


def test_a_long_request_is_condensed_keeping_the_request_and_its_newest_steps(cfg, ctx, tools):
    cfg.summarize_context = True
    cfg.context_token_budget = 8_000
    client = FakeClient([response(content="Goals: a scraper. Done so far: wrote a.py. Open items: tests.")])
    agent = Agent(cfg, client, tools, ctx, ui=RecordingUI())
    agent.messages.append({"role": "user", "content": "Build the municode scraper"})
    for i in range(20):        # long reasoning text in each step: stubbing tool outputs alone can't make room
        agent.messages.append({"role": "assistant", "content": f"step {i}: " + "thinking " * 300, "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}]})
        agent.messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i}"})
    agent._fit_context()
    msgs = agent.messages
    assert msgs[1]["content"].startswith(SUMMARY_HEADER) and "wrote a.py" in msgs[1]["content"]
    assert msgs[3] == {"role": "user", "content": "Build the municode scraper"}
    kept = [m for m in msgs[4:] if m["role"] == "assistant"]
    assert len(kept) == COMPACT_KEEP_STEPS and kept[-1]["content"].startswith("step 19:")
    assert msgs[4]["role"] == "assistant" and pairs_intact(msgs)
    sessions.validate(msgs)                                                      # still a valid conversation
    sent = client.requests[0]["messages"]
    assert sent[0]["content"] == SUMMARIZER_PROMPT and "tools" not in client.requests[0]
    assert "CURRENT REQUEST" in sent[1]["content"] and "Build the municode scraper" in sent[1]["content"]
    assert "WORK ON THE CURRENT REQUEST SO FAR" in sent[1]["content"] and "step 3:" in sent[1]["content"]
    assert "step 19:" not in sent[1]["content"]                                  # kept steps aren't summarized
    assert estimate_tokens(msgs) <= 8_000


def test_the_summarizer_is_asked_for_a_handoff_note_not_a_reply():
    assert "not a reply to the user" in SUMMARIZER_PROMPT
    assert "Never say the work is finished" in SUMMARIZER_PROMPT and "Open items" in SUMMARIZER_PROMPT
