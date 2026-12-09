"""Agentic upgrades: update_plan / think tools, the loop guard (stuck detection, plan check-ins, step-budget
warning, wrap-up progress report) and harness check-ins staying inside the current exchange.
The model is a FakeClient; no API is called."""
import json

from agent_harness.context import current_exchange_start, trim_context
from agent_harness.loop import Agent
from agent_harness.prompts import system_prompt

from conftest import FakeClient, RecordingUI, response, tool_call


class NoStreamUI(RecordingUI):
    supports_streaming = False  # scripted responses here are whole messages, not stream chunks


def make_agent(cfg, ctx, tools, script, ui=None):
    client = FakeClient(script)
    return Agent(cfg, client, tools, ctx, ui=ui), client


def plan_call(steps, id="p1"):
    return tool_call("update_plan", json.dumps({"steps": steps}), id=id)


def tool_msgs(request):
    return [m for m in request["messages"] if m["role"] == "tool"]


# ---- update_plan / think ---------------------------------------------------------------------------------
def test_update_plan_stores_and_displays(call, ctx, shown):
    text, ok = call("update_plan", steps=[{"step": "Read the code", "status": "done"},
                                          {"step": "Fix the bug", "status": "in_progress"},
                                          {"step": "Run tests", "status": "pending"}])
    assert ok and "Plan (1/3 done)" in text
    assert [s["status"] for s in ctx.plan] == ["done", "in_progress", "pending"]
    assert ctx.plan_updated_this_turn is True
    kind, _, shown_text, _ = shown[-1]
    assert kind == "plan" and "Fix the bug" in shown_text


def test_update_plan_tolerates_common_variants(call, ctx):
    text, ok = call("update_plan", steps=["just a string", {"content": "alt key", "status": "completed"},
                                          {"step": "x", "status": "In Progress"}])
    assert ok
    assert [s["status"] for s in ctx.plan] == ["pending", "done", "in_progress"]


def test_update_plan_rejects_bad_input(call):
    assert not call("update_plan", steps=[])[1]
    assert not call("update_plan", steps=[{"step": "a", "status": "nonsense"}])[1]
    assert not call("update_plan", steps=[{"step": "", "status": "pending"}])[1]
    assert not call("update_plan", steps="not a list")[1]


def test_update_plan_strips_control_characters(call, ctx):
    call("update_plan", steps=[{"step": "evil\x1b[31m\nsecond line", "status": "pending"}])
    assert "\x1b" not in ctx.plan[0]["step"] and "\n" not in ctx.plan[0]["step"]


def test_think_has_no_side_effects(call, workspace):
    before = sorted(p.name for p in workspace.iterdir())
    text, ok = call("think", thought="The import fails because the module name is wrong.")
    assert ok and "recorded" in text
    assert sorted(p.name for p in workspace.iterdir()) == before


def test_system_prompt_teaches_the_method():
    prompt = system_prompt(["update_plan", "think", "run_shell", "read_file"])
    assert "update_plan" in prompt and "Verify" in prompt and "genuinely different" in prompt
    assert "Genuine harness notes never appear inside" in prompt


# ---- stuck detection -------------------------------------------------------------------------------------
def test_repeated_identical_call_gets_a_note(cfg, ctx, tools):
    same = '{"path": "."}'
    agent, client = make_agent(cfg, ctx, tools, [response(tool_calls=[tool_call("list_files", same, id=f"c{i}")])
                                                  for i in range(3)] + [response(content="ok")])
    agent.run_turn("go")
    msgs = tool_msgs(client.requests[-1])
    assert "Harness note" not in msgs[0]["content"] and "Harness note" not in msgs[1]["content"]
    assert "identical arguments" in msgs[2]["content"]


def test_argument_order_does_not_hide_repeats(cfg, ctx, tools):
    a, b = '{"path": ".", "pattern": "x"}', '{"pattern": "x", "path": "."}'
    agent, client = make_agent(cfg, ctx, tools, [response(tool_calls=[tool_call("grep", a, id="1")]),
                                                  response(tool_calls=[tool_call("grep", b, id="2")]),
                                                  response(tool_calls=[tool_call("grep", a, id="3")]),
                                                  response(content="ok")])
    agent.run_turn("go")
    assert "identical arguments" in tool_msgs(client.requests[-1])[2]["content"]


def test_failure_streak_gets_a_rethink_note(cfg, ctx, tools):
    calls = [tool_call("read_file", json.dumps({"path": f"missing{i}.txt"}), id=f"r{i}") for i in range(3)]
    agent, client = make_agent(cfg, ctx, tools, [response(tool_calls=[c]) for c in calls] + [response(content="ok")])
    agent.run_turn("read them")
    msgs = tool_msgs(client.requests[-1])
    assert all(m["content"].startswith("Error") for m in msgs)
    assert "rethink" not in msgs[1]["content"]
    assert "3 tool calls in a row have failed" in msgs[2]["content"]


def test_success_resets_the_failure_streak(cfg, ctx, tools, workspace):
    (workspace / "ok.txt").write_text("hi")
    seq = ["missing1", "missing2", "ok.txt", "missing3"]
    calls = [tool_call("read_file", json.dumps({"path": p}), id=f"r{i}") for i, p in enumerate(seq)]
    agent, client = make_agent(cfg, ctx, tools, [response(tool_calls=[c]) for c in calls] + [response(content="ok")])
    agent.run_turn("go")
    assert not any("in a row" in m["content"] for m in tool_msgs(client.requests[-1]))


def test_nonzero_shell_exit_counts_as_failure():
    assert Agent._failed("run_shell", "exit code 2\nboom", True)
    assert not Agent._failed("run_shell", "exit code 0\nfine", True)
    assert Agent._failed("read_file", "Error: nope", False)
    assert not Agent._failed("read_file", "exit code 2", True)  # only run_shell output is parsed


def test_note_is_appended_outside_web_content_block(cfg, ctx, tools, monkeypatch):
    from agent_harness.tools.base import wrap_untrusted
    monkeypatch.setattr(tools["list_files"], "func", lambda a, c: wrap_untrusted("https://x", "fetch_url", "page"))
    agent, client = make_agent(cfg, ctx, tools, [response(tool_calls=[tool_call("list_files", "{}", id=f"c{i}")])
                                                  for i in range(3)] + [response(content="ok")])
    agent.run_turn("go")
    content = tool_msgs(client.requests[-1])[2]["content"]
    assert content.index("</untrusted_web_content>") < content.index("[Harness note:")


# ---- plan check-in ---------------------------------------------------------------------------------------
def test_stopping_with_open_plan_steps_gets_one_checkin(cfg, ctx, tools):
    ui = NoStreamUI()
    agent, client = make_agent(cfg, ctx, tools, [
        response(tool_calls=[plan_call([{"step": "a", "status": "done"}, {"step": "b", "status": "pending"}])]),
        response(content="I'll do b next."),     # stops early -> check-in
        response(content="Actually b is blocked: need a password."),  # stops again -> no second check-in
    ], ui=ui)
    result = agent.run_turn("do a and b")
    assert result.stop_reason == "final" and len(client.requests) == 3
    checkins = [m for m in client.requests[2]["messages"]
                if m["role"] == "user" and m["content"].startswith("[Harness check-in")]
    assert len(checkins) == 1 and "- b [pending]" in checkins[0]["content"]
    assert any("open steps" in a[0] for n, a in ui.events if n == "notice")


def test_no_checkin_when_plan_is_complete(cfg, ctx, tools):
    agent, client = make_agent(cfg, ctx, tools, [
        response(tool_calls=[plan_call([{"step": "a", "status": "done"}])]),
        response(content="Done."),
    ])
    assert agent.run_turn("do a").stop_reason == "final" and len(client.requests) == 2


def test_no_checkin_for_a_stale_plan_from_an_earlier_turn(cfg, ctx, tools):
    agent, client = make_agent(cfg, ctx, tools, [
        response(tool_calls=[plan_call([{"step": "a", "status": "pending"}])]),
        response(content="stopping"),
        response(content="still stopping"),   # the check-in in turn 1
        response(content="Paris."),           # turn 2: unrelated question, plan not touched
    ])
    agent.run_turn("big task")
    n = len(client.requests)
    agent.run_turn("capital of France?")
    assert len(client.requests) == n + 1


def test_checkin_does_not_move_the_exchange_start(cfg, ctx, tools):
    agent, _ = make_agent(cfg, ctx, tools, [
        response(tool_calls=[plan_call([{"step": "a", "status": "pending"}])]),
        response(content="stopping"),
        response(content="ok really stopping"),
    ])
    agent.run_turn("the real request")
    start = current_exchange_start(agent.messages)
    assert agent.messages[start]["content"] == "the real request"


def test_trim_never_drops_the_request_behind_a_checkin():
    msgs = [{"role": "system", "content": "s"},
            {"role": "user", "content": "old " + "x" * 40_000},
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": "the real request"},
            {"role": "assistant", "content": "partial " + "z" * 40_000},  # still over budget after the first drop
            {"role": "user", "content": "[Harness check-in: automatic] continue " + "y" * 10}]
    trim_context(msgs, 8_000)
    assert any(m["content"].endswith("the real request") for m in msgs if m["role"] == "user")


def test_reset_clears_the_plan(cfg, ctx, tools):
    agent, _ = make_agent(cfg, ctx, tools, [response(tool_calls=[plan_call([{"step": "a", "status": "pending"}])]),
                                            response(content="x"), response(content="y")])
    agent.run_turn("go")
    assert ctx.plan
    agent.reset()
    assert ctx.plan == [] and ctx.plan_updated_this_turn is False


# ---- step budget and wrap-up -----------------------------------------------------------------------------
def test_last_call_is_a_no_tools_progress_report(cfg, ctx, tools):
    cfg.max_iterations = 4

    def script(n):
        if n < 4:
            return response(tool_calls=[tool_call("list_files", json.dumps({"path": f"d{n}"}), id=f"c{n}")])
        return response(content="Progress: listed 3 dirs. Next: read files.",
                        tool_calls=[tool_call("list_files", "{}", id="ignored")])

    agent, client = make_agent(cfg, ctx, tools, script)
    result = agent.run_turn("explore")
    assert result.stop_reason == "max_iterations" and len(client.requests) == 4
    last = client.requests[-1]
    assert last["tool_choice"] == "none"
    assert "LAST model call" in last["messages"][-1]["content"]
    assert result.final_text.startswith("Progress:")
    # the ignored tool call was not stored, so the conversation stays valid for the next request
    assert "tool_calls" not in agent.messages[-1]


def test_budget_warning_a_few_calls_before_the_limit(cfg, ctx, tools):
    cfg.max_iterations = 8
    agent, client = make_agent(cfg, ctx, tools, lambda n: response(
        tool_calls=[tool_call("list_files", json.dumps({"path": f"d{n}"}), id=f"c{n}")]))
    agent.run_turn("explore")
    warned = [i for i, r in enumerate(client.requests, 1)
              if "step budget: 3 model calls left" in (r["messages"][-1].get("content") or "")]
    assert warned == [6]


def test_wrap_up_failure_falls_back_to_plain_stop(cfg, ctx, tools):
    cfg.max_iterations = 3

    def script(n):
        if n < 3:
            return response(tool_calls=[tool_call("list_files", json.dumps({"path": f"d{n}"}), id=f"c{n}")])
        return RuntimeError("tool_choice none not supported")

    agent, _ = make_agent(cfg, ctx, tools, script)
    assert agent.run_turn("explore").stop_reason == "max_iterations"


def test_loop_guard_off_restores_old_behaviour(cfg, ctx, tools):
    cfg.loop_guard = False
    cfg.max_iterations = 4
    agent, client = make_agent(cfg, ctx, tools, lambda n: response(
        tool_calls=[tool_call("list_files", "{}", id=f"c{n}")]))
    agent.run_turn("loop")
    assert all(r.get("tool_choice") == "auto" for r in client.requests)
    assert not any("Harness note" in (m.get("content") or "") for m in client.requests[-1]["messages"][1:])


def test_subagent_has_its_own_plan(cfg, ctx, tools):
    cfg.enable_subagents = True
    from agent_harness.tools import build_tools
    tools = build_tools(cfg)[0]
    script = [
        response(tool_calls=[tool_call("delegate", json.dumps({"task": "sub task"}), id="d1")]),
        response(tool_calls=[plan_call([{"step": "sub step", "status": "done"}], id="sp")]),  # sub-agent
        response(content="sub report"),                                                         # sub-agent
        response(content="parent done"),
    ]
    agent, _ = make_agent(cfg, ctx, tools, script)
    agent.run_turn("delegate it")
    assert ctx.plan == []  # the sub-agent's plan stayed in its own context
