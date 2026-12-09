"""Liveness: nothing the agent loop waits on may freeze the turn.

Each test simulates a stuck dependency (a tool that never returns, one that swallows exceptions, a blocked
pipe, a model that never finishes, an interrupted tool call) and checks that the loop gets control back
within a bound and keeps going. Every stuck thing here is itself bounded (sleeps of ~8s at most) so that if a
protection is removed, the test FAILS on its timing assertion instead of hanging the suite.
"""
from __future__ import annotations

import os
import subprocess
import time

import pytest

from agent_harness import watchdog
from agent_harness.loop import Agent
from agent_harness.sessions import validate
from agent_harness.tools import build_tools, dispatch
from agent_harness.tools.base import Tool

from conftest import FakeClient, RecordingUI, chunk, response, tool_call

STUCK_S = 8       # how long a simulated stuck dependency blocks (bounded, see module docstring)
LIMIT_S = 1       # the hard limit used in these tests
SLACK_S = 2.5     # allowed overshoot


def stuck_tool(name, func, **kw):
    return Tool(name, "test tool", {"type": "object", "properties": {}}, func, **kw)


def timed(fn):
    start = time.monotonic()
    out = fn()
    return out, time.monotonic() - start


@pytest.fixture
def limited(cfg):
    cfg.tool_timeout = LIMIT_S
    cfg.model_timeout = LIMIT_S
    return cfg


# ---- tool calls ---------------------------------------------------------------------------------------------

def test_sleeping_tool_is_stopped(limited, ctx):
    tools = {"slow": stuck_tool("slow", lambda a, c: time.sleep(STUCK_S) or "done")}
    (out, ok), elapsed = timed(lambda: dispatch(tools, "slow", "{}", ctx))
    assert not ok and "did not finish within 1s" in out and "turn continues" in out
    assert elapsed < LIMIT_S + SLACK_S


def test_tool_that_swallows_exceptions_is_still_stopped(limited, ctx):
    def stubborn(args, c):
        end = time.monotonic() + STUCK_S
        while time.monotonic() < end:
            try:
                time.sleep(0.2)
            except Exception:  # a sloppy tool: must not be able to swallow the watchdog
                pass
        return "done"

    tools = {"stubborn": stuck_tool("stubborn", stubborn)}
    (out, ok), elapsed = timed(lambda: dispatch(tools, "stubborn", "{}", ctx))
    assert not ok and "did not finish" in out and elapsed < LIMIT_S + SLACK_S


def test_tool_blocked_on_a_pipe_is_stopped(limited, ctx):
    r, w = os.pipe()

    def blocked(args, c):
        return os.read(r, 1)  # nobody ever writes

    tools = {"blocked": stuck_tool("blocked", blocked)}
    try:
        (out, ok), elapsed = timed(lambda: dispatch(tools, "blocked", "{}", ctx))
    finally:
        os.close(r)
        os.close(w)
    assert not ok and "did not finish" in out and elapsed < LIMIT_S + SLACK_S


def test_catastrophic_regex_is_stopped(limited, ctx):
    """browser_search_code / view_source run model-supplied regexes; a pathological one must not freeze the turn
    (Python's regex engine checks for signals, so the watchdog can interrupt it)."""
    import re

    tools = {"rx": stuck_tool("rx", lambda a, c: str(re.search(r"(a+)+$", "a" * 60 + "b")))}
    (out, ok), elapsed = timed(lambda: dispatch(tools, "rx", "{}", ctx))
    assert not ok and "did not finish" in out and elapsed < LIMIT_S + SLACK_S


def test_cleanup_that_hangs_is_interrupted_too(limited, ctx, monkeypatch):
    monkeypatch.setattr(watchdog, "REFIRE_S", 0.5)

    def bad_cleanup(args, c):
        try:
            time.sleep(STUCK_S)
        finally:
            time.sleep(STUCK_S)  # cleanup that itself gets stuck
        return "done"

    tools = {"bad": stuck_tool("bad", bad_cleanup)}
    (out, ok), elapsed = timed(lambda: dispatch(tools, "bad", "{}", ctx))
    assert not ok and "did not finish" in out and elapsed < LIMIT_S + 0.5 + SLACK_S


def test_waiting_for_approval_does_not_count(limited, ctx):
    def slow_human(*a):
        time.sleep(LIMIT_S + 1)  # the user takes longer than the limit to answer
        return True

    ctx.approver = slow_human

    def asks(args, c):
        return "approved" if c.approver("cmd", "/w", [], "shell") is True else "denied"

    tools = {"asks": stuck_tool("asks", asks)}
    out, ok = dispatch(tools, "asks", "{}", ctx)
    assert ok and out == "approved"
    assert ctx.approver is slow_human  # restored after the call


def test_clock_resumes_after_approval(limited, ctx):
    ctx.approver = lambda *a: True

    def asks_then_hangs(args, c):
        c.approver("cmd", "/w", [], "shell")
        time.sleep(STUCK_S)
        return "done"

    tools = {"t": stuck_tool("t", asks_then_hangs)}
    (out, ok), elapsed = timed(lambda: dispatch(tools, "t", "{}", ctx))
    assert not ok and "did not finish" in out and elapsed < LIMIT_S + SLACK_S


def test_limit_zero_disables_the_watchdog(cfg, ctx):
    cfg.tool_timeout = 0
    tools = {"t": stuck_tool("t", lambda a, c: time.sleep(1.5) or "done")}
    assert dispatch(tools, "t", "{}", ctx) == ("done", True)


def test_every_tool_is_covered_except_delegate(cfg):
    cfg.enable_browser = True
    cfg.enable_subagents = True
    tools = build_tools(cfg)[0]
    assert tools, "no tools built"
    exempt = {n for n, t in tools.items() if not t.hard_timeout}
    assert exempt <= {"delegate"}, f"tools outside the watchdog: {exempt - {'delegate'}}"


def test_shell_command_is_killed_when_cut_off(limited, ctx, approver):
    approver.answers = [True]
    ctx.cfg.shell_timeout = 30
    tools = build_tools(ctx.cfg)[0]
    try:
        (out, ok), elapsed = timed(lambda: dispatch(tools, "run_shell", '{"command": "sleep 47"}', ctx))
        assert not ok and "did not finish" in out and "killed" in out
        assert elapsed < LIMIT_S + SLACK_S
        time.sleep(0.3)
        left = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", "^sleep 47$"], capture_output=True, text=True)
        assert left.stdout.strip() == "", "the command kept running after it was cut off"
    finally:
        subprocess.run(["pkill", "-u", str(os.getuid()), "-f", "^sleep 47$"])


# ---- the loop keeps going -----------------------------------------------------------------------------------

def test_loop_continues_after_a_stuck_tool(limited, ctx):
    tools = {"slow": stuck_tool("slow", lambda a, c: time.sleep(STUCK_S) or "done")}
    client = FakeClient([response(tool_calls=[tool_call("slow", "{}")]), response(content="Recovered.")])
    agent = Agent(limited, client, tools, ctx)
    result, elapsed = timed(lambda: agent.run_turn("go"))
    assert result.stop_reason == "final" and result.final_text == "Recovered."
    assert len(client.requests) == 2  # the model was called again after the stuck tool
    tool_msg = [m for m in client.requests[1]["messages"] if m["role"] == "tool"][0]
    assert "did not finish" in tool_msg["content"]
    assert elapsed < LIMIT_S + SLACK_S


def test_model_stream_that_never_finishes_is_stopped(limited, ctx, tools):
    def endless():
        end = time.monotonic() + STUCK_S
        while time.monotonic() < end:
            time.sleep(0.1)
            yield chunk(content="la ")

    client = FakeClient([endless()])
    ui = RecordingUI()
    agent = Agent(limited, client, tools, ctx, ui=ui)
    result, elapsed = timed(lambda: agent.run_turn("hi"))
    assert result.stop_reason == "api_error" and elapsed < LIMIT_S + SLACK_S
    assert "MODEL_TIMEOUT" in "".join(str(a) for n, a in ui.events if n == "error")


def test_model_request_that_never_answers_is_stopped(limited, ctx, tools):
    limited.stream = False
    client = FakeClient(lambda n: time.sleep(STUCK_S) or response(content="late"))
    agent = Agent(limited, client, tools, ctx)
    result, elapsed = timed(lambda: agent.run_turn("hi"))
    assert result.stop_reason == "api_error" and elapsed < LIMIT_S + SLACK_S


def test_next_turn_works_after_a_model_timeout(limited, ctx, tools):
    limited.stream = False
    script = [None, response(content="Back.")]

    def item(n):
        if n == 1:
            time.sleep(STUCK_S)
        return script[n - 1]

    agent = Agent(limited, FakeClient(item), tools, ctx)
    assert agent.run_turn("hi").stop_reason == "api_error"
    assert agent.run_turn("continue").final_text == "Back."


def test_stuck_summary_request_does_not_stop_the_turn(limited, ctx, tools):
    limited.stream = False
    limited.summarize_context = True
    limited.context_token_budget = 8_000

    def item(n):
        if n == 1:
            time.sleep(STUCK_S)  # the summary call hangs
            return response(content="summary")
        return response(content="Done.")

    agent = Agent(limited, FakeClient(item), tools, ctx)
    for i in range(4):
        agent.messages += [{"role": "user", "content": f"old question {i} " + "x" * 9000},
                           {"role": "assistant", "content": f"old answer {i}"}]
    result, elapsed = timed(lambda: agent.run_turn("new question"))
    assert result.final_text == "Done." and elapsed < LIMIT_S + SLACK_S


# ---- interrupted tool calls -----------------------------------------------------------------------------------

def test_interrupted_tool_call_is_repaired(cfg, ctx):
    def interrupted(args, c):
        raise KeyboardInterrupt  # what Ctrl+C does mid-tool

    tools = {"t": stuck_tool("t", interrupted), "ok": stuck_tool("ok", lambda a, c: "fine")}
    client = FakeClient([
        response(tool_calls=[tool_call("ok", "{}", id="a"), tool_call("t", "{}", id="b"),
                             tool_call("ok", "{}", id="c")]),
        response(content="Carrying on."),
    ])
    agent = Agent(cfg, client, tools, ctx)
    with pytest.raises(KeyboardInterrupt):
        agent.run_turn("go")
    assert agent.repair_unanswered_tool_calls() == 2  # b (interrupted) and c (never started)
    validate(agent.messages)  # what autosave / --resume checks
    assert agent.run_turn("continue").final_text == "Carrying on."
    sent = client.requests[1]["messages"]
    answered = {m["tool_call_id"]: m["content"] for m in sent if m["role"] == "tool"}
    assert answered["a"] == "fine" and "interrupted" in answered["b"] and "interrupted" in answered["c"]
    i = next(i for i, m in enumerate(sent) if m.get("tool_calls"))
    assert [m["role"] for m in sent[i + 1:i + 4]] == ["tool", "tool", "tool"]  # results directly follow the call


def test_run_turn_repairs_without_explicit_call(cfg, ctx, tools):
    client = FakeClient([response(content="ok")])
    agent = Agent(cfg, client, tools, ctx)
    agent.messages.append({"role": "assistant", "content": None, "tool_calls": [
        {"id": "x", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}]})
    agent.run_turn("next")
    validate(client.requests[0]["messages"])


def test_repair_leaves_a_valid_conversation_alone(cfg, ctx, tools):
    agent = Agent(cfg, FakeClient([]), tools, ctx)
    agent.messages += [{"role": "user", "content": "q"},
                       {"role": "assistant", "content": None, "tool_calls": [
                           {"id": "x", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                       {"role": "tool", "tool_call_id": "x", "content": "r"},
                       {"role": "assistant", "content": "a"}]
    before = [dict(m) for m in agent.messages]
    assert agent.repair_unanswered_tool_calls() == 0 and agent.messages == before


# ---- the watchdog itself --------------------------------------------------------------------------------------

def test_nested_deadline_is_a_noop_and_outer_still_protects():
    start = time.monotonic()
    with pytest.raises(watchdog.Deadline) as e:
        with watchdog.hard_deadline(1, "outer"):
            with watchdog.hard_deadline(100, "inner") as armed:
                assert armed is False
                time.sleep(STUCK_S)
    assert e.value.what == "outer" and time.monotonic() - start < 1 + SLACK_S
    assert not watchdog.active()


def test_deadline_is_disarmed_after_a_normal_exit():
    with watchdog.hard_deadline(1, "quick"):
        pass
    time.sleep(1.3)  # would raise here if the timer were still armed
    assert not watchdog.active()


def test_deadline_is_not_an_exception_subclass():
    assert not issubclass(watchdog.Deadline, Exception)


def test_status_line_shows_elapsed_time():
    from agent_harness.ui import _StatusText

    now = [100.0]
    status = _StatusText("run_shell", clock=lambda: now[0])
    render = lambda: status.__rich__().plain
    assert render() == "run_shell  (Ctrl+C to cancel)"  # no counter for the first couple of seconds
    now[0] += 42
    assert "run_shell  42s" in render()
    now[0] += 100
    assert "run_shell  2m22s" in render()
