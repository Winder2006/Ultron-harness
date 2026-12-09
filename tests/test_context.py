"""Context trimming keeps the conversation valid and inside the budget."""
from agent_harness.context import DROPPED_NOTE, WEB_STUB, estimate_tokens, trim_context
from agent_harness.tools.base import wrap_untrusted


def conversation(turns=6, calls=3, size=8000):
    msgs = [{"role": "system", "content": "system prompt"}]
    for t in range(turns):
        msgs.append({"role": "user", "content": f"question {t}"})
        for k in range(calls):
            cid = f"c{t}_{k}"
            msgs.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": "fetch_url", "arguments": "{}"}}]})
            body = wrap_untrusted("https://ex.test", "fetch_url", "W" * size) if k == 0 else "R" * size
            msgs.append({"role": "tool", "tool_call_id": cid, "content": body})
        msgs.append({"role": "assistant", "content": f"answer {t}"})
    return msgs


def pairs_intact(msgs):
    called = {tc["id"] for m in msgs if m.get("tool_calls") for tc in m["tool_calls"]}
    answered = {m["tool_call_id"] for m in msgs if m["role"] == "tool"}
    return called == answered


def test_under_budget_is_untouched():
    msgs = conversation(turns=1)
    before = [dict(m) for m in msgs]
    assert trim_context(msgs, budget=1_000_000) == []
    assert msgs == before


def test_trims_old_tool_outputs_first():
    msgs = conversation()
    notes = trim_context(msgs, budget=12_000)
    assert estimate_tokens(msgs) <= 12_000
    assert any("trimmed" in n for n in notes)
    tools = [m for m in msgs if m["role"] == "tool"]
    assert all(len(m["content"]) > 7000 for m in tools[-4:])  # most recent kept whole
    assert pairs_intact(msgs)
    assert msgs[0]["role"] == "system"


def test_web_content_is_never_cut_in_half():
    msgs = conversation()
    trim_context(msgs, budget=12_000)
    for m in msgs:
        if m["role"] == "tool" and "untrusted_web_content" in m["content"]:
            assert m["content"].startswith("<untrusted_web_content") and m["content"].endswith("</untrusted_web_content>")
    assert any(m.get("content") == WEB_STUB for m in msgs)


def test_drops_oldest_exchanges_when_needed():
    msgs = conversation(turns=8, calls=1, size=200)
    for m in msgs:
        if m["role"] == "user":
            m["content"] += " " + "U" * 6000
    notes = trim_context(msgs, budget=5_000)
    assert any("dropped" in n for n in notes)
    users = [m for m in msgs if m["role"] == "user"]
    assert users[-1]["content"].startswith(("question 7", DROPPED_NOTE))
    assert users[0]["content"].startswith(DROPPED_NOTE)
    assert pairs_intact(msgs) and msgs[0]["role"] == "system"


def test_current_exchange_is_never_dropped():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "only question " + "Q" * 50_000}]
    trim_context(msgs, budget=8_000)
    assert len(msgs) == 2 and "only question" in msgs[1]["content"]


def test_trimming_is_idempotent():
    msgs = conversation()
    trim_context(msgs, budget=12_000)
    snapshot = [dict(m) for m in msgs]
    trim_context(msgs, budget=12_000)
    assert msgs == snapshot
