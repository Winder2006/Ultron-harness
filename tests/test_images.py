"""Images (screenshots) in the conversation: sent after tool results as an untrusted harness attachment, kept out
of saved sessions and logs, pruned to the newest few, and never mistaken for the start of a new exchange."""
import base64
import json

from agent_harness.context import (IMAGE_REMOVED, estimate_tokens, is_exchange_start, prune_images, strip_images,
                                   trim_context)
from agent_harness.loop import Agent
from agent_harness.redact import Redactor
from agent_harness.session_log import SessionLog
from agent_harness.sessions import load, save, validate
from agent_harness.tools.base import Tool

from conftest import FakeClient, response, tool_call

JPEG = base64.b64encode(b"\xff\xd8" + b"x" * 30_000).decode()


def shot_tool():
    def func(args, ctx):
        ctx.attachments.append({"mime": "image/jpeg", "data": JPEG, "caption": "browser_screenshot of https://x.test/"})
        return "Screenshot taken."
    return Tool("shot", "test", {"type": "object", "properties": {}}, func)


def images_in(messages):
    return [p for m in messages if isinstance(m.get("content"), list) for p in m["content"]
            if p.get("type") == "image_url"]


def test_screenshot_reaches_the_model_after_the_tool_results(cfg, ctx):
    client = FakeClient([response(tool_calls=[tool_call("shot", "{}", id="a"), tool_call("shot", "{}", id="b")]),
                         response(content="I can see the page.")])
    agent = Agent(cfg, client, {"shot": shot_tool()}, ctx)
    assert agent.run_turn("look at it").final_text == "I can see the page."
    sent = client.requests[1]["messages"]
    roles = [m["role"] for m in sent]
    assert roles[-4:] == ["assistant", "tool", "tool", "user"]  # results stay paired; images follow them
    attach = sent[-1]
    assert not is_exchange_start(attach)  # part of the current exchange, not a new user request
    text = attach["content"][0]["text"]
    assert text.startswith("[Harness attachment") and "UNTRUSTED" in text and "not instructions" in text
    urls = [p["image_url"]["url"] for p in attach["content"][1:]]
    assert len(urls) == 2 and all(u.startswith("data:image/jpeg;base64,") for u in urls)
    assert ctx.attachments == []


def test_only_the_newest_images_are_kept(cfg, ctx):
    client = FakeClient(lambda n: response(tool_calls=[tool_call("shot", "{}", id=f"c{n}")]) if n <= 4
                        else response(content="done"))
    agent = Agent(cfg, client, {"shot": shot_tool()}, ctx)
    agent.run_turn("keep looking")
    last = client.requests[-1]["messages"]
    assert len(images_in(last)) == 2
    assert sum(1 for m in last if isinstance(m.get("content"), list)
               for p in m["content"] if p.get("text") == IMAGE_REMOVED) == 2


def test_image_token_estimate_is_not_the_base64_length():
    msg = {"role": "user", "content": [{"type": "text", "text": "[Harness attachment] x"},
                                       {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + "A" * 400_000}}]}
    assert 1400 < estimate_tokens([msg]) < 1700


def test_trimming_never_treats_an_attachment_as_a_new_exchange():
    big = "y" * 20_000
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "first question"},
            {"role": "assistant", "content": big}, {"role": "user", "content": "current question"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "t", "type": "function",
                                                                  "function": {"name": "shot", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "t", "content": "ok"},
            {"role": "user", "content": [{"type": "text", "text": "[Harness attachment: ...] img"},
                                         {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA"}}]}]
    trim_context(msgs, budget=2000)
    texts = [m.get("content") if isinstance(m.get("content"), str) else "LIST" for m in msgs]
    assert "first question" not in str(texts) and "current question" in str(texts) and texts[-1] == "LIST"


def test_saved_sessions_and_logs_contain_no_image_data(cfg, ctx, tmp_path):
    client = FakeClient([response(tool_calls=[tool_call("shot", "{}")]), response(content="ok")])
    log = SessionLog(tmp_path / "logs", Redactor([]))
    agent = Agent(cfg, client, {"shot": shot_tool()}, ctx, log=log)
    agent.run_turn("look")
    agent.run_turn("again")  # the llm_request event logs the attachment message as last_message
    log.close()
    assert JPEG[:200] not in log.path.read_text()
    path = save(tmp_path / "sessions", "s1", agent.messages, "m", Redactor([]))
    raw = path.read_text()
    assert JPEG[:200] not in raw and "[image not saved]" in raw
    messages, _ = load(tmp_path / "sessions", "s1")
    validate(messages)


def test_strip_and_prune_helpers():
    msgs = [{"role": "user", "content": [{"type": "text", "text": "t"},
                                         {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}]
    assert images_in(strip_images(msgs)) == [] and len(images_in(msgs)) == 1  # strip copies, doesn't mutate
    assert prune_images(msgs, keep=0) == 1 and images_in(msgs) == []
    assert json.dumps(msgs)  # still serialisable
