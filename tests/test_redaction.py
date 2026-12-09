"""Requirement 6: API keys are redacted in logs."""
import json
import stat

import pytest

from agent_harness.loop import Agent
from agent_harness.redact import REDACTED, Redactor
from agent_harness.session_log import SessionLog

from conftest import BRAVE_KEY, LLM_KEY, FakeClient, response, tool_call

GENERIC = [
    ("sk-abcdefghijklmnopqrstuvwx", "sk-"),
    ("Authorization: Bearer abc.def-ghijklmnopqrstuv", "Bearer abc"),
    ("api_key=supersecretvalue99", "supersecretvalue99"),
    ('{"apiKey": "zzzzzzzzzzzzzzzz"}', "zzzzzzzzzzzzzzzz"),
    ("X-Subscription-Token: tok_1234567890abcd", "tok_1234567890abcd"),
    ("BSA0123456789abcdefghijklmnop", "BSA0123456789"),
    ("fw_ABCDEFGHIJKLMNOPQRSTUV", "fw_ABCDEFG"),
    ("ghp_" + "a" * 36, "ghp_aaaa"),
    ("AKIAABCDEFGHIJKLMNOP", "AKIAABCDEFGHIJKLMNOP"),
    ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U", "eyJhbGci"),
    ("password: hunter2hunter2", "hunter2hunter2"),
]


@pytest.mark.parametrize("text,secret", GENERIC)
def test_generic_patterns(text, secret):
    out = Redactor().text(text)
    assert secret not in out and REDACTED in out


def test_configured_keys_redacted_whatever_their_shape():
    weird = "rl-7Hq!plain-looking-key"
    r = Redactor([weird, LLM_KEY])
    out = r.text(f"key one {weird} and two {LLM_KEY}")
    assert weird not in out and LLM_KEY not in out


def test_nested_objects():
    r = Redactor([LLM_KEY])
    out = r.obj({"a": [LLM_KEY, {"b": f"x{LLM_KEY}y"}], LLM_KEY: 1, "n": 5})
    dumped = json.dumps(out)
    assert LLM_KEY not in dumped and out["n"] == 5


def test_session_log_file(tmp_path):
    log = SessionLog(tmp_path / "logs", Redactor([LLM_KEY, BRAVE_KEY]))
    log.event("tool_result", result=f"the key is {LLM_KEY}", nested={"brave": BRAVE_KEY},
              args={"cmd": "curl -H 'Authorization: Bearer sk-livekeylivekeylivekey123'"})
    log.close()
    text = log.path.read_text()
    assert LLM_KEY not in text and BRAVE_KEY not in text and "sk-livekey" not in text
    assert stat.S_IMODE(log.path.stat().st_mode) == 0o600
    for line in text.splitlines():
        json.loads(line)  # every line is valid JSON


def test_keys_never_reach_log_through_a_whole_turn(cfg, ctx, tools, tmp_path, workspace, approver):
    """A key typed by the user, echoed by the model, written to a file and read back must not hit the log."""
    cfg.brave_api_key = BRAVE_KEY
    log = SessionLog(tmp_path / "logs", Redactor(cfg.secrets()))
    ctx.log = log
    approver.default = True
    args = json.dumps({"path": "k.txt", "content": f"LLM={LLM_KEY} BRAVE={BRAVE_KEY}"})
    client = FakeClient([
        response(content=f"Your key is {LLM_KEY}", tool_calls=[tool_call("write_file", args, id="w")]),
        response(tool_calls=[tool_call("read_file", '{"path": "k.txt"}', id="r")]),
        response(content=f"done, brave key {BRAVE_KEY}"),
    ])
    Agent(cfg, client, tools, ctx, log=log).run_turn(f"here is my key {LLM_KEY}")
    log.close()
    text = log.path.read_text()
    assert (workspace / "k.txt").exists()
    assert LLM_KEY not in text and BRAVE_KEY not in text
    assert text.count(REDACTED) >= 5
