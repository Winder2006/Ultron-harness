"""Shared fixtures. Nothing here talks to a real model or API: the OpenAI client is replaced by FakeClient."""
from __future__ import annotations

import copy
import json
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_harness.config import Config  # noqa: E402
from agent_harness.tools import ToolContext, build_tools, dispatch  # noqa: E402

def local_checked(url):
    """Test stand-in for a passed netguard.check_url: local test servers count as vetted, at 127.0.0.1 (the browser's
    egress proxy connects to the returned address)."""
    from urllib.parse import urlsplit
    from agent_harness.netguard import CheckedURL
    p = urlsplit(url)
    return CheckedURL(url=url, scheme=p.scheme, host=p.hostname or "", port=p.port or 80, ip="127.0.0.1")


LLM_KEY = "test-llm-key-ABCDEF1234567890"
BRAVE_KEY = "BSAtestbravekey1234567890abcdef"


class Approver:
    """Records every approval request and answers from a queue (default: deny)."""

    def __init__(self, answers=None, default=False):
        self.answers = list(answers or [])
        self.default = default
        self.calls = []

    def __call__(self, text, where, warnings, kind):
        self.calls.append(SimpleNamespace(text=text, where=where, warnings=list(warnings), kind=kind))
        return self.answers.pop(0) if self.answers else self.default


def tool_call(name, arguments, id="call_1"):
    return SimpleNamespace(id=id, type="function", function=SimpleNamespace(name=name, arguments=arguments))


def response(content=None, tool_calls=None, prompt=10, completion=5):
    message = SimpleNamespace(content=content, tool_calls=tool_calls, model_extra={})
    usage = SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion, model_extra={})
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


class FakeClient:
    """Stands in for openai.OpenAI. `script` is a list of responses/exceptions, or a callable(n) -> response."""

    def __init__(self, script):
        self.script = script
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        n = len(self.requests)
        item = self.script(n) if callable(self.script) else self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if kwargs.get("stream"):
            return iter(item)  # streaming: the script item is a list of chunks
        return item


def chunk(content=None, reasoning=None, tool=None, usage=None):
    """One streaming chunk."""
    delta = SimpleNamespace(content=content, tool_calls=[tool] if tool else None,
                            model_extra={"reasoning_content": reasoning} if reasoning else {})
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=usage)


def tc_delta(index, id=None, name=None, arguments=None):
    return SimpleNamespace(index=index, id=id, function=SimpleNamespace(name=name, arguments=arguments))


class RecordingUI:
    """A UI that supports streaming and records everything it is asked to show."""
    supports_streaming = True

    def __init__(self):
        self.events = []

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: self.events.append((name, a))

    def text(self, kind):
        return "".join(a[0] for n, a in self.events if n == kind)


def fake_resolver(mapping: dict[str, list[str]]):
    """A getaddrinfo replacement: hostname -> list of IPs. Unknown names fail like real DNS."""
    def resolve(host, port, type=None, **_):
        if host not in mapping:
            raise socket.gaierror(-2, "Name or service not known")
        out = []
        for ip in mapping[host]:
            fam = socket.AF_INET6 if ":" in ip else socket.AF_INET
            out.append((fam, socket.SOCK_STREAM, 6, "", (ip, port, 0, 0) if fam == socket.AF_INET6 else (ip, port)))
        return out
    return resolve


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    return ws


@pytest.fixture
def cfg(tmp_path, workspace):
    # Approval prompts are ON here so the approval paths are exercised; tests for the default "don't ask"
    # behaviour switch them off explicitly.
    # The shell sandbox and context summarization are off here so the original approval and trimming paths are
    # tested directly; their own tests switch them on.
    return Config(base_url="https://llm.test/v1", api_key=LLM_KEY, model="test-model", brave_api_key="",
                  workspace=workspace, log_dir=tmp_path / "logs", enable_browser=False, shell_timeout=10,
                  approve_file_writes=True, approve_page_scripts=True, shell_sandbox=False,
                  summarize_context=False, sessions_dir=tmp_path / "sessions", profiles_dir=tmp_path / "profiles")


@pytest.fixture
def approver():
    return Approver()


@pytest.fixture
def shown():
    """Records actions displayed without asking: list of (kind, where, text, warnings)."""
    return []


@pytest.fixture
def ctx(cfg, approver, shown):
    return ToolContext(cfg=cfg, approver=approver, display=lambda *a: shown.append(a))


@pytest.fixture
def tools(cfg):
    return build_tools(cfg)[0]


@pytest.fixture
def call(tools, ctx):
    """call("read_file", path="x") -> (result_text, ok)"""
    def _call(name, **args):
        return dispatch(tools, name, json.dumps(args), ctx)
    return _call


@pytest.fixture(autouse=True)
def _no_scope_leaks():
    """The assessment scope is process-wide: no test may leave one active for the next."""
    from agent_harness import scope
    scope.activate(None)
    yield
    scope.activate(None)
