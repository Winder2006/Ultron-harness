"""Saved login profiles: storage outside the workspace with private permissions, name validation, secret
extraction, and hiding those secrets from tool results and logs."""
import json
import stat

import pytest

from agent_harness import profiles
from agent_harness.config import ConfigError, load_config
from agent_harness.redact import Redactor
from agent_harness.session_log import SessionLog
from agent_harness.tools.base import SECRET_HIDDEN, Tool, dispatch

STATE = {"cookies": [{"name": "session", "value": "SESSIONVALUE123456789", "domain": ".example.com", "path": "/"},
                     {"name": "lang", "value": "en", "domain": "example.com", "path": "/"}],
         "origins": [{"origin": "https://example.com", "localStorage": [
             {"name": "jwt", "value": "eyJhbGciOiJIUzI1NiJ9.eyJ1c2VyIjoiYWRhIn0.sigsigsig"},
             {"name": "note", "value": "a short note with spaces in it"}]}]}


def test_save_load_permissions_and_listing(tmp_path):
    d = tmp_path / "profiles"
    path = profiles.save(d, "example", STATE)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and stat.S_IMODE(d.stat().st_mode) == 0o700
    assert profiles.load(d, "example") == STATE
    assert profiles.list_names(d) == ["example"]
    assert "example.com" in profiles.describe(d)[0] and "2 cookie(s)" in profiles.describe(d)[0]
    assert profiles.delete(d, "example") and not profiles.delete(d, "example")


@pytest.mark.parametrize("bad", ["../x", "a/b", "", ".hidden", "x.json", "a" * 70, "a..b"])
def test_bad_profile_names_are_refused(tmp_path, bad):
    with pytest.raises(profiles.ProfileError):
        profiles.save(tmp_path, bad, STATE)


def test_load_refuses_symlinks_and_damaged_files(tmp_path):
    d = tmp_path / "p"
    d.mkdir()
    (tmp_path / "elsewhere.json").write_text(json.dumps({"state": STATE}))
    (d / "link.json").symlink_to(tmp_path / "elsewhere.json")
    with pytest.raises(OSError):
        profiles.load(d, "link")
    (d / "bad.json").write_text(json.dumps({"state": {"cookies": "nope"}}))
    with pytest.raises(profiles.ProfileError):
        profiles.load(d, "bad")
    with pytest.raises(profiles.ProfileError, match="no saved login"):
        profiles.load(d, "missing")


def test_secrets_are_cookie_values_and_token_like_storage():
    found = profiles.secrets_from_state(STATE)
    assert "SESSIONVALUE123456789" in found and any(v.startswith("eyJ") for v in found)
    assert "en" not in found and "a short note with spaces in it" not in found  # too short / prose


def test_default_name_from_url():
    assert profiles.default_name("https://www.GitHub.com/login") == "github.com"


def test_profiles_dir_must_be_outside_the_workspace(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"LLM_API_KEY=k\nWORKSPACE_DIR={tmp_path}/ws\nPROFILES_DIR={tmp_path}/ws/profiles\n")
    with pytest.raises(ConfigError, match="PROFILES_DIR"):
        load_config(env)
    env.write_text(f"LLM_API_KEY=k\nWORKSPACE_DIR={tmp_path}/ws\nPROFILES_DIR={tmp_path}\n")  # contains the workspace
    with pytest.raises(ConfigError, match="PROFILES_DIR"):
        load_config(env)


class FakeSession:
    is_open = True

    def __init__(self, secrets):
        self.secret_values = secrets


def test_dispatch_hides_session_secrets_from_results_and_errors(ctx):
    ctx.browser = FakeSession(profiles.secrets_from_state(STATE))
    ok_tool = Tool("leak", "t", {"type": "object", "properties": {}}, lambda a, c: "cookie: session=SESSIONVALUE123456789")

    def boom(a, c):
        from agent_harness.tools.base import ToolError
        raise ToolError("bad token eyJhbGciOiJIUzI1NiJ9.eyJ1c2VyIjoiYWRhIn0.sigsigsig")

    tools = {"leak": ok_tool, "boom": Tool("boom", "t", {"type": "object", "properties": {}}, boom)}
    out, ok = dispatch(tools, "leak", "{}", ctx)
    assert ok and "SESSIONVALUE" not in out and SECRET_HIDDEN in out
    out, ok = dispatch(tools, "boom", "{}", ctx)
    assert not ok and "eyJhbGci" not in out and SECRET_HIDDEN in out


def test_log_redacts_secrets_added_at_runtime(tmp_path):
    log = SessionLog(tmp_path, Redactor([]))
    log.add_secrets(["SESSIONVALUE123456789"])
    log.event("x", data="cookie session=SESSIONVALUE123456789")
    log.close()
    assert "SESSIONVALUE" not in log.path.read_text()
