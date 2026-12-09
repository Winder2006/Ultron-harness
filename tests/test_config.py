"""Config loading: https required, placeholders count as unset, keys never exported to the environment."""
import os

import pytest

from agent_harness.config import ConfigError, load_config


def write_env(tmp_path, body, mode=0o600):
    p = tmp_path / ".env"
    p.write_text(body)
    p.chmod(mode)
    return p


def test_loads_values_without_exporting(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    p = write_env(tmp_path, f"LLM_API_KEY=abc123secret\nMODEL=m1\nMAX_ITERATIONS=7\nWORKSPACE_DIR={tmp_path}/ws\n")
    cfg = load_config(p)
    assert cfg.api_key == "abc123secret" and cfg.model == "m1" and cfg.max_iterations == 7
    assert cfg.base_url == "https://api.refuseless.com/v1"
    assert "LLM_API_KEY" not in os.environ  # dotenv_values, not load_dotenv
    assert cfg.warnings == []


def test_swap_provider_by_env_only(tmp_path):
    for url in ("https://api.featherless.ai/v1", "https://api.fireworks.ai/inference/v1/"):
        p = write_env(tmp_path, f"LLM_BASE_URL={url}\nLLM_API_KEY=k123456\nWORKSPACE_DIR={tmp_path}/ws\n")
        assert load_config(p).base_url == url.rstrip("/")


def test_http_base_url_rejected(tmp_path):
    p = write_env(tmp_path, f"LLM_BASE_URL=http://api.example.com/v1\nLLM_API_KEY=k\nWORKSPACE_DIR={tmp_path}/ws\n")
    with pytest.raises(ConfigError, match="https"):
        load_config(p)


def test_placeholder_key_counts_as_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    p = write_env(tmp_path, f"LLM_API_KEY=your-llm-api-key-here\nWORKSPACE_DIR={tmp_path}/ws\n")
    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        load_config(p)


def test_bad_numbers_rejected(tmp_path):
    p = write_env(tmp_path, f"LLM_API_KEY=k\nMAX_ITERATIONS=lots\nWORKSPACE_DIR={tmp_path}/ws\n")
    with pytest.raises(ConfigError, match="MAX_ITERATIONS"):
        load_config(p)


def test_display_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":0")  # the X11/WSLg variable must not be mistaken for the display mode
    p = write_env(tmp_path, f"LLM_API_KEY=k\nWORKSPACE_DIR={tmp_path}/ws\n")
    assert load_config(p).display == "compact"
    p = write_env(tmp_path, f"LLM_API_KEY=k\nWORKSPACE_DIR={tmp_path}/ws\nDISPLAY_MODE=verbose\n")
    assert load_config(p).display == "verbose"
    p = write_env(tmp_path, f"LLM_API_KEY=k\nWORKSPACE_DIR={tmp_path}/ws\nDISPLAY_MODE=loud\n")
    with pytest.raises(ConfigError, match="DISPLAY_MODE"):
        load_config(p)


def test_world_readable_env_warns(tmp_path):
    p = write_env(tmp_path, f"LLM_API_KEY=k\nWORKSPACE_DIR={tmp_path}/ws\n", mode=0o644)
    assert any("chmod 600" in w for w in load_config(p).warnings)
