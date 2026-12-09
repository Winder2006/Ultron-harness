"""Configuration from harness/.env (via python-dotenv), without exporting secrets into os.environ."""
from __future__ import annotations

import os
import stat
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

HARNESS_DIR = Path(__file__).resolve().parent.parent
SANDBOX_DIR = HARNESS_DIR.parent

DEFAULT_BASE_URL = "https://api.refuseless.com/v1"


class ConfigError(Exception):
    pass


@dataclass
class Config:
    base_url: str
    api_key: str
    model: str
    brave_api_key: str
    workspace: Path
    log_dir: Path
    max_iterations: int = 100
    fetch_token_budget: int = 6000
    file_read_chars: int = 50_000
    shell_timeout: int = 60
    shell_output_chars: int = 8_000
    enable_shell: bool = True
    enable_browser: bool = True
    context_token_budget: int = 60_000
    approve_file_writes: bool = False   # user choice: apply without asking (diff shown + logged; /undo available)
    approve_page_scripts: bool = False  # user choice: run without asking (script shown + logged)
    # ask: commands that need the network or full access ask y/n (and logged-in page actions ask).
    # auto: dangerous commands are blocked; other network commands run WITHOUT asking in the network sandbox
    # (internet on, only the workspace visible); full access, uploads and notes after web content still ask.
    approval_mode: str = "ask"
    auto_full_access: str = "ask"       # auto mode: "allow" runs full-access commands without asking (keys hidden)
    enable_snapshots: bool = True
    snapshot_dir: Path | None = None
    stream: bool = True                 # stream model output as it is generated
    display: str = "compact"            # compact: spinner + answer + one-line summary; verbose: every tool result
    reasoning_effort: str = ""          # THINKING: e.g. none/low/medium/high; empty = provider default
    shell_sandbox: bool = True          # run_shell auto-runs inside bubblewrap (no network, workspace only)
    summarize_context: bool = True      # summarize old exchanges instead of just dropping them
    enable_subagents: bool = True
    subagent_max_iterations: int = 40
    loop_guard: bool = True             # stuck detection, plan check-ins, step-budget warning, wrap-up report
    tool_timeout: int = 300             # hard wall-clock limit per tool call (approval waits excluded); 0 = off
    model_timeout: int = 600            # hard wall-clock limit per model request (incl. retries); 0 = off
    vision: str = "auto"                # send screenshots to the model: auto (ask the provider), on, off
    vision_enabled: bool = False        # resolved at startup (and on /model) from `vision`
    profiles_dir: Path | None = None    # saved browser logins (outside the workspace, 0700)
    logged_in_approvals: bool = True    # on a logged-in session, page actions/scripts/replays/traces ask first
    browser_request_budget: int = 2000  # requests the page may make per browser call (resets every call)
    notes_file: Path | None = None      # the model's notes across sessions (outside the workspace); None = off
    auto_continue: int = 2              # extra step budgets used automatically while the plan keeps progressing
    critic: bool = True                 # after a big turn that changed files, a read-only reviewer checks the work
    parallel_tools: bool = True         # run independent read-only tool calls from one response concurrently
    agents_file: Path | None = None     # project instructions (AGENTS.md), kept OUTSIDE the workspace
    sessions_dir: Path | None = None
    history: bool = True                # autosave each session and offer the read-only history tool
    scope_file: Path | None = None      # assessment scope (SCOPE.toml), kept OUTSIDE the workspace
    network_runner: bool = True
    tools_dir: Path | None = None       # reviewed, pinned extra runner tools (ffuf) and wordlists
    assessment_batch: int = 20          # assessments: calls granted per checkpoint while the record shows progress
    assessment_max_calls: int = 200     # assessments: hard ceiling on model calls per task
    max_task_tokens: int = 0            # hard ceiling on prompt tokens per task (0 = none)
    check_syntax: bool = True           # refuse file edits that leave a .py/.json/.toml/.js file unparseable
    sandbox_toolchain: bool = True      # the shell sandbox sees the harness venv read-only (pytest works)
    mode: str = "general"               # general: all tools; code: coding tools only (no browser/web assessment)
    assessments_dir: Path | None = None  # assessment records (hypotheses, tests, evidence), OUTSIDE the workspace         # run_network: isolated sandbox whose only exit is the scope proxy
    warnings: list[str] = field(default_factory=list)

    @property
    def fetch_char_budget(self) -> int:
        # Rough conversion: about 4 characters per token for English text.
        return self.fetch_token_budget * 4

    def secrets(self) -> list[str]:
        return [s for s in (self.api_key, self.brave_api_key) if s]


def _int(values: dict, key: str, default: int, lo: int, hi: int) -> int:
    raw = (values.get(key) or "").strip()
    if not raw:
        return default
    try:
        n = int(raw)
    except ValueError:
        raise ConfigError(f"{key} must be an integer, got {raw!r}")
    if not lo <= n <= hi:
        raise ConfigError(f"{key} must be between {lo} and {hi}, got {n}")
    return n


def _bool(values: dict, key: str, default: bool) -> bool:
    raw = (values.get(key) or "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{key} must be true or false, got {raw!r}")


EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def _choice(values: dict, key: str, options: tuple[str, ...], default: str) -> str:
    raw = (values.get(key) or "").strip().lower()
    if not raw:
        return default
    if raw not in options:
        raise ConfigError(f"{key} must be one of {', '.join(options)}, got {raw!r}")
    return raw


def _display(raw: str) -> str:
    value = raw.strip().lower() or "compact"
    if value not in ("compact", "verbose"):
        raise ConfigError(f"DISPLAY_MODE must be compact or verbose, got {raw!r}")
    return value


def _effort(raw: str) -> str:
    value = raw.strip().lower()
    if value in ("", "default"):
        return ""
    if value == "off":
        return "none"
    if value not in EFFORTS:
        raise ConfigError(f"THINKING must be one of {', '.join(EFFORTS)} (or empty), got {raw!r}")
    return value


def load_config(env_file: Path | None = None, *, require_key: bool = True, **overrides) -> Config:
    """Read settings from the .env file, falling back to real environment variables for any key the file lacks.

    dotenv_values() is used instead of load_dotenv() so keys are never copied into os.environ, which child
    processes (run_shell) would inherit.
    """
    path = Path(env_file) if env_file else HARNESS_DIR / ".env"
    warnings: list[str] = []
    file_values: dict = {}
    if path.exists():
        file_values = dict(dotenv_values(path))
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            warnings.append(f"{path} is readable by other users (mode {mode:o}); run: chmod 600 {path}")
    keys = ("LLM_BASE_URL", "LLM_API_KEY", "MODEL", "BRAVE_API_KEY", "MAX_ITERATIONS", "FETCH_TOKEN_BUDGET",
            "WORKSPACE_DIR", "LOG_DIR", "CONTEXT_TOKEN_BUDGET", "APPROVE_FILE_WRITES", "APPROVE_PAGE_SCRIPTS",
            "SNAPSHOT_DIR", "STREAM", "THINKING", "SHELL_SANDBOX", "SUMMARIZE_CONTEXT", "SUBAGENTS",
            "SUBAGENT_MAX_ITERATIONS", "AGENTS_FILE", "SESSIONS_DIR", "DISPLAY_MODE", "LOOP_GUARD",
            "TOOL_TIMEOUT", "MODEL_TIMEOUT", "VISION", "PROFILES_DIR", "LOGGED_IN_APPROVALS", "NOTES_FILE",
            "AUTO_CONTINUE", "CRITIC", "PARALLEL_TOOLS", "BROWSER_REQUEST_BUDGET", "SCOPE_FILE",
            "NETWORK_RUNNER", "ASSESSMENTS_DIR", "TOOLS_DIR", "APPROVAL_MODE", "AUTO_FULL_ACCESS", "ASSESSMENT_BATCH", "ASSESSMENT_MAX_CALLS",
            "MAX_TASK_TOKENS", "CHECK_SYNTAX", "SANDBOX_TOOLCHAIN", "MODE", "HISTORY")
    values = {k: (file_values.get(k) if file_values.get(k) not in (None, "") else os.environ.get(k, "")) for k in keys}
    for k, v in values.items():  # untouched .env.example placeholders count as unset
        if isinstance(v, str) and v.strip().startswith("your-") and v.strip().endswith("-here"):
            values[k] = ""

    base_url = (values["LLM_BASE_URL"] or DEFAULT_BASE_URL).strip().rstrip("/")
    if not base_url.startswith("https://"):
        raise ConfigError(f"LLM_BASE_URL must use https:// so the API key is never sent in clear text (got {base_url!r})")
    api_key = (values["LLM_API_KEY"] or "").strip()
    if require_key and not api_key:
        raise ConfigError(f"LLM_API_KEY is not set. Copy .env.example to {path} and fill it in.")

    cfg = Config(
        base_url=base_url,
        api_key=api_key,
        model=(values["MODEL"] or "").strip(),
        brave_api_key=(values["BRAVE_API_KEY"] or "").strip(),
        workspace=Path(values["WORKSPACE_DIR"] or SANDBOX_DIR / "workspace").expanduser().resolve(),
        log_dir=Path(values["LOG_DIR"] or SANDBOX_DIR / "logs").expanduser().resolve(),
        max_iterations=_int(values, "MAX_ITERATIONS", 100, 1, 1000),
        fetch_token_budget=_int(values, "FETCH_TOKEN_BUDGET", 6000, 500, 100_000),
        context_token_budget=_int(values, "CONTEXT_TOKEN_BUDGET", 60_000, 8_000, 2_000_000),
        approve_file_writes=_bool(values, "APPROVE_FILE_WRITES", False),
        approve_page_scripts=_bool(values, "APPROVE_PAGE_SCRIPTS", False),
        approval_mode=_choice(values, "APPROVAL_MODE", ("ask", "auto"), "ask"),
        auto_full_access=_choice(values, "AUTO_FULL_ACCESS", ("ask", "allow"), "ask"),
        snapshot_dir=Path(values["SNAPSHOT_DIR"] or SANDBOX_DIR / ".snapshots").expanduser().resolve(),
        stream=_bool(values, "STREAM", True),
        # DISPLAY_MODE, not DISPLAY: DISPLAY is the X11/WSLg display variable (e.g. ":0") on Linux.
        display=_display(values.get("DISPLAY_MODE") or ""),
        reasoning_effort=_effort(values.get("THINKING") or ""),
        shell_sandbox=_bool(values, "SHELL_SANDBOX", True),
        summarize_context=_bool(values, "SUMMARIZE_CONTEXT", True),
        enable_subagents=_bool(values, "SUBAGENTS", True),
        subagent_max_iterations=_int(values, "SUBAGENT_MAX_ITERATIONS", 40, 1, 500),
        loop_guard=_bool(values, "LOOP_GUARD", True),
        tool_timeout=_int(values, "TOOL_TIMEOUT", 300, 0, 3600),
        model_timeout=_int(values, "MODEL_TIMEOUT", 600, 0, 3600),
        vision=_choice(values, "VISION", ("auto", "on", "off"), "auto"),
        profiles_dir=Path(values["PROFILES_DIR"] or SANDBOX_DIR / "profiles").expanduser().resolve(),
        logged_in_approvals=_bool(values, "LOGGED_IN_APPROVALS", True),
        notes_file=(None if (values["NOTES_FILE"] or "").strip().lower() in ("off", "none")
                    else Path(values["NOTES_FILE"] or SANDBOX_DIR / "NOTES.md").expanduser().resolve()),
        auto_continue=_int(values, "AUTO_CONTINUE", 2, 0, 10),
        critic=_bool(values, "CRITIC", True),
        parallel_tools=_bool(values, "PARALLEL_TOOLS", True),
        browser_request_budget=_int(values, "BROWSER_REQUEST_BUDGET", 2000, 50, 100_000),
        agents_file=Path(values["AGENTS_FILE"] or SANDBOX_DIR / "AGENTS.md").expanduser().resolve(),
        sessions_dir=Path(values["SESSIONS_DIR"] or SANDBOX_DIR / "sessions").expanduser().resolve(),
        history=_bool(values, "HISTORY", True),
        scope_file=Path(values["SCOPE_FILE"] or SANDBOX_DIR / "SCOPE.toml").expanduser().resolve(),
        network_runner=_bool(values, "NETWORK_RUNNER", True),
        tools_dir=Path(values["TOOLS_DIR"] or SANDBOX_DIR / "tools").expanduser().resolve(),
        assessment_batch=_int(values, "ASSESSMENT_BATCH", 20, 5, 200),
        assessment_max_calls=_int(values, "ASSESSMENT_MAX_CALLS", 200, 10, 2000),
        max_task_tokens=_int(values, "MAX_TASK_TOKENS", 0, 0, 100_000_000),
        check_syntax=_bool(values, "CHECK_SYNTAX", True),
        sandbox_toolchain=_bool(values, "SANDBOX_TOOLCHAIN", True),
        mode=_choice(values, "MODE", ("general", "code"), "general"),
        assessments_dir=Path(values["ASSESSMENTS_DIR"] or SANDBOX_DIR / "assessments").expanduser().resolve(),
        warnings=warnings,
    )
    if cfg.agents_file and cfg.agents_file.is_relative_to(cfg.workspace):
        raise ConfigError("AGENTS_FILE must be outside the workspace, so the model can't rewrite its own instructions")
    if cfg.profiles_dir and (cfg.profiles_dir.is_relative_to(cfg.workspace) or cfg.workspace.is_relative_to(cfg.profiles_dir)):
        raise ConfigError("PROFILES_DIR must be outside the workspace: saved logins must never be readable by the model")
    if cfg.assessments_dir and (cfg.assessments_dir.is_relative_to(cfg.workspace)
                                or cfg.workspace.is_relative_to(cfg.assessments_dir)):
        raise ConfigError("ASSESSMENTS_DIR must be outside the workspace: only the assessment tool may write evidence")
    if cfg.scope_file and cfg.scope_file.is_relative_to(cfg.workspace):
        raise ConfigError("SCOPE_FILE must be outside the workspace, so the model can't widen its own scope")
    if cfg.notes_file and cfg.notes_file.is_relative_to(cfg.workspace):
        raise ConfigError("NOTES_FILE must be outside the workspace (the model edits it only through the notes tool)")
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    cfg.workspace.mkdir(parents=True, exist_ok=True)
    return cfg
