"""Tool registry. Which tools are enabled depends on config and flags."""
from __future__ import annotations

from ..config import Config
from .base import Tool, ToolContext, ToolError, dispatch, wrap_untrusted  # noqa: F401
from .files import TOOLS as FILE_TOOLS
from .search import TOOLS as SEARCH_TOOLS
from .shell import SHELL_TOOL
from .web import FETCH_TOOL, SEARCH_TOOL


# MODE=code (ultron --mode code, /mode code): a coding agent. These go, so the model's tool list (and the prompt)
# is about code: the browser, web analysis and assessment, site recon and decode. Web search and fetch_url stay
# for documentation.
CODE_MODE_DROPS = {"browse", "browser_handoff", "run_network", "assessment", "assessment_view", "site_recon", "decode"}


def build_tools(cfg: Config, history: bool = False) -> tuple[dict[str, Tool], list[str]]:
    """Return (enabled tools by name, notes about disabled tools)."""
    from .changes import CHANGES_TOOL
    from .codemap import CODE_MAP_TOOL
    from .decode import DECODE_TOOL
    from .planning import TOOLS as PLANNING_TOOLS
    from .recon import RECON_TOOL
    tools: list[Tool] = list(PLANNING_TOOLS) + list(FILE_TOOLS) + list(SEARCH_TOOLS) + [CODE_MAP_TOOL, CHANGES_TOOL,
                                                                                       FETCH_TOOL, DECODE_TOOL, RECON_TOOL]
    notes: list[str] = []
    if cfg.brave_api_key:
        tools.append(SEARCH_TOOL)
    else:
        notes.append("web_search disabled: BRAVE_API_KEY is not set")
    if cfg.enable_browser:
        from .browser import BROWSE_TOOL, BROWSER_TOOLS
        from .appstate import APPSTATE_TOOLS
        from .devtools import DEVTOOLS_TOOLS
        from .interact import INTERACT_TOOLS
        from .webintel import WEBINTEL_TOOLS
        tools.append(BROWSE_TOOL)
        tools.extend(BROWSER_TOOLS)
        tools.extend(WEBINTEL_TOOLS)
        tools.extend(DEVTOOLS_TOOLS)
        tools.extend(INTERACT_TOOLS)
        tools.extend(APPSTATE_TOOLS)
        from .login import HANDOFF_TOOL
        tools.append(HANDOFF_TOOL)
    else:
        notes.append("browser tools disabled (--no-browser)")
    if cfg.enable_shell:
        tools.append(SHELL_TOOL)
        from .jobs import JOB_TOOL
        tools.append(JOB_TOOL)
        if getattr(cfg, "network_runner", True):
            from .netrun import NETWORK_TOOL
            tools.append(NETWORK_TOOL)
    else:
        notes.append("run_shell disabled (--no-shell)")
    from .assess import ASSESSMENT_TOOL, ASSESSMENT_VIEW_TOOL
    tools += [ASSESSMENT_TOOL, ASSESSMENT_VIEW_TOOL]
    from .assist import ASK_TOOL, NOTES_TOOL
    tools.append(ASK_TOOL)
    if cfg.notes_file:
        tools.append(NOTES_TOOL)
    if history and getattr(cfg, "history", True) and getattr(cfg, "sessions_dir", None):
        from .history import HISTORY_TOOL  # only the CLI asks for it: eval runs never see the user's sessions
        tools.append(HISTORY_TOOL)
    if cfg.enable_subagents:
        from .agents import DELEGATE_TOOL
        tools.append(DELEGATE_TOOL)
    if getattr(cfg, "mode", "general") == "code":
        tools = [t for t in tools if t.name not in CODE_MODE_DROPS and not t.name.startswith("browser_")]
        notes.append("code mode: browser, web-assessment, recon and decode tools are off (/mode general brings them "
                     "back)")
    return {t.name: t for t in tools}, notes
