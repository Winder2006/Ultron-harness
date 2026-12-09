"""delegate: hand a self-contained sub-task to a sub-agent with its own fresh conversation.

The sub-agent has the same tools except `delegate` (so there is only one level), a smaller iteration budget,
and runs to completion before the parent continues. If it read web content, its report is returned wrapped as
untrusted, so web content can't reach the parent unlabelled by passing through a sub-agent.
"""
from __future__ import annotations

from .base import Tool, ToolContext, ToolError, truncate_middle, wrap_untrusted

REPORT_CHARS = 8_000
# mode=explore: a read-only investigator for a question about the code. It can't change anything, run commands or
# read the web, so its report needs no untrusted-content wrapping, and the parent's context gets the conclusion
# instead of every file it read.
EXPLORE_TOOLS = ("read_file", "list_files", "grep", "find", "code_map", "changes", "think")
EXPLORE_BRIEF = ("[Explore task from the main agent] You are a read-only code explorer: you can read and search the "
                 "workspace (code_map, grep, find, read_file) but not change anything or run commands. Answer the "
                 "question below as precisely as you can.\n\n{task}\n\nReport concisely: the relevant files and "
                 "symbols as file:line, how they connect, and anything surprising or risky. Quote only the few lines "
                 "that matter. Don't write the solution unless the task asks for it.")


def delegate(args: dict, ctx: ToolContext) -> str:
    task = args["task"].strip()
    if not task:
        raise ToolError("task is empty")
    if ctx.spawn is None:
        raise ToolError("sub-agents are not available here (a sub-agent cannot delegate further)")
    mode = (args.get("mode") or "general").lower()
    if mode not in ("general", "explore"):
        raise ToolError("mode must be general (default) or explore")
    if mode == "explore":
        report, used_web, stop_reason = ctx.spawn(EXPLORE_BRIEF.format(task=task), tool_names=EXPLORE_TOOLS)
    else:
        report, used_web, stop_reason = ctx.spawn(task)
    report = truncate_middle(report or "", REPORT_CHARS)
    header = f"{'Explorer' if mode == 'explore' else 'Sub-agent'} finished ({stop_reason})."
    if used_web:
        ctx.web_content_this_turn = True
        ctx.web_content_in_session = True
        return wrap_untrusted("sub-agent report", "delegate", f"{header}\n\n{report}")
    return f"{header}\n\n{report}"


DELEGATE_TOOL = Tool(
    "delegate", "Hand a self-contained sub-task to a sub-agent that works independently with the same tools and "
    "returns a written report. Use it for side investigations (e.g. research one question, review one file) so "
    "the main conversation stays focused. Give the task all the context it needs; the sub-agent cannot see this "
    "conversation and cannot ask questions. mode=explore gives a read-only code explorer (read, search, code_map): "
    "use it for questions like 'where is X handled and what calls it' in a large codebase.",
    {"type": "object", "properties": {"task": {"type": "string", "description": "Complete instructions for the sub-agent"},
                                      "mode": {"type": "string", "description": "general (default: all tools) or "
                                               "explore (read-only code investigation)"}},
     "required": ["task"]}, delegate,
    hard_timeout=False)  # runs a whole sub-agent turn; its own tool and model calls are each bounded
