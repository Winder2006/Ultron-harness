"""Planning tools: update_plan (a visible task checklist) and think (a private scratchpad).

update_plan gives the model a working memory for multi-step tasks, like a to-do list: it writes the steps, marks
them in_progress/done as it goes, and revises the list when an approach fails. The harness shows the plan to the
user, keeps it in ToolContext.plan, and the loop uses it to notice when the model stops with steps unfinished.

think lets models without (or with weak) native reasoning stop and reason before acting or after a failure. It
has no side effects; the thought is recorded in the conversation and the log.
"""
from __future__ import annotations

from .base import Tool, ToolContext, ToolError

STATUSES = ("pending", "in_progress", "done", "blocked", "skipped")
OPEN_STATUSES = ("pending", "in_progress")
MARKS = {"pending": "☐", "in_progress": "▶", "done": "☑", "blocked": "✖", "skipped": "–"}
MAX_STEPS = 25
MAX_STEP_CHARS = 300
MAX_THOUGHT_CHARS = 8_000


def _clean(text: str) -> str:
    # One line, no control characters (no terminal escapes, no fake multi-line layout).
    text = "".join(ch if ch.isprintable() else " " for ch in text)
    return " ".join(text.split())


def render_plan(plan: list[dict], note: str = "") -> str:
    if not plan:
        return "(no plan)"
    done = sum(1 for s in plan if s["status"] == "done")
    lines = [f"Plan ({done}/{len(plan)} done)" + (f" · {note}" if note else "")]
    for i, s in enumerate(plan, 1):
        lines.append(f"  {MARKS[s['status']]} {i}. {s['step']}" + ("" if s["status"] in ("pending", "done")
                                                                     else f"  [{s['status']}]"))
    return "\n".join(lines)


def open_steps(plan: list[dict]) -> list[dict]:
    return [s for s in plan if s["status"] in OPEN_STATUSES]


def update_plan(args: dict, ctx: ToolContext) -> str:
    steps = args["steps"]
    if not isinstance(steps, list) or not steps:
        raise ToolError("steps must be a non-empty array of {step, status} objects")
    if len(steps) > MAX_STEPS:
        raise ToolError(f"at most {MAX_STEPS} steps; group smaller steps together")
    plan = []
    for i, s in enumerate(steps, 1):
        if isinstance(s, str):  # tolerate a bare list of strings
            s = {"step": s, "status": "pending"}
        if not isinstance(s, dict):
            raise ToolError(f"step {i} must be an object with 'step' and 'status'")
        text = _clean(str(s.get("step") or s.get("content") or s.get("title") or ""))
        status = str(s.get("status") or "pending").strip().lower().replace(" ", "_").replace("-", "_")
        status = {"complete": "done", "completed": "done", "todo": "pending", "active": "in_progress",
                  "doing": "in_progress", "in progress": "in_progress", "failed": "blocked"}.get(status, status)
        if not text:
            raise ToolError(f"step {i} has no text")
        if status not in STATUSES:
            raise ToolError(f"step {i} has status {status!r}; use one of {', '.join(STATUSES)}")
        plan.append({"step": text[:MAX_STEP_CHARS], "status": status})
    note = _clean(str(args.get("note") or ""))[:200]
    ctx.plan = plan
    ctx.plan_updated_this_turn = True
    text = render_plan(plan, note)
    if ctx.display:
        ctx.display("plan", "", text, [])
    if ctx.log:
        ctx.log.event("plan_updated", plan=plan, note=note)
    remaining = open_steps(plan)
    active = [s for s in plan if s["status"] == "in_progress"]
    hint = ""
    if len(active) > 1:
        hint = "\nTip: keep only one step in_progress at a time."
    elif remaining and not active:
        hint = "\nNext: mark the step you start next as in_progress."
    elif not remaining:
        hint = "\nAll steps are closed. Verify the result, then give the user your final report."
    return f"Plan saved.\n{text}{hint}"


def think(args: dict, ctx: ToolContext) -> str:
    thought = str(args["thought"]).strip()
    if not thought:
        raise ToolError("thought is empty")
    if ctx.log:
        ctx.log.event("think", chars=len(thought))
    if len(thought) > MAX_THOUGHT_CHARS:
        return "Thought recorded (long; consider acting on it now)."
    return "Thought recorded. Now act on it."


PLAN_TOOL = Tool(
    "update_plan",
    "Create or update your task plan: an ordered checklist shown to the user. Use it for any task with 3 or more "
    "steps. Send the WHOLE list every time, with each step's status (pending, in_progress, done, blocked, "
    "skipped). Mark a step in_progress before starting it and done as soon as it is finished and verified. "
    "When an approach fails, revise the plan: mark the step blocked or rewrite the remaining steps.",
    {"type": "object", "properties": {
        "steps": {"type": "array", "description": "The full ordered list of steps",
                  "items": {"type": "object", "properties": {
                      "step": {"type": "string", "description": "Short imperative description of the step"},
                      "status": {"type": "string", "enum": list(STATUSES)}},
                      "required": ["step", "status"]}},
        "note": {"type": "string", "description": "Optional: one line on why the plan changed"}},
     "required": ["steps"]}, update_plan)

THINK_TOOL = Tool(
    "think",
    "Think privately before acting. Use it to plan an approach, to work out WHY something failed and list "
    "alternatives, or to check your work before answering. It changes nothing and fetches nothing.",
    {"type": "object", "properties": {
        "thought": {"type": "string", "description": "Your reasoning"}},
     "required": ["thought"]}, think)

TOOLS = [PLAN_TOOL, THINK_TOOL]
