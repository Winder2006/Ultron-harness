"""Ultron entry point (also: the `ultron` command).

Interactive:  ultron [options]
One-shot:     ultron -p "task"      (final answer on stdout, progress on stderr; "-p -" reads stdin)
"""
from __future__ import annotations

import argparse
import sys
from urllib.parse import urlsplit

import httpx
from openai import OpenAI
from rich.console import Console
from rich.text import Text

from . import profiles, scope, sessions
from .branding import AMBER, ASH, CRIMSON, NAME, banner
from .config import EFFORTS, ConfigError, load_config
from .loop import Agent
from .redact import Redactor
from .session_log import SessionLog
from .snapshots import SnapshotError, Snapshots
from .tools import ToolContext, build_tools
from .tools.planning import render_plan
from .tools.shell import sandbox_works
from .ui import RichUI

HELP = ("Commands: /details [n]  /plan  /verbose [on|off]  /exit  /reset  /tools  /model [id]  /think [level]  /undo  "
        "/snapshots  /history  /resume [n|name]  /save [name]  /load <name>  /sessions  /profiles [delete <name>]  "
        "/scope [reload|on|off|resume|init]  /auto [on|full|off]  /mode [general|code]  /help")


def auto_note(cfg) -> str:
    full = getattr(cfg, "auto_full_access", "ask") == "allow"
    return ("approvals: AUTO mode (no prompts). Dangerous commands (sudo, broad deletes, uploads, git push, "
            "keys/harness files) are blocked; network commands run without asking in a network sandbox that sees only "
            "the workspace; " + ("full-access commands run without asking too, with keys and saved logins hidden. "
                                 if full else "full-access commands ask (/auto full stops that). ")
            + "Still asks: downloading scripts or programs, uploading files to a website, notes after web content. "
            "/auto off to go back")


def refuseless_balance(base_url: str, api_key: str) -> float | None:
    """Refuseless only: GET /credits (free, per the provider docs). Returns the available balance in USD."""
    if (urlsplit(base_url).hostname or "") != "api.refuseless.com":
        return None
    try:
        r = httpx.get(f"{base_url}/credits", headers={"Authorization": f"Bearer {api_key}"}, timeout=5.0,
                      trust_env=False)
        value = r.json().get("available") if r.status_code == 200 else None
        return float(value) if isinstance(value, (int, float)) else None
    except Exception:
        return None


def model_accepts_images(base_url: str, api_key: str, model: str) -> bool | None:
    """Ask the provider's model list (free) whether `model` accepts images. None if it doesn't say."""
    try:
        r = httpx.get(f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=8.0,
                      trust_env=False)
        for m in (r.json().get("data") or []) if r.status_code == 200 else []:
            if isinstance(m, dict) and m.get("id") == model and isinstance(m.get("vision"), bool):
                return m["vision"]
    except Exception:
        pass
    return None


def resolve_vision(cfg) -> str:
    """Set cfg.vision_enabled from VISION and return a one-line status for the startup notes."""
    if cfg.vision == "on":
        cfg.vision_enabled = True
        return "screenshots: sent to the model (VISION=on)"
    if cfg.vision == "off" or not cfg.model:
        cfg.vision_enabled = False
        return "screenshots: not sent to the model (VISION=off)" if cfg.vision == "off" else "screenshots: no model set"
    found = model_accepts_images(cfg.base_url, cfg.api_key, cfg.model)
    cfg.vision_enabled = bool(found)
    if found is None:
        return "screenshots: not sent (the provider doesn't say whether this model accepts images; set VISION=on if it does)"
    return f"screenshots: {'sent to the model' if found else 'not sent (this model does not accept images)'}"


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="ultron", description=f"{NAME}: terminal agent with sandboxed tools")
    ap.add_argument("-p", "--print", dest="prompt", metavar="TASK",
                    help="run one task non-interactively and print the final answer ('-' reads it from stdin)")
    ap.add_argument("--no-shell", action="store_true", help="disable run_shell entirely")
    ap.add_argument("--no-sandbox", action="store_true",
                    help="don't use the shell sandbox: every shell command then asks for approval")
    ap.add_argument("--no-browser", action="store_true", help="disable all headless browser tools")
    ap.add_argument("--no-subagents", action="store_true", help="disable the delegate tool")
    ap.add_argument("--no-snapshots", action="store_true", help="don't snapshot the workspace (disables /undo)")
    ap.add_argument("--no-stream", action="store_true", help="show replies when complete instead of streaming")
    ap.add_argument("--ask-writes", action="store_true", help="ask y/n before each file change this session")
    ap.add_argument("--auto", action="store_true", help="auto mode this session: no approval prompts except for "
                    "dangerous or full-access actions (dangerous commands are blocked; network commands run in a "
                    "network sandbox that can't see your keys)")
    ap.add_argument("--attempts", type=int, default=1, metavar="N",
                    help="with -p: run the task N times (up to 8) in separate copies of the workspace and keep the "
                    "attempt that passes the most tests (best-of-N; costs about N times as much)")
    ap.add_argument("--mode", choices=("general", "code"), help="code: a coding agent (no browser, web-analysis or "
                    "assessment tools); default: MODE in .env, else general")
    ap.add_argument("--ask-scripts", action="store_true", help="ask y/n before each browser page script this session")
    ap.add_argument("--think", choices=EFFORTS, help="reasoning effort to request (overrides THINKING)")
    ap.add_argument("--model", help="override MODEL from .env")
    ap.add_argument("--env-file", help="path to the .env file (default: harness/.env)")
    ap.add_argument("--resume", metavar="NAME", nargs="?", const="latest",
                    help="start by loading a saved session: the latest one (no NAME), a number from /history, "
                         "or a name")
    ap.add_argument("--hide-reasoning", action="store_true", help="don't print model reasoning text")
    ap.add_argument("--verbose", action="store_true",
                    help="show every tool call and result (default: compact spinner + answer + summary)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    opts = parse_args(argv)
    one_shot = opts.prompt is not None
    # In one-shot mode all progress goes to stderr so stdout carries only the answer.
    ui = RichUI(console=Console(highlight=False, stderr=True) if one_shot else None,
                show_reasoning=not opts.hide_reasoning)
    try:
        cfg = load_config(opts.env_file, model=opts.model or None,
                          enable_shell=not opts.no_shell, enable_browser=not opts.no_browser,
                          enable_snapshots=not opts.no_snapshots, enable_subagents=not opts.no_subagents,
                          stream=False if opts.no_stream else None,
                          shell_sandbox=False if opts.no_sandbox else None,
                          reasoning_effort=opts.think or None,
                          approve_file_writes=True if opts.ask_writes else None,
                          approve_page_scripts=True if opts.ask_scripts else None,
                          approval_mode="auto" if opts.auto else None, mode=opts.mode or None)
    except ConfigError as e:
        ui.error(f"Config error: {e}")
        return 2
    ui.compact = cfg.display == "compact" and not opts.verbose
    for w in cfg.warnings:
        ui.notice(w)

    redactor = Redactor(cfg.secrets())
    log = SessionLog(cfg.log_dir, redactor)
    client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key, max_retries=2, timeout=120.0)
    notes: list[str] = []
    if cfg.enable_shell and cfg.shell_sandbox:
        ok, why = sandbox_works(str(cfg.workspace))
        if not ok:
            cfg.shell_sandbox = False
            notes.append(f"shell sandbox unavailable ({why}); every shell command will ask")
    tools, tool_notes = build_tools(cfg, history=cfg.history)
    notes = tool_notes + notes
    try:  # a scope the user wrote must never be silently ignored: a broken file stops the start
        assessment = scope.load_file(cfg.scope_file)
    except scope.ScopeFileError as e:
        ui.error(f"Scope file error: {e}. Fix it, or move {cfg.scope_file} away to run without a scope.")
        return 2
    scope.activate(assessment)
    if scope.active():
        notes.append(f"ASSESSMENT SCOPE ON ({assessment.name or cfg.scope_file}): network tools reach only its targets; "
                     "/scope to see it")
        log.event("scope_loaded", scope=assessment.describe())
    snapshots = None
    if cfg.enable_snapshots and cfg.snapshot_dir:
        try:
            snapshots = Snapshots(cfg.workspace, cfg.snapshot_dir)
            snapshots.init()
        except SnapshotError as e:
            snapshots = None
            notes.append(f"snapshots disabled: {e}")
    else:
        notes.append("snapshots disabled (--no-snapshots); /undo unavailable")
    notes.append("file changes: " + ("ask each time" if cfg.approve_file_writes
                                     else "applied without asking (diff shown and logged; /undo to revert)"))
    notes.append(auto_note(cfg) if cfg.approval_mode == "auto" else
                 "approvals: ask mode (commands that need the network ask; /auto on to stop asking)")
    if cfg.enable_browser:
        notes.append("page scripts: " + ("ask each time" if cfg.approve_page_scripts
                                         else "run without asking (script shown and logged)"))
    if cfg.enable_browser:
        notes.append(resolve_vision(cfg))
    notes.append(f"agent loop: up to {cfg.max_iterations} model calls per message"
                 + ("; loop guard on (stuck detection, plan check-ins, progress report at the limit)"
                    if cfg.loop_guard else "; loop guard off"))
    if cfg.enable_shell:
        notes.append("shell: " + ("sandboxed commands run automatically (no network, workspace only); "
                                  "sandbox=false asks" if cfg.shell_sandbox else "every command asks"))
    session_name = sessions.AUTO_PREFIX + log.path.stem.removeprefix("session-")
    ctx = ToolContext(cfg=cfg, approver=ui.approver, log=log, snapshots=snapshots, display=ui.display,
                      ask_user=ui.ask_user, session_name=session_name)
    agent = Agent(cfg, client, tools, ctx, ui=ui, log=log)
    if agent.project_instructions:
        notes.append(f"project instructions loaded from {cfg.agents_file} ({len(agent.project_instructions):,} chars)")
    log.event("session_start", base_url=cfg.base_url, model=cfg.model, tools=list(tools), notes=notes,
              workspace=str(cfg.workspace), max_iterations=cfg.max_iterations, one_shot=one_shot,
              context_token_budget=cfg.context_token_budget, approve_file_writes=cfg.approve_file_writes,
              approve_page_scripts=cfg.approve_page_scripts, shell_sandbox=cfg.shell_sandbox,
              reasoning_effort=cfg.reasoning_effort or None, stream=cfg.stream,
              snapshots=str(snapshots.git_dir) if snapshots else None, loop_guard=cfg.loop_guard)

    c = ui.console
    status = (f"{cfg.model or 'no model set'} · {urlsplit(cfg.base_url).hostname}"
              + f" · sandbox: {'on' if cfg.enable_shell and cfg.shell_sandbox else 'off'}"
              + (f" · thinking: {cfg.reasoning_effort}" if cfg.reasoning_effort else ""))
    if not one_shot:
        banner(c, status)
    else:
        c.print(Text(f"{NAME} · {status}", style=f"bold {CRIMSON}"))
    c.print(Text(f"workspace {cfg.workspace}  ·  log {log.path}", style=ASH))
    always = [n for n, t in tools.items() if not t.needs_session]
    c.print(Text(f"tools: {', '.join(always)}  (+{len(tools) - len(always)} page-analysis tools once a page is open)",
                 style=ASH))
    for n in notes:
        c.print(Text("· " + n, style=AMBER))

    def do_load(name: str) -> None:
        name = sessions.resolve(cfg.sessions_dir, name, {session_name})
        messages, model = sessions.load(cfg.sessions_dir, name)
        agent.load_messages(messages)
        log.event("session_loaded", name=name, messages=len(messages))
        ui.notice(f"Loaded session '{name}' ({len(messages)} messages"
                  + (f", saved with model {model}" if model and model != cfg.model else "") + ").")

    def autosave() -> None:
        if len(agent.messages) > 1:
            try:
                if cfg.history:
                    sessions.autosave(cfg.sessions_dir, session_name, agent.messages, cfg.model, redactor)
                else:
                    sessions.save(cfg.sessions_dir, "last", agent.messages, cfg.model, redactor)
            except Exception as e:
                log.event("autosave_failed", error=str(e))

    if opts.resume:
        try:
            do_load(opts.resume)
        except sessions.SessionError as e:
            ui.error(str(e))
            return 2

    if not cfg.model:
        ui.error("No MODEL set. Set MODEL in .env, or use --model / the /model command.")
        if one_shot:
            return 2

    # ---- one-shot mode ----
    if one_shot and opts.attempts > 1:
        from . import attempts as best
        task = sys.stdin.read() if opts.prompt == "-" else opts.prompt
        try:
            outcome = best.best_of_n(task, cfg, client, opts.attempts, approver=ui.approver, display=ui.display,
                                     ui=ui, log=log, snapshots=snapshots)
        finally:
            ui.reset_display()
            log.close()
        best.cleanup(outcome)
        for r in outcome["attempts"]:
            c.print(Text(f"  attempt {r['attempt']}: {r['stop']}, {r['passed']} passed / {r['failed']} failed, "
                         f"{r['changed_files']} file(s) changed, {r['tool_calls']} tool calls", style=ASH))
        ui.notice(outcome["summary"] + (" (/undo in a session reverts it)" if outcome["winner"] else ""))
        if outcome["final_text"]:
            print(outcome["final_text"])
        return 0 if outcome["winner"] is not None else 1
    if one_shot:
        task = sys.stdin.read() if opts.prompt == "-" else opts.prompt
        try:
            result = agent.run_task(task)
        finally:
            ui.reset_display()
            agent.close_browser()
            autosave()
            log.event("session_end", usage=agent.session_usage)
            log.close()
        ui.turn_summary(agent.current_turn)
        ui.usage(agent.turn_usage, agent.session_usage)
        if result.final_text:
            print(result.final_text)
        return 0 if result.stop_reason == "final" else 1

    # ---- interactive mode ----
    c.print(Text(HELP, style=ASH))
    balance = refuseless_balance(cfg.base_url, cfg.api_key)
    try:
        while True:
            try:
                line = c.input(Text("you › ", style="bold white")).strip()
            except EOFError:
                break
            if not line:
                continue
            if line.startswith("/"):
                cmd, _, arg = line.partition(" ")
                arg = arg.strip()
                if cmd == "/exit":
                    break
                elif cmd == "/reset":
                    agent.reset()
                    log.event("reset")
                    ui.notice("Conversation cleared (browser closed, AGENTS.md reloaded).")
                elif cmd == "/tools":
                    for t in tools.values():
                        c.print(Text(f"  {t.name:<20}", style=CRIMSON) + Text(t.description
                                     + ("  [needs an open page]" if t.needs_session else "")))
                    for n in notes:
                        c.print(Text(f"  {n}", style="yellow"))
                elif cmd == "/model":
                    if arg:
                        cfg.model = arg
                        log.event("model_change", model=arg)
                        ui.notice(f"Model set to {arg} for this session (edit MODEL in .env to keep it)."
                                  + (f" {resolve_vision(cfg)}." if cfg.enable_browser else ""))
                    else:
                        c.print(Text(f"Current model: {cfg.model or '(none)'}", style="bold"))
                        try:
                            ids = sorted(m.id for m in client.models.list())
                            c.print(Text("Available: " + ", ".join(ids)))
                        except Exception as e:
                            ui.error(f"Could not list models: {type(e).__name__}: {e}")
                elif cmd == "/details":
                    turns = [t for t in agent.turn_history if t.get("tools")]
                    if not turns:
                        ui.notice("No tool calls yet in this session.")
                    elif arg and not arg.isdigit():
                        ui.error("Usage: /details  (last turn)  or  /details <n>  (full output of call n)")
                    else:
                        ui.show_details(agent.turn_history[-1] if agent.turn_history[-1].get("tools") else turns[-1],
                                        int(arg) if arg else None)
                elif cmd == "/plan":
                    if agent.ctx.plan:
                        ui.show_plan(render_plan(agent.ctx.plan))
                    else:
                        ui.notice("No plan yet. Ultron writes one (update_plan) for multi-step tasks.")
                elif cmd == "/verbose":
                    if arg in ("on", "off"):
                        ui.compact = arg == "off"
                    else:
                        ui.compact = not ui.compact
                    ui.notice("Display: " + ("compact (spinner, answer, one-line summary; /details for more)"
                                             if ui.compact else "verbose (every tool call and result)"))
                elif cmd == "/think":
                    if not arg:
                        c.print(Text(f"Thinking level: {cfg.reasoning_effort or 'provider default'}. "
                                     f"Options: {', '.join(EFFORTS)}, default"))
                    elif arg in EFFORTS or arg in ("default", "off"):
                        cfg.reasoning_effort = "" if arg == "default" else ("none" if arg == "off" else arg)
                        log.event("thinking_change", level=cfg.reasoning_effort or "default")
                        ui.notice(f"Thinking level: {cfg.reasoning_effort or 'provider default'} "
                                  "(not every model supports every level)")
                    else:
                        ui.error(f"Unknown level {arg!r}. Options: {', '.join(EFFORTS)}, default")
                elif cmd == "/undo":
                    if snapshots is None:
                        ui.error("Snapshots are disabled, so there is nothing to undo.")
                    else:
                        try:
                            result = snapshots.undo()
                            log.event("undo", result=result)
                            c.print(Text(result, style="yellow"))
                            if result.startswith("Undid"):
                                agent.messages.append({"role": "user", "content":
                                    "[Note from the harness: the user ran /undo. " + result.splitlines()[0]
                                    + ". The workspace was restored to its state before that change.]"})
                                agent.messages.append({"role": "assistant", "content": "Noted."})
                        except SnapshotError as e:
                            ui.error(f"Undo failed: {e}")
                elif cmd == "/snapshots":
                    c.print(Text(snapshots.history() if snapshots else "Snapshots are disabled."))
                elif cmd == "/save":
                    name = arg or __import__("datetime").datetime.now().strftime("session-%Y%m%d-%H%M%S")
                    try:
                        path = sessions.save(cfg.sessions_dir, name, agent.messages, cfg.model, redactor)
                        ui.notice(f"Saved to {path}")
                    except sessions.SessionError as e:
                        ui.error(str(e))
                elif cmd == "/load":
                    if not arg:
                        ui.error("Usage: /load <name>  (see /sessions)")
                    else:
                        try:
                            do_load(arg)
                        except sessions.SessionError as e:
                            ui.error(str(e))
                elif cmd == "/profiles":
                    parts = arg.split()
                    if len(parts) == 2 and parts[0] == "delete":
                        try:
                            gone = profiles.delete(cfg.profiles_dir, parts[1])
                        except profiles.ProfileError as e:
                            ui.error(str(e))
                        else:
                            ui.notice(f"Deleted login profile {parts[1]}." if gone else f"No profile {parts[1]!r}.")
                    else:
                        rows = profiles.describe(cfg.profiles_dir)
                        c.print(Text("\n".join(f"  {r}" for r in rows) or "No saved logins yet. Ultron saves one "
                                     "when you sign in through browser_handoff."))
                elif cmd == "/history":
                    rows = sessions.history(cfg.sessions_dir, {session_name})[:20]
                    lines = []
                    for i, r in enumerate(rows, 1):
                        lines.append(f"  {i:>2}. {r['when']}  {r['requests']:>2} request(s)  {r['title'][:70]}")
                        if r.get("last_request") and r["last_request"] != r["title"]:
                            lines.append(f"      last: {r['last_request'][:80]}")
                    c.print(Text("\n".join(lines) + "\n  /resume <number> loads one." if lines
                                 else "No earlier sessions saved yet."))
                elif cmd == "/resume":
                    try:
                        do_load(arg or "latest")
                    except sessions.SessionError as e:
                        ui.error(str(e))
                elif cmd == "/sessions":
                    rows = sessions.list_sessions(cfg.sessions_dir)
                    c.print(Text("\n".join(f"  {n:<32} {when:<26} {count} messages" for n, when, count in rows)
                                 or "No saved sessions yet."))
                elif cmd == "/auto":
                    if arg not in ("", "on", "off", "full"):
                        ui.error("Usage: /auto  (show)  /auto on  /auto full  (no prompts for full access either)  "
                                 "/auto off")
                    else:
                        if arg:
                            cfg.approval_mode = "ask" if arg == "off" else "auto"
                            if arg == "full":
                                cfg.auto_full_access = "allow"
                            agent.scope_changed(f"the user switched approvals to {cfg.approval_mode} mode; "
                                                "your instructions about run_shell were updated")
                            log.event("approval_mode", mode=cfg.approval_mode)
                        c.print(Text(auto_note(cfg) if cfg.approval_mode == "auto" else
                                     "Ask mode: commands that need the network ask y/n (/auto on to stop asking)."))
                elif cmd == "/mode":
                    if arg not in ("", "general", "code"):
                        ui.error("Usage: /mode  (show)  /mode code  /mode general")
                    else:
                        if arg and arg != cfg.mode:
                            cfg.mode = arg
                            if arg == "code":
                                agent.close_browser()
                            new_tools, _ = build_tools(cfg, history=cfg.history)
                            tools.clear()          # the agent holds this same dict
                            tools.update(new_tools)
                            agent.scope_changed(f"the user switched to {arg} mode; your tool list and instructions "
                                                "were updated")
                            log.event("mode", mode=arg, tools=sorted(tools))
                        c.print(Text(f"Mode: {cfg.mode}" + (
                            " (coding tools only; /mode general brings back the browser and web tools)"
                            if cfg.mode == "code" else " (all tools; /mode code for the coding tool set)")))
                elif cmd == "/scope":
                    try:
                        text, note = scope.command(arg, cfg.scope_file)
                    except scope.ScopeFileError as e:
                        ui.error(f"Scope unchanged: {e}")
                    else:
                        c.print(Text(text))
                        if note:
                            agent.scope_changed(note)
                        log.event("scope_command", arg=arg, active=scope.active() is not None,
                                  scope=scope.active().describe() if scope.active() else None)
                elif cmd == "/help":
                    c.print(Text(HELP, style="dim"))
                else:
                    ui.error(f"Unknown command {cmd}. {HELP}")
                continue
            if not cfg.model:
                ui.error("No model selected. Use /model <id> first.")
                continue
            try:
                agent.run_task(line)
            except KeyboardInterrupt:
                log.event("turn_interrupted")
                ui.reset_display()
                agent.repair_unanswered_tool_calls()  # so the next request (and autosave/--resume) stay valid
                agent.abandon_browser()  # an interrupted Playwright call can leave the session unusable
                ui.notice("Interrupted. Browser session closed. The partial turn stays in the conversation; "
                          "/reset to clear it.")
            ui.reset_display()
            ui.turn_summary(agent.current_turn)
            autosave()
            extra = ""
            new_balance = refuseless_balance(cfg.base_url, cfg.api_key)
            if new_balance is not None:
                extra = f"Refuseless balance: ${new_balance:,.4f}"
                if balance is not None and balance - new_balance > 0:
                    extra += f" (this turn: ${balance - new_balance:,.6f})"
                balance = new_balance
            ui.usage(agent.turn_usage, agent.session_usage, extra)
    except KeyboardInterrupt:
        pass
    finally:
        agent.close_browser()
        autosave()
        log.event("session_end", usage=agent.session_usage)
        log.close()
        c.print(Text(f"Session log: {log.path}   (resume with: ultron --resume, or /history in a session)", style=ASH))
    return 0


if __name__ == "__main__":
    sys.exit(main())
