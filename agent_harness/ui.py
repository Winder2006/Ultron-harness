"""Ultron terminal UI (Rich, dark-red theme).

Two display modes:
- compact (default): one spinner line that updates in place while Ultron thinks and uses tools, then the answer
  (rendered Markdown, streamed), then a one-line summary of the tools used. /details shows the full record.
  Actions that change something (file edits, sandboxed commands, page scripts/actions) still get one line each,
  and approval prompts are always shown in full.
- verbose: every tool call and result as a panel.

Model- and web-controlled text is never parsed as Rich markup, and approval prompts make control and invisible
characters visible.
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown, UnknownElement
from rich.panel import Panel
from rich.segment import Segment
from rich.text import Text

from .branding import AMBER, ASH, AUTO, BLOOD, CRIMSON, EMBER, OXBLOOD, ROSE


def visible(s: str) -> str:
    """Show non-printing characters (ANSI escapes, carriage returns, zero-width and bidi controls) as escapes,
    so a command can't hide part of itself in the approval prompt."""
    out = []
    for c in s:
        if c == "\n" or c == "\t" or c.isprintable():
            out.append(c)
        elif ord(c) < 0x100:
            out.append(f"\\x{ord(c):02x}")
        else:
            out.append(f"\\u{ord(c):04x}")
    return "".join(out)


def _preview(text: str, lines: int = 12, chars: int = 1500) -> str:
    cut = text[:chars]
    parts = cut.splitlines()
    more = len(text) > chars or len(parts) > lines
    return "\n".join(parts[:lines]) + ("\n..." if more else "")


def _short_args(arguments: str, limit: int = 70) -> str:
    """One-line hint of what a tool call is about: its first string argument."""
    try:
        args = json.loads(arguments or "{}")
    except ValueError:
        return ""
    if isinstance(args, dict):
        for value in args.values():
            if isinstance(value, str) and value.strip():
                one_line = " ".join(value.split())
                return one_line if len(one_line) <= limit else one_line[: limit - 1] + "…"
    return ""


MAX_DIFF_LINES = 200


def render_diff(diff: str) -> Text:
    """Diffs keep green/red for readability."""
    out = Text()
    lines = diff.splitlines()
    for line in lines[:MAX_DIFF_LINES]:
        shown = visible(line)
        if line.startswith(("+++", "---")):
            out.append(shown + "\n", style="bold")
        elif line.startswith("@@"):
            out.append(shown + "\n", style=ROSE)
        elif line.startswith("+"):
            out.append(shown + "\n", style="green")
        elif line.startswith("-"):
            out.append(shown + "\n", style="red")
        else:
            out.append(shown + "\n", style=ASH)
    if len(lines) > MAX_DIFF_LINES:
        out.append(f"... {len(lines) - MAX_DIFF_LINES} more diff lines not shown (full diff is in the session log)\n",
                   style=AMBER)
    return out


def _title(text: str, style: str = f"bold {CRIMSON}") -> Text:
    return Text(text, style=style)


class _StatusText:
    """Status-line text with a live elapsed-time counter (Rich re-renders it on every spinner refresh), so a
    long-running step is visibly still running rather than looking frozen."""

    def __init__(self, label: str, clock=time.monotonic):
        self.label, self.clock, self.started = label, clock, clock()

    def __rich__(self) -> Text:
        secs = int(self.clock() - self.started)
        shown = f"  {secs // 60}m{secs % 60:02d}s" if secs >= 60 else (f"  {secs}s" if secs >= 2 else "")
        return Text(f"{self.label}{shown}  (Ctrl+C to cancel)", style=ROSE)


class _Spinner:
    """What the loop gets from ui.thinking(): start/stop the UI's single shared status line."""

    def __init__(self, ui: "RichUI", label: str):
        self.ui, self.label = ui, label

    def start(self):
        self.ui._set_status(self.label)

    def stop(self):
        self.ui._clear_status()


# ---- streamed answers ----------------------------------------------------------------------------------------
# A Rich Live display redraws itself by moving the cursor back up to its first line, and a terminal's cursor can't
# go above the top of the screen. A live region taller than the screen therefore leaves a copy of itself in the
# scrollback on every redraw: the answer repeated over and over. So a streamed answer is printed for good one
# finished Markdown block at a time, and the live region only holds the block still arriving, cut to fit the screen.

_FENCE_OPEN = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
_FENCE_CLOSE = re.compile(r" {0,3}(`{3,}|~{3,})[ \t]*")
_LIST_ITEM = re.compile(r" {0,3}(?:[-+*]|\d{1,9}[.)])(?:[ \t]|$)")
_RAW_HTML = re.compile(r" {0,3}<(?:(!--)|(pre|script|style|textarea)(?=[\s>]|$))", re.IGNORECASE)


def _starts_new_block(line: str, complete: bool, block_has_list: bool) -> bool | None:
    """For the first line after a blank line: True if it starts a block that can't belong to the one before it,
    False if it may (it's indented, or it's another item of a list), None if too little of it has arrived to tell."""
    if line[0] in " \t":
        return False
    if not block_has_list:
        return True
    if _LIST_ITEM.match(line):
        return False
    if complete or len(line) >= 14 or line[0] not in "-+*0123456789":
        return True
    return None


def settled_length(source: str) -> int:
    """How much of a streaming Markdown answer is finished for good: the length of the longest prefix made of whole
    top-level blocks that the rest of the answer can't change. A block is finished once a blank line (outside fenced
    code and raw HTML) is followed by the start of a block that can't continue it. Because it only splits there,
    printing the blocks one by one looks exactly like rendering the whole answer at once."""
    cut = pos = 0
    fence = html_end = None
    in_block = after_blank = block_has_list = False
    lines = source.split("\n")
    for index, raw in enumerate(lines):
        start, complete = pos, index < len(lines) - 1
        pos += len(raw) + 1
        line = raw[:-1] if raw.endswith("\r") else raw
        if fence:
            close = _FENCE_CLOSE.fullmatch(line)
            if complete and close and close.group(1)[0] == fence[0] and len(close.group(1)) >= len(fence):
                fence = None
            continue
        if html_end:
            if complete and html_end in line.lower():
                html_end = None
            continue
        if not line.strip(" \t"):
            if complete and in_block:
                after_blank = True
            continue
        if after_blank:
            verdict = _starts_new_block(line, complete, block_has_list)
            if verdict is None:
                break
            after_blank = False
            if verdict:
                cut, block_has_list = start, False
        if not complete:
            break
        in_block = True
        opening, html = _FENCE_OPEN.match(line), _RAW_HTML.match(line)
        if opening and not (opening.group(1)[0] == "`" and "`" in opening.group(2)):
            fence = opening.group(1)
        elif html:
            end = "-->" if html.group(1) else f"</{html.group(2).lower()}>"
            if end not in line[html.end():].lower():
                html_end = end
        elif _LIST_ITEM.match(line):
            block_has_list = True
    return cut


def _blocks(md: Markdown) -> list:
    return [t for t in md.parsed if t.level == 0]


def _gap_after(md: Markdown, default: bool) -> bool:
    """Whether Rich puts a blank line after the last block of `md` (it does after every block but a rule)."""
    blocks = _blocks(md)
    if not blocks:
        return default
    kind = blocks[-1].type
    if kind.endswith("_close"):
        kind = kind[: -len("_close")] + "_open"
    return Markdown.elements.get(kind, UnknownElement).new_line


def _starts_with_gap(md: Markdown) -> bool:
    """Whether Rich starts `md` with a blank line of its own, as it does when the first block has blocks inside it
    (a list, a quote, a table)."""
    tokens = md.parsed
    first = next((i for i, t in enumerate(tokens) if t.level == 0), None)
    if first is None or tokens[first].nesting == 0:
        return False
    for token in tokens[first + 1:]:
        if token.level == 0:
            return False
        if token.type != "inline":
            return True
    return False


class _AnswerStream:
    """One streamed answer. The header is printed once; each finished block is printed for good as soon as it
    settles; the block still arriving is shown in a Live region that is never taller than the screen. Redraws are
    throttled (the Markdown is parsed per redraw, not per token), and a ticker thread draws text that arrived just
    before a pause. Everything that writes to the terminal holds self._mutex, so the two threads never interleave."""

    def __init__(self, console: Console, header, interval: float = 0.1, ticker: bool = True,
                 clock=time.monotonic):
        self.console, self.clock = console, clock
        self.base_interval = self.interval = interval
        self.source = ""
        self.done = 0            # source[:done] has been printed for good
        self.renders = 0         # how many times the unfinished part has been rendered
        self._gap = False        # Rich would put a blank line before the next block
        self._final = False
        self._dirty = False
        self._drawn_at: float | None = None
        self._cache_key = None
        self._cache: list = []
        self._mutex = threading.RLock()
        self._stopped = threading.Event()
        console.print(header)
        self.live = Live(self, console=console, auto_refresh=False, vertical_overflow="crop")
        self.live.start()
        self._ticker = None
        if ticker:
            self._ticker = threading.Thread(target=self._tick, name="ultron-stream", daemon=True)
            self._ticker.start()

    def feed(self, text: str) -> None:
        with self._mutex:
            if self._final:
                return
            self.source += text
            self._dirty = True
            if self._drawn_at is None or self.clock() - self._drawn_at >= self.interval:
                self._draw()

    def finish(self) -> None:
        """Print the unfinished part in full and end the live region."""
        self._stopped.set()
        with self._mutex:
            if self._final:
                return
            self._final = True  # the region's last render is the whole unfinished part, printed for good
            self.live.stop()
        if self._ticker is not None and self._ticker is not threading.current_thread():
            self._ticker.join(timeout=2)

    def _tick(self) -> None:
        while not self._stopped.wait(self.interval):
            with self._mutex:
                if self._dirty and not self._final:
                    self._draw()

    def _draw(self) -> None:
        started = self.clock()
        self._dirty = False
        if not self._settle():  # printing a block redraws the region below it anyway
            self.live.refresh()
        self._drawn_at = self.clock()
        # A long unfinished block is slow to render: draw it less often rather than hold up the stream.
        self.interval = max(self.base_interval, 2 * (self._drawn_at - started))

    def _with_gap(self, md: Markdown):
        if self._gap and _blocks(md) and not _starts_with_gap(md):
            return Group(Text(), md)
        return md

    def _settle(self) -> bool:
        size = settled_length(self.source[self.done:])
        if not size:
            return False
        md = Markdown(self.source[self.done:self.done + size], code_theme="monokai")
        block = self._with_gap(md)
        self.done += size
        self._gap = _gap_after(md, self._gap)
        self.console.print(block)  # Live prints it above the region, then redraws the region from the new state
        return True

    def __rich_console__(self, console: Console, options):
        height = options.size.height
        key = (len(self.source), self.done, options.max_width, height, self._final)
        if key != self._cache_key:
            self.renders += 1
            opts = options.update(height=None)
            md = Markdown(self.source[self.done:], code_theme="monokai")
            lines = console.render_lines(self._with_gap(md), opts, pad=False)
            room = max(1, height - 1)
            if not self._final and len(lines) > room:
                if room > 1:
                    note = Text(f"⋮ {len(lines) - room + 1} more lines above, shown in full when this part is done",
                                style=ASH, no_wrap=True, overflow="ellipsis")
                    lines = console.render_lines(note, opts, pad=False)[:1] + lines[-(room - 1):]
                else:
                    lines = lines[-1:]
            self._cache_key, self._cache = key, lines
        for index, line in enumerate(self._cache):
            if index:
                yield Segment.line()
            yield from line


class RichUI:
    supports_streaming = True
    stream_interval = 0.1   # seconds between redraws of a streaming answer
    stream_ticker = True    # draw text that arrived just before a pause in the stream (tests turn it off)

    def __init__(self, console: Console | None = None, show_reasoning: bool = True, compact: bool = True):
        self.console = console or Console(highlight=False)
        self.show_reasoning = show_reasoning
        self.compact = compact
        self.auto_approve_writes = False  # set when the user answers "a" to a file change
        self._stream_mode: str | None = None
        self._status = None   # the one Rich status line (only one live display may be active at a time)
        self._live: _AnswerStream | None = None  # the answer being streamed
        self._clock = time.monotonic

    # ---- live display management ----------------------------------------------------------------------
    def _set_status(self, label: str) -> None:
        if self._live is not None:
            return  # an answer is streaming; don't fight it for the screen
        text = _StatusText(label)
        if self._status is None:
            self._status = self.console.status(text, spinner="dots", spinner_style=CRIMSON)
            self._status.start()
        else:
            self._status.update(text)

    def _clear_status(self) -> None:
        if self._status is not None:
            self._status.stop()
            self._status = None

    def _stop_live(self) -> None:
        if self._live is not None:
            try:
                self._live.finish()
            finally:
                self._live = None

    def reset_display(self) -> None:
        """Stop any spinner or live render (e.g. after Ctrl+C)."""
        self._clear_status()
        self._stop_live()
        self._stream_mode = None

    def _quiet(self) -> None:
        """Before printing anything else, take the spinner off the screen and finish any streamed answer (so nothing
        prints while its ticker thread may be redrawing)."""
        self._clear_status()
        self._stop_live()

    def thinking(self):
        return _Spinner(self, "ultron is thinking...")

    # ---- streaming ------------------------------------------------------------------------------------
    @staticmethod
    def _safe(text: str) -> str:
        return text.replace("\x1b", "␛")  # never let model output send terminal escape sequences

    def stream_reasoning(self, text: str) -> None:
        if self.compact or not self.show_reasoning:
            self._set_status("ultron is thinking...")
            return
        self._quiet()
        self._stream_mode = "reasoning"
        self.console.print(Text(self._safe(text), style=f"italic {ASH}"), end="")

    def stream_text(self, text: str) -> None:
        self._clear_status()
        if self._stream_mode == "reasoning":
            self.console.print()
        self._stream_mode = "text"
        if self._live is None:
            self._live = _AnswerStream(self.console, Text("ultron ›", style=f"bold {CRIMSON}"),
                                       interval=self.stream_interval, ticker=self.stream_ticker, clock=self._clock)
        self._live.feed(self._safe(text))

    def stream_end(self) -> None:
        if self._live is not None:
            self._stop_live()
        elif self._stream_mode == "reasoning":
            self.console.print()
        self._stream_mode = None

    # ---- actions applied without asking ------------------------------------------------------------------
    def show_plan(self, text: str) -> None:
        """The model's checklist (update_plan): header, then one line per step coloured by status."""
        self._quiet()
        lines = visible(text).splitlines()
        if not lines:
            return
        self.console.print(Text(f"☰ {lines[0]}", style=f"bold {CRIMSON}"))
        for line in lines[1:]:
            mark = line.strip()[:1]
            style = {"☑": f"{ASH}", "▶": f"bold {AMBER}", "✖": f"bold {EMBER}", "–": f"{ASH}"}.get(mark, "white")
            self.console.print(Text(line, style=style))

    def display(self, kind: str, where: str, text: str, warnings: list) -> None:
        self._quiet()
        if kind == "plan":
            self.show_plan(text)
            if self.compact and self.console.is_terminal:
                self._set_status("working...")
            return
        if self.compact:
            if kind == "file_write":
                plus = sum(1 for l in text.splitlines() if l.startswith("+") and not l.startswith("+++"))
                minus = sum(1 for l in text.splitlines() if l.startswith("-") and not l.startswith("---"))
                line = f"✎ changed {where} (+{plus} -{minus}) · /undo to revert"
            elif kind == "shell_sandboxed":
                line = f"▸ sandboxed: {_preview(visible(text), 1, 110).splitlines()[0]}"
            elif kind == "shell_network":
                line = f"▸ auto (network sandbox): {_preview(visible(text), 1, 100).splitlines()[0]}"
            elif kind == "shell_full":
                line = f"▸ auto (full access): {_preview(visible(text), 1, 100).splitlines()[0]}"
            elif kind == "shell_blocked":
                line = f"✋ blocked by auto mode: {_preview(visible(text), 1, 80).splitlines()[0]} ({where})"
            elif kind == "page_action":
                line = f"▸ page action: {_preview(visible(text), 1, 110).splitlines()[0]}"
            else:
                line = f"▸ page script: {_preview(visible(text), 1, 110).splitlines()[0]}"
            self.console.print(Text(line, style=ROSE))
        else:
            if kind == "file_write":
                body, title = render_diff(text), f"file change applied: {where}  (/undo to revert)"
            elif kind == "shell_sandboxed":
                body, title = Text(visible(text), style="bold"), "sandboxed shell · no network · workspace only"
            elif kind == "shell_network":
                body, title = Text(visible(text), style="bold"), "auto mode · network sandbox · internet, workspace only"
            elif kind == "shell_full":
                body, title = Text(visible(text), style="bold"), "auto mode · full access · keys hidden, harness read-only"
            elif kind == "shell_blocked":
                body, title = Text(visible(text), style="bold"), f"BLOCKED by auto mode: {where}"
            elif kind == "page_action":
                body, title = Text(visible(text), style="bold"), f"page action in {where}"
            else:
                body, title = Text(visible(text)), f"page script run in {where}"
            self.console.print(Panel(body, title=_title(title, f"bold {ROSE}"), title_align="left", border_style=AUTO))
        for w in warnings:
            if "Proposed after" in w:
                self.console.print(Text(f"ⓘ  {w}", style=AMBER))
        if self.compact and self.console.is_terminal:
            self._set_status("working...")

    def usage(self, turn: dict, session: dict, extra: str = "") -> None:
        self._quiet()
        if not (turn.get("prompt") or turn.get("completion")):
            return
        line = (f"tokens this turn: {turn['prompt']:,} in / {turn['completion']:,} out · "
                f"session: {session['prompt']:,} in / {session['completion']:,} out")
        if session.get("cost"):
            line += f" · reported cost: ${session['cost']:.6f}"
        if extra:
            line += f" · {extra}"
        self.console.print(Text(line, style=ASH))

    # ---- turn summary and details --------------------------------------------------------------------
    def turn_summary(self, turn: dict | None) -> None:
        self._quiet()
        if not self.compact or not turn or not turn.get("tools"):
            return
        names: list[str] = []
        counts: dict[str, int] = {}
        for t in turn["tools"]:
            if t["name"] not in counts:
                names.append(t["name"])
            counts[t["name"]] = counts.get(t["name"], 0) + 1
        failed = sum(1 for t in turn["tools"] if not t["ok"])
        listed = " · ".join(f"{n} ×{counts[n]}" if counts[n] > 1 else n for n in names)
        line = Text(f"◆ {len(turn['tools'])} tool call{'s' if len(turn['tools']) != 1 else ''}: ", style=CRIMSON)
        line.append(listed, style=ROSE)
        if failed:
            line.append(f"  ({failed} failed)", style=EMBER)
        line.append("  · /details to see them", style=ASH)
        self.console.print(line)

    def show_details(self, turn: dict | None, index: int | None = None) -> None:
        self._quiet()
        if not turn or not turn.get("tools"):
            self.console.print(Text("No tool calls in that turn.", style=ASH))
            return
        tools = turn["tools"]
        if index is not None:
            if not 1 <= index <= len(tools):
                self.console.print(Text(f"There are {len(tools)} tool calls; use /details 1..{len(tools)}.",
                                        style=EMBER))
                return
            t = tools[index - 1]
            try:
                args = json.dumps(json.loads(t["arguments"] or "{}"), indent=2, ensure_ascii=False)
            except ValueError:
                args = t["arguments"]
            self.console.print(Panel(Text(visible(args)), title=_title(f"[{index}] {t['name']} · arguments"),
                                     title_align="left", border_style=BLOOD))
            self.console.print(Panel(Text(visible(t["result"][:60_000])),
                                     title=_title(f"[{index}] {t['name']} · {'ok' if t['ok'] else 'error'} · "
                                                  f"{t['seconds']}s · full result", f"bold {ROSE}"),
                                     title_align="left", border_style=BLOOD if t["ok"] else EMBER))
            return
        if turn.get("reasoning") and self.show_reasoning:
            self.console.print(Panel(Text(_preview("\n\n".join(turn["reasoning"]), 20, 3000), style=f"italic {ASH}"),
                                     title=_title("reasoning", f"bold {ASH}"), title_align="left", border_style=BLOOD))
        for i, t in enumerate(tools, 1):
            header = Text(f"[{i}] ◆ {t['name']} ", style=f"bold {CRIMSON}")
            header.append(visible(_preview(t["arguments"] or "{}", 3, 300)), style=ROSE)
            header.append(f"  · {'ok' if t['ok'] else 'error'} · {t['seconds']}s", style=ASH if t["ok"] else EMBER)
            self.console.print(header)
            self.console.print(Panel(Text(_preview(visible(t["result"]), 25, 3000)), border_style=BLOOD if t["ok"] else EMBER))
        self.console.print(Text(f"Full output of one call: /details <n> (1-{len(tools)})", style=ASH))

    # ---- messages ----------------------------------------------------------------------------------------
    def assistant(self, text: str) -> None:
        self._quiet()
        if self.compact:
            self.console.print(Text("ultron ›", style=f"bold {CRIMSON}"))
            self.console.print(Markdown(text, code_theme="monokai"))
        else:
            self.console.print(Panel(Markdown(text, code_theme="monokai"), title=_title("ultron"), title_align="left",
                                     border_style=OXBLOOD))

    def reasoning(self, text: str) -> None:
        if self.show_reasoning and not self.compact:
            self._quiet()
            self.console.print(Text(_preview(text, 8, 800), style=f"italic {ASH}"))

    def tool_call(self, name: str, arguments: str) -> None:
        if self.compact:
            hint = _short_args(arguments)
            self._set_status(f"{name}{'  ' + hint if hint else ''}")
            return
        self._quiet()
        line = Text("◆ ", style=f"bold {CRIMSON}")
        line.append(f"{name}", style=f"bold {CRIMSON}")
        line.append(f" {visible(_preview(arguments or '{}', 4, 400))}", style=ROSE)
        self.console.print(line)

    def tool_result(self, name: str, result: str, ok: bool) -> None:
        if self.compact:
            return  # summarised after the turn; /details shows it
        title = _title(f"{name} · {'ok' if ok else 'error'}", f"bold {ROSE}" if ok else f"bold {EMBER}")
        self.console.print(Panel(Text(_preview(visible(result)), style="" if ok else EMBER), title=title,
                                 title_align="left", border_style=BLOOD if ok else EMBER))

    def notice(self, text: str) -> None:
        self._quiet()
        self.console.print(Text(text, style=f"bold {AMBER}"))

    def error(self, text: str) -> None:
        self._quiet()
        self.console.print(Text(text, style=f"bold {EMBER}"))

    # ---- approvals ---------------------------------------------------------------------------------------
    def _ask(self, prompt: str) -> str:
        try:
            # Prompts are Text objects, not markup strings: Rich would treat "[y/N]" as a style tag and drop it.
            return self.console.input(Text(prompt, style=f"bold {AMBER}")).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return ""

    def _approve_write(self, diff: str, path: str, warnings: list) -> bool:
        if self.auto_approve_writes:
            plus = sum(1 for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++"))
            minus = sum(1 for l in diff.splitlines() if l.startswith("-") and not l.startswith("---"))
            self.console.print(Text(f"✎ {path} (+{plus} -{minus}) auto-approved (you answered 'a' this session)",
                                    style=AMBER))
            return True
        self.console.print(Panel(render_diff(diff), title=_title(f"file change: {path}", f"bold {AMBER}"),
                                 title_align="left", border_style=AMBER))
        for w in warnings:
            self.console.print(Text(f"⚠  {w}", style=f"bold {EMBER}" if "Proposed after" in w else AMBER))
        if not sys.stdin.isatty():
            self.console.print(Text("No interactive terminal; change rejected.", style=f"bold {EMBER}"))
            return False
        answer = self._ask("Apply? [y = yes / a = yes to all file changes this session / N = no]: ")
        if answer in ("a", "all"):
            self.auto_approve_writes = True
            self.console.print(Text("approved; further file changes this session will be applied without asking "
                                    "(shell commands and page scripts still ask)", style=AMBER))
            return True
        approved = answer in ("y", "yes")
        self.console.print(Text("approved" if approved else "rejected", style="green" if approved else EMBER))
        return approved

    def ask_user(self, prompt: str) -> str | None:
        """A question or hand-off request from Ultron. Returns the typed answer, or None if there's no terminal."""
        self.reset_display()
        try:
            self.console.print(Panel(Text(visible(prompt)), title=_title("Ultron needs you", f"bold {AMBER}"),
                                     title_align="left", border_style=AMBER))
            if not sys.stdin.isatty():
                self.console.print(Text("No interactive terminal; nobody can answer.", style=f"bold {EMBER}"))
                return None
            try:
                return self.console.input(Text("your answer › ", style=f"bold {AMBER}"))
            except EOFError:
                return None
            except KeyboardInterrupt:
                return "cancel"
        finally:
            if self.compact and self.console.is_terminal:
                self._set_status("working...")

    def approver(self, command: str, where: str, warnings: list, kind: str = "shell") -> bool:
        """Ask the human. Only an explicit 'y' or 'yes' typed at a real terminal approves. Always shown in full,
        whatever the display mode."""
        self.reset_display()
        try:
            if kind == "file_write":
                return self._approve_write(command, where, warnings)
            is_js = kind in ("page_js", "upload")
            if kind == "notes":
                self.console.print(Panel(Text(visible(command)), title=_title(f"Ultron wants to write its notes ({where})",
                                                                              f"bold {AMBER}"),
                                         title_align="left", border_style=AMBER))
                for w in warnings:
                    self.console.print(Text(f"⚠  {w}", style=AMBER))
                if not sys.stdin.isatty():
                    return False
                approved = self._ask("Save these notes? [y/N]: ") in ("y", "yes")
                self.console.print(Text("saved" if approved else "rejected", style="green" if approved else EMBER))
                return approved
            body = Text()
            body.append("JavaScript / page action:\n" if is_js else "Command:\n", style="bold")
            body.append(visible(command) + "\n\n", style="bold white")
            if is_js:
                body.append(f"Runs in page: {where}\nTimeout: 30s", style=ASH)
            else:
                body.append(f"Working directory: {where}\nTimeout: 60s", style=ASH)
            if "\n" in command and not is_js:
                body.append("\nNote: this command spans multiple lines.", style=AMBER)
            if visible(command) != command:
                body.append("\nNote: contains hidden/control characters (shown as escapes).", style=f"bold {EMBER}")
            title = "browser wants to run something in the page" if is_js else "run_shell wants to run"
            self.console.print(Panel(body, title=_title(title, f"bold {AMBER}"), title_align="left",
                                     border_style=AMBER))
            for w in warnings:
                self.console.print(Text(f"⚠  {w}", style=f"bold {EMBER}" if "Proposed after" in w else AMBER))
            if not sys.stdin.isatty():
                self.console.print(Text("No interactive terminal; command denied.", style=f"bold {EMBER}"))
                return False
            approved = self._ask("Run it? [y/N]: ") in ("y", "yes")
            self.console.print(Text("approved" if approved else "denied", style="green" if approved else EMBER))
            return approved
        finally:
            if self.compact and self.console.is_terminal:
                self._set_status("working...")
