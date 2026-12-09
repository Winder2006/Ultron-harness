"""Streamed answers, checked on a model of a real terminal: scrollback, and a cursor that can't go above the top of
the screen (which is what made long answers repeat over and over). Whatever an answer's length, the terminal must
end up holding it exactly once, looking just as it does printed whole, and finished parts must reach the
scrollback while the rest is still arriving."""
import re
import time

import pytest
from rich.cells import cell_len
from rich.console import Console
from rich.markdown import Markdown
from rich.text import Text

from agent_harness.ui import RichUI, settled_length

_CSI = re.compile(r"\x1b\[([0-9;?]*)([@-~])")
_OSC = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")


class Terminal:
    """Just enough of a VT terminal for Rich's live display: text with line wrap, CR, LF with scrolling, cursor up
    (stopping at the top of the screen, as a real terminal's does) and erase line. Colours and links are ignored."""

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.rows: list[list[str]] = [[]]
        self.top = self.row = self.col = 0
        self.raw: list[str] = []

    def flush(self):
        pass

    def _newline(self):
        self.row += 1
        while len(self.rows) <= self.row:
            self.rows.append([])
        self.top = max(self.top, self.row - self.height + 1)
        self.col = 0

    def write(self, data: str) -> int:
        self.raw.append(data)
        i = 0
        while i < len(data):
            ch = data[i]
            if ch == "\x1b":
                osc = _OSC.match(data, i)
                if osc:
                    i = osc.end()
                    continue
                csi = _CSI.match(data, i)
                assert csi, f"unexpected escape sequence {data[i:i + 12]!r}"
                params, final = csi.groups()
                if final == "A":
                    self.row = max(self.top, self.row - (int(params) if params.isdigit() else 1))
                elif final == "K":
                    line = self.rows[self.row]
                    if params in ("", "0"):
                        del line[self.col:]
                    else:
                        line.clear()
                elif final not in "mhl":
                    raise AssertionError(f"escape sequence not modelled: {csi.group(0)!r}")
                i = csi.end()
                continue
            if ch == "\n":
                self._newline()
            elif ch == "\r":
                self.col = 0
            else:
                w = cell_len(ch)
                if self.col + w > self.width:
                    self._newline()
                line = self.rows[self.row]
                while len(line) < self.col + w:
                    line.append(" ")
                line[self.col] = ch
                for k in range(1, w):
                    line[self.col + k] = ""
                self.col += w
            i += 1
        return len(data)

    def lines(self) -> list[str]:
        out = ["".join(r).rstrip() for r in self.rows]
        while out and not out[-1]:
            out.pop()
        return out

    def scrollback(self) -> list[str]:
        return ["".join(r).rstrip() for r in self.rows[: self.top]]

    def screen(self) -> list[str]:
        return ["".join(r).rstrip() for r in self.rows[self.top: self.top + self.height]]


W, H = 60, 12


def console_on(term: Terminal, interactive: bool = True) -> Console:
    return Console(file=term, width=term.width, height=term.height, force_terminal=interactive,
                   force_interactive=interactive, color_system="standard" if interactive else None,
                   legacy_windows=False, highlight=False, _environ={})


def make_ui(width=W, height=H, interactive=True):
    term = Terminal(width, height)
    u = RichUI(console=console_on(term, interactive), compact=True)
    # Redraw after every piece, the most redraws there can be: no interval, and a stopped clock so a slow render
    # doesn't stretch the interval.
    u.stream_interval, u.stream_ticker, u._clock = 0.0, False, lambda: 0.0
    return u, term


def printed_whole(answer: str, width=W, height=H, interactive=True) -> list[str]:
    """What the terminal shows when the same answer is printed in one go (no live display at all)."""
    term = Terminal(width, height)
    console = console_on(term, interactive)
    console.print(Text("ultron ›"))
    console.print(Markdown(answer, code_theme="monokai"))
    return term.lines()


def stream(u: RichUI, answer: str, step: int = 7, end: bool = True) -> None:
    for i in range(0, len(answer), step):
        u.stream_text(answer[i:i + step])
    if end:
        u.stream_end()


LONG = """Yes - and this is one of the better-trodden areas of data law. Short answer: a pure scraper business model \
is legally shaky, but there are several realistic ways to make it workable. Here's the landscape:

## The legal background

**Scraping itself isn't (necessarily) illegal - it's a contract problem.**

- After *hiQ Labs v. LinkedIn* (9th Cir. 2019, reaffirmed 2022), scraping publicly visible pages is very unlikely \
to violate the CFAA.
- But hiQ lost the war: LinkedIn won a breach-of-contract claim in 2022, settled, and hiQ is permanently enjoined.
- So the practical risk isn't criminal - it's a contract/civil suit.

## A sketch

```python
import time


def polite_fetch(urls):
    for url in urls:
        time.sleep(1)

        yield url
```

| Approach | Risk | Notes |
|---|---|---|
| Public pages, no login | Low | Respect robots.txt |
| Logged-in scraping | High | Breaches the user agreement |

> Not legal advice.

1. Talk to a lawyer.
2. Keep records of what you collect.

That's the landscape.
"""


def test_long_answer_ends_up_on_the_terminal_once():
    u, term = make_ui()
    stream(u, LONG)
    lines = term.lines()
    assert len(printed_whole(LONG)) > 3 * H  # several screens tall
    assert lines == printed_whole(LONG)
    assert sum(line.startswith("ultron ›") for line in lines) == 1
    assert sum("Here's the landscape:" in line for line in lines) == 1


@pytest.mark.parametrize("step", [1, 3, 50])
def test_any_chunking_gives_the_same_result(step):
    u, term = make_ui()
    stream(u, LONG, step=step)
    assert term.lines() == printed_whole(LONG)


def test_a_block_taller_than_the_screen_is_cut_to_fit_while_it_streams():
    code = "```python\n" + "\n".join(f"line_{i} = {i}" for i in range(40)) + "\n```\n"
    answer = "Here is the script:\n\n" + code + "\nThat's all."
    u, term = make_ui()
    stream(u, answer[: answer.index("line_30")], end=False)
    screen = term.screen()
    assert any("more lines above" in line for line in screen)  # says that part of the block is hidden for now
    assert any("line_29 = 29" in line for line in screen)      # and shows the newest lines
    assert sum("line_5 = 5" == line.strip() for line in term.lines()) == 0  # hidden, not yet printed
    stream(u, answer[answer.index("line_30"):])
    assert term.lines() == printed_whole(answer)
    assert not any("more lines above" in line for line in term.lines())


def test_finished_blocks_reach_the_scrollback_while_the_rest_streams():
    paragraphs = [f"Paragraph {i}: " + "word " * 25 for i in range(8)]
    answer = "\n\n".join(paragraphs)
    u, term = make_ui()
    stream(u, answer[:-30], end=False)
    assert sum(line.startswith("Paragraph 0:") for line in term.scrollback()) == 1
    assert sum(line.startswith("Paragraph 3:") for line in term.lines()) == 1
    stream(u, answer[-30:])
    assert term.lines() == printed_whole(answer)


def test_redraws_are_throttled():
    u, term = make_ui()
    now = [0.0]
    u._clock = lambda: now[0]
    u.stream_interval = 0.1
    pieces = [f"word{i} " for i in range(1000)]
    for piece in pieces:
        u.stream_text(piece)
        now[0] += 0.001  # 1000 pieces over one second
    live = u._live
    assert live is not None
    u.stream_end()
    assert live.renders <= 15  # about ten redraws a second, not one per piece
    assert term.lines() == printed_whole("".join(pieces))


def test_text_held_back_by_the_throttle_is_drawn_during_a_pause():
    u, term = make_ui()
    u.stream_interval, u.stream_ticker = 0.05, True
    u.stream_text("Hello")           # the first piece is drawn at once
    u.stream_text(" there, world")   # this one arrives within the interval and waits...
    deadline = time.monotonic() + 5
    while not any("world" in line for line in term.lines()) and time.monotonic() < deadline:
        time.sleep(0.01)
    shown = list(term.lines())
    u.stream_end()
    assert any("Hello there, world" in line for line in shown)  # ...drawn by the ticker, no more text needed
    assert term.lines() == printed_whole("Hello there, world")


def test_interrupted_answer_keeps_what_arrived_and_the_next_one_starts_fresh():
    u, term = make_ui()
    partial = LONG[:700]
    stream(u, partial, end=False)
    u.reset_display()  # Ctrl+C
    assert term.lines() == printed_whole(partial)
    stream(u, "Next answer.")
    lines = term.lines()
    assert sum(line.startswith("ultron ›") for line in lines) == 2 and lines[-1] == "Next answer."


def test_other_output_finishes_the_streamed_answer_first():
    u, term = make_ui()
    stream(u, "First part of the answer.\n\nSecond part", end=False)
    u.notice("a notice")
    assert term.lines()[-1] == "a notice"
    assert u._live is None
    u.stream_end()


def test_model_text_cannot_send_escape_sequences():
    u, term = make_ui()
    stream(u, "Look \x1b[2J\x1b[H here\n\n" + LONG)
    raw = "".join(term.raw)
    assert "\x1b[2J" not in raw and "\x1b[H" not in raw
    assert any("␛[2J␛[H" in line for line in term.lines())


# Markdown whose blocks are easy to split wrongly: printing settled blocks one by one must look exactly like the
# whole answer printed at once (blank lines between blocks included).
TRICKY = {
    "paragraphs": "One **bold** and a [link](https://x.test).\n\nTwo.\n\n\n\nThree after extra blank lines.",
    "fence_with_blank_lines": "Code:\n\n```python\ndef f():\n    return 1\n\n\ndef g():\n    return 2\n```\n\n~~~\nraw\n\n"
                              "raw2\n~~~\n\nEnd.",
    "longer_closing_fence": "````md\n```\ninner\n\n```\nstill code\n````\n\nafter",
    "backticks_in_info_string": "```not a fence ` here\n\ntext",
    "indented_code": "Para:\n\n    code line\n\n    more code\n\nback",
    "loose_list": "Intro\n\n- a\n- b\n\n- c joins the list above\n\nend",
    "loose_list_of_twelve": "\n\n".join(f"{i}. item {i}" for i in range(1, 13)) + "\n\nDone.",
    "list_item_continued": "1. step one\n\n   more about step one\n\n2. step two\n\n   ```bash\n   echo hi\n\n"
                           "   echo there\n   ```\n\n3. step three\n\nAfter.",
    "list_then_paragraph": "Points:\n- a\n  - nested\n- b\n\nSo the risk is civil.",
    "table": "| a | b |\n|---|---|\n| 1 | 2 |\n| long cell value | 3 |\n\nAfter the table.\n\n| x |\n|---|\n| y |",
    "quotes": "> quoted\n> more\n\n> second quote\n\nplain",
    "rules": "One.\n\n---\n\nTwo.\n\n***\n\n# Heading after a rule\n\n---\n\n- list after a rule\n\n---\n\n"
             "> quote after a rule\n\nText\n---\nunder a setext heading",
    "opens_with_list": "- a\n- b\n\nPara\n\n| t |\n|---|\n| u |\n\n![img](https://x.test/a.png)\n\nend",
    "opens_with_quote": "> starts with a quote\n\nthen text\n\n1. one\n2. two\n\n```\ncode after list\n```\n\n"
                        "<div>html</div>\n\nlast",
    "html_comment": "Before\n\n<!-- a comment\n\nstill the comment -->\n\nAfter",
    "html_pre": "Before\n\n<pre>\nkeep\n\nthis\n</pre>\n\nAfter",
    "leading_blank_lines": "\n\nHello there.\n\nSecond.",
    "crlf": "Line one.\r\n\r\nLine two.\r\n\r\n- a\r\n- b\r\n\r\nend",
    "headings": "# Title\n\nIntro.\n\n## Section\n\nBody.\n\n### Sub\n\nMore.",
}


@pytest.mark.parametrize("name", sorted(TRICKY))
def test_printing_settled_blocks_looks_like_the_whole_answer(name):
    answer = TRICKY[name]
    u, term = make_ui(width=50, interactive=False)  # no live region: exactly what is printed for good
    for ch in answer:  # one character at a time: every point where a block could be split too early
        u.stream_text(ch)
    u.stream_end()
    assert term.lines() == printed_whole(answer, width=50, interactive=False)


@pytest.mark.parametrize("name", sorted(TRICKY))
def test_tricky_markdown_on_a_terminal(name):
    u, term = make_ui(width=50, height=8)
    stream(u, TRICKY[name], step=2)
    assert term.lines() == printed_whole(TRICKY[name], width=50, height=8)


def test_settled_length():
    assert settled_length("Para one.\n\nPara tw") == len("Para one.\n\n")
    assert settled_length("Para one.\n\n") == 0               # the next block hasn't started
    assert settled_length("```\na\n\nb") == 0                  # inside a code fence
    assert settled_length("- a\n\n- b\n\nc") == len("- a\n\n- b\n\n")  # list items stay together
    assert settled_length("- a\n\n  more of a\n\nnext") == len("- a\n\n  more of a\n\n")
    assert settled_length("- a\n\n1") == 0                     # could still become another list item
    assert settled_length("Intro\n\n1") == len("Intro\n\n")    # no list above it to join
    assert settled_length("<!-- x\n\ny -->\n\nz") == len("<!-- x\n\ny -->\n\n")
