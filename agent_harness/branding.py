"""Ultron branding: name, version, palette and the startup banner."""
from __future__ import annotations

from rich.console import Console
from rich.text import Text

NAME = "Ultron"
VERSION = "1.0"

# Palette: dark-to-bright reds, amber for anything that needs the user's attention.
BLOOD = "#5c0a14"      # darkest: panel borders for routine output
OXBLOOD = "#8b0f1f"    # borders for assistant replies
CRIMSON = "#c1121f"    # accents, tool names, the seam
EMBER = "#ff3b3b"      # errors
ROSE = "#e07a7a"       # secondary text (tool arguments)
AMBER = "#ffb000"      # notices and approval prompts
ASH = "grey50"         # dim info
AUTO = "#9e2a2b"       # actions applied without asking

WORDMARK = [
    "██╗   ██╗██╗  ████████╗██████╗  ██████╗ ███╗   ██╗",
    "██║   ██║██║  ╚══██╔══╝██╔══██╗██╔═══██╗████╗  ██║",
    "██║   ██║██║     ██║   ██████╔╝██║   ██║██╔██╗ ██║",
    "██║   ██║██║     ██║   ██╔══██╗██║   ██║██║╚██╗██║",
    "╚██████╔╝███████╗██║   ██║  ██║╚██████╔╝██║ ╚████║",
    " ╚═════╝ ╚══════╝╚═╝   ╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═══╝",
]
# One shade per row, dark at the top to bright at the bottom.
GRADIENT = ["#4a0610", "#6b0a17", "#8b0f1f", "#ab1424", "#c9182a", "#e81c30"]


def banner(console: Console, status: str) -> None:
    """Print the wordmark in a red gradient, a red seam line, and a one-line status."""
    width = len(WORDMARK[0])
    if console.width < width + 2:  # narrow terminal: a compact one-line mark instead
        console.print(Text(f"▌ {NAME.upper()} ", style=f"bold {CRIMSON}") + Text(status, style=ASH))
        return
    console.print()
    for row, colour in zip(WORDMARK, GRADIENT):
        console.print(Text(row, style=f"bold {colour}"))
    console.print(Text("━" * width, style=CRIMSON))
    console.print(Text(f" v{VERSION} · {status}", style=ASH))
    console.print()
