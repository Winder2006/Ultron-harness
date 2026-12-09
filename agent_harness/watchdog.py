"""Hard wall-clock limits for everything the agent loop waits on: a last-resort safety net against hangs.

Every tool and the model client have their own timeouts. This module catches whatever slips past them (a bug,
a library call with no timeout, a stuck process), so a stuck call ends with an error the model can see and the
turn carries on, instead of the whole session freezing.

How: SIGALRM. Its handler raises Deadline in the main thread, which interrupts blocking waits there (select,
socket reads, subprocess pipes, sleeps, Playwright's event loop), the same way Ctrl+C does. Off the main
thread, or where setitimer doesn't exist, it does nothing (tools' own timeouts still apply).

Rules:
- Deadline derives from BaseException, so a tool's `except Exception` can't swallow it.
- After it first fires it keeps firing every REFIRE_S seconds until the call has unwound, so cleanup code that
  itself gets stuck is interrupted too.
- One deadline at a time: a hard_deadline() nested inside an armed one does nothing (the outer one protects).
- paused(): time spent waiting for the human (approval prompts) doesn't count.
"""
from __future__ import annotations

import signal
import threading
from contextlib import contextmanager
from typing import Iterator

REFIRE_S = 5.0


class Deadline(BaseException):
    """Raised when a hard deadline expires. BaseException on purpose: see the module docstring."""

    def __init__(self, seconds: float, what: str):
        super().__init__(f"{what} did not finish within {seconds:g}s")
        self.seconds = seconds
        self.what = what


_active: tuple[float, str] | None = None


def supported() -> bool:
    return hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()


def active() -> bool:
    return _active is not None


@contextmanager
def hard_deadline(seconds: float, what: str) -> Iterator[bool]:
    """Raise Deadline in this (main) thread if the block runs longer than `seconds` (0 = no limit).
    Yields True if this call armed a deadline."""
    global _active
    if not seconds or seconds <= 0 or _active is not None or not supported():
        yield False
        return

    def on_alarm(signum, frame):
        raise Deadline(seconds, what)

    previous = signal.signal(signal.SIGALRM, on_alarm)
    _active = (seconds, what)
    signal.setitimer(signal.ITIMER_REAL, seconds, REFIRE_S)
    try:
        yield True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        _active = None
        signal.signal(signal.SIGALRM, previous if previous is not None else signal.SIG_DFL)


@contextmanager
def paused() -> Iterator[None]:
    """Stop the clock of the armed deadline (if any) while waiting for the human."""
    if _active is None or not supported():
        yield
        return
    remaining, interval = signal.setitimer(signal.ITIMER_REAL, 0)
    try:
        yield
    finally:
        if _active is not None:
            signal.setitimer(signal.ITIMER_REAL, max(remaining, 0.01), interval or REFIRE_S)
