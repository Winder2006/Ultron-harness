"""Background shell jobs: long builds, test suites or installs that outlive one tool call.

run_shell(background=true) starts the command in the same sandbox run_shell would use (the no-network sandbox, or
the network sandbox in auto mode) and returns a job id at once; the `job` tool lists jobs, shows their output,
and stops them. Bounds: at most MAX_JOBS running, each killed after MAX_JOB_SECONDS or when its output passes
MAX_LOG_BYTES; every job is killed when the session ends. Output goes to a log file outside the workspace.

Each sandboxed command has its own network namespace, so a server started as a job can't be reached from a later
run_shell command; start a server and the requests to it in the same command instead.
"""
from __future__ import annotations

import atexit
import os
import signal
import subprocess
import tempfile
import threading
import time

from .base import Tool, ToolContext, ToolError, truncate_middle

MAX_JOBS = 4
MAX_JOB_SECONDS = 3600
MAX_LOG_BYTES = 20_000_000
TAIL_CHARS = 6000

_ALL: list["Job"] = []


class Job:
    def __init__(self, jid: int, command: str, argv: list[str], cwd: str, env: dict, where: str):
        self.id, self.command, self.where = jid, command, where
        self.dir = tempfile.mkdtemp(prefix="ultron-job-")
        self.log_path = os.path.join(self.dir, "output.log")
        self.started = time.monotonic()
        self.ended: float | None = None
        self.killed_reason = ""
        with open(self.log_path, "wb") as log:
            self.proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
        _ALL.append(self)
        threading.Thread(target=self._watch, daemon=True, name=f"job-{jid}").start()

    def _watch(self) -> None:
        while self.proc.poll() is None:
            time.sleep(1)
            if time.monotonic() - self.started > MAX_JOB_SECONDS:
                self.stop(f"ran longer than {MAX_JOB_SECONDS}s")
            elif os.path.exists(self.log_path) and os.path.getsize(self.log_path) > MAX_LOG_BYTES:
                self.stop(f"wrote more than {MAX_LOG_BYTES // 1_000_000} MB of output")
        self.ended = self.ended or time.monotonic()

    def stop(self, reason: str = "stopped") -> None:
        if self.proc.poll() is None:
            self.killed_reason = reason
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        self.ended = self.ended or time.monotonic()

    @property
    def running(self) -> bool:
        return self.proc.poll() is None

    def status(self) -> str:
        secs = (self.ended or time.monotonic()) - self.started
        state = "running" if self.running else (f"stopped: {self.killed_reason}" if self.killed_reason
                                                else f"finished, exit code {self.proc.returncode}")
        return f"job {self.id} [{state}, {secs:.0f}s, {self.where}]: {self.command[:150]}"

    def tail(self, chars: int = TAIL_CHARS) -> str:
        try:
            size = os.path.getsize(self.log_path)
            with open(self.log_path, "rb") as f:
                f.seek(max(0, size - chars))
                return f.read().decode("utf-8", errors="replace")
        except OSError:
            return ""


def start(ctx: ToolContext, command: str, argv: list[str], cwd: str, env: dict, where: str) -> Job:
    jobs = ctx.jobs if ctx.jobs is not None else []
    ctx.jobs = jobs
    if sum(1 for j in jobs if j.running) >= MAX_JOBS:
        raise ToolError(f"{MAX_JOBS} background jobs are already running; wait for one or stop it (job action=stop)")
    job = Job(len(jobs) + 1, command, argv, cwd, env, where)
    jobs.append(job)
    return job


def stop_all(ctx: ToolContext | None = None) -> None:
    for job in (ctx.jobs if ctx is not None and ctx.jobs else list(_ALL)):
        job.stop("the session ended")


atexit.register(stop_all)


def job_tool(args: dict, ctx: ToolContext) -> str:
    jobs = ctx.jobs or []
    action = (args.get("action") or "list").lower()
    if action == "list":
        return "\n".join(j.status() for j in jobs) or "No background jobs in this session."
    try:
        job = jobs[int(args.get("id")) - 1]
    except (TypeError, ValueError, IndexError):
        raise ToolError(f"no job {args.get('id')!r}; job action=list shows them")
    if action in ("status", "output", "logs"):
        wait = max(0, min(int(args.get("wait") or 0), 120))
        deadline = time.monotonic() + wait
        while wait and job.running and time.monotonic() < deadline:
            time.sleep(0.5)
        return f"{job.status()}\n--- last output ---\n{truncate_middle(job.tail(), TAIL_CHARS)}"
    if action == "stop":
        job.stop("stopped on request")
        return job.status()
    raise ToolError("action must be list, status (with id, optional wait seconds) or stop")


JOB_TOOL = Tool(
    "job", "Background jobs started with run_shell(background=true): action list, status (id, optional wait up to "
    "120 seconds for it to finish; shows the latest output) or stop (id).",
    {"type": "object", "properties": {"action": {"type": "string"}, "id": {"type": "integer"},
                                      "wait": {"type": "integer", "description": "status: seconds to wait for the job"}},
     "required": []}, job_tool, extra_time=lambda a: max(0, min(int(a.get("wait") or 0), 120)))
