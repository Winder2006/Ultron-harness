"""run_shell.

Default: the command runs automatically inside a bubblewrap sandbox with NO network, a read-only system, an
empty /tmp and /home, and only the workspace mounted (writable). It cannot see API keys, Pi, the harness, or
anything else in the home folder.

With sandbox=false (needed for network access or files outside the workspace) the command runs as the user
with full access, and the human must type "y" first. In auto mode it runs without asking in the network sandbox
instead (internet on, still only the workspace visible). full_access=true asks, unless AUTO_FULL_ACCESS=allow: then
it runs without asking in the full-access box (full_access_argv: every file and the network, but keys and saved
logins hidden, the harness, logs and history read-only, the harness's processes invisible). In auto mode, commands
that download scripts or programs (danger.script_download) always ask, and blocklisted ones are refused.

Both sandboxes also see the harness's own Python environment read-only (toolchain_args), so pytest works. Long
commands take a timeout argument (up to MAX_SHELL_TIMEOUT) or run as background jobs (jobs.py).
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

from ..config import HARNESS_DIR, SANDBOX_DIR
from .base import Tool, ToolContext, ToolError, truncate_middle

MAX_SHELL_TIMEOUT = 1200  # run_shell's timeout argument: up to 20 minutes for long builds and test suites

_SECRET_ENV = re.compile(r"(?i)(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|COOKIE)")


def scrubbed_env() -> dict[str, str]:
    """The harness never puts keys in os.environ, but strip anything secret-looking inherited from the parent
    shell anyway."""
    return {k: v for k, v in os.environ.items()
            if not _SECRET_ENV.search(k) and not k.startswith(("LLM_", "BRAVE_"))}


def bwrap_argv(workspace: str, command: str, extra: tuple | list = ()) -> list[str]:
    """extra: more bubblewrap arguments (binds, --setenv) placed before the command."""
    bwrap = shutil.which("bwrap") or "/usr/bin/bwrap"
    argv = [bwrap, "--unshare-all", "--die-with-parent", "--new-session",
            "--ro-bind", "/usr", "/usr", "--ro-bind", "/etc", "/etc"]
    for link, target in (("/bin", "usr/bin"), ("/lib", "usr/lib"), ("/lib64", "usr/lib64"), ("/sbin", "usr/sbin")):
        if os.path.islink(link):
            argv += ["--symlink", target, link]
    argv += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/home", "--tmpfs", "/root",
             "--bind", workspace, workspace, "--chdir", workspace, "--clearenv",
             "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin", "--setenv", "HOME", workspace,
             "--setenv", "LANG", "C.UTF-8", "--setenv", "TERM", "dumb", "--setenv", "TMPDIR", "/tmp",
             *extra, "/bin/bash", "-c", command]
    return argv


def toolchain_args(cfg=None) -> list[str]:
    """The harness's own Python environment, visible READ-ONLY inside the run_shell sandboxes and first on PATH, so
    pytest (and the other reviewed, hash-pinned packages) work there with no download. It holds packages only: the
    harness code, its .env and everything else under harness/ stay invisible. Read-only matters: the harness itself
    imports these packages. SANDBOX_TOOLCHAIN=false turns it off."""
    if cfg is not None and not getattr(cfg, "sandbox_toolchain", True):
        return []
    venv = Path(sys.prefix)  # the venv the harness runs in (harness/.venv)
    if sys.prefix == sys.base_prefix or venv.is_symlink() or not (venv / "pyvenv.cfg").is_file() \
            or not (venv / "bin" / "python").exists():
        return []
    # Never expose more than a package folder: not one holding a .env, the harness, the workspace or home.
    if (venv / ".env").exists() or HARNESS_DIR.is_relative_to(venv) or venv == Path.home() or \
            (cfg is not None and (Path(cfg.workspace).is_relative_to(venv) or venv.is_relative_to(cfg.workspace))):
        return []
    v = str(venv)
    return ["--ro-bind", v, v, "--setenv", "PATH", f"{v}/bin:/usr/local/bin:/usr/bin:/bin"]


def network_sandbox_argv(workspace: str, command: str, extra: tuple | list = ()) -> list[str]:
    """The shell sandbox with the network ON: still only the workspace visible (no keys, harness, saved logins or
    logs), home a throwaway tmpfs. Auto mode runs commands that need the network here instead of asking."""
    net = ["--share-net"]
    real = os.path.realpath("/etc/resolv.conf")  # on WSL a symlink into /mnt/wsl, which the sandbox can't see
    if real != "/etc/resolv.conf" and os.path.exists(real):
        net += ["--ro-bind", real, real]
    return bwrap_argv(workspace, command, [*net, *extra])


def protected_paths(cfg) -> tuple[list[str], list[str]]:
    """(hidden, read_only) paths for the full-access box. Hidden: keys and credentials, saved logins, assessment
    records. Read-only: the harness (code, venv), its launcher, logs, saved sessions, /undo history, backups, the
    user's instruction and scope files, the model's notes, shell startup files."""
    home = Path.home()
    hidden = [HARNESS_DIR / ".env", home / ".pi", home / ".ssh", home / ".gnupg", home / ".netrc",
              home / ".git-credentials", home / ".config" / "gh", home / ".docker",
              getattr(cfg, "profiles_dir", None), getattr(cfg, "assessments_dir", None)]
    read_only = [HARNESS_DIR, home / ".local" / "bin", home / ".bashrc", home / ".profile", home / ".bash_profile",
                 home / ".bash_logout", SANDBOX_DIR / "backups", getattr(cfg, "log_dir", None),
                 getattr(cfg, "sessions_dir", None), getattr(cfg, "snapshot_dir", None),
                 getattr(cfg, "agents_file", None), getattr(cfg, "scope_file", None),
                 getattr(cfg, "notes_file", None), getattr(cfg, "tools_dir", None)]
    return [str(p) for p in hidden if p], [str(p) for p in read_only if p]


def full_access_argv(cfg, command: str) -> list[str]:
    """Full access without asking (auto mode, AUTO_FULL_ACCESS=allow): the whole filesystem as the user, network on,
    but in its own PID namespace (the harness and its memory are out of reach) with the protected_paths hidden or
    read-only. Read-only binds come first, so a hidden file inside a read-only folder (harness/.env) is still hidden."""
    bwrap = shutil.which("bwrap") or "/usr/bin/bwrap"
    argv = [bwrap, "--die-with-parent", "--new-session", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
            "--bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
    hidden, read_only = protected_paths(cfg)
    for p in read_only:
        real = os.path.realpath(p)
        if os.path.exists(real):
            argv += ["--ro-bind", real, real]
    for p in hidden:
        real = os.path.realpath(p)
        if os.path.isdir(real):
            argv += ["--tmpfs", real]
        elif os.path.exists(real):
            argv += ["--ro-bind", "/dev/null", real]
    return argv + ["--chdir", str(cfg.workspace), "/bin/bash", "-c", command]


@lru_cache(maxsize=4)
def sandbox_works(workspace: str) -> tuple[bool, str]:
    """Self-test: can bubblewrap start, and is the network really gone inside it?"""
    if not shutil.which("bwrap"):
        return False, "bubblewrap (bwrap) is not installed"
    probe = "python3 -c \"import socket; s=socket.socket(); s.settimeout(2); s.connect(('1.1.1.1', 443))\" 2>/dev/null && echo NET || echo NONET"
    try:
        r = subprocess.run(bwrap_argv(workspace, probe), capture_output=True, text=True, timeout=20,
                           stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"bubblewrap failed to start: {e}"
    if r.returncode != 0:
        return False, f"bubblewrap failed: {(r.stderr or r.stdout).strip()[:200]}"
    if "NONET" not in r.stdout:
        return False, "bubblewrap started but the network was still reachable inside it"
    return True, ""


OUTPUT_GRACE = 2.0  # seconds to keep reading output after the command has ended or been killed
_POLL = 0.25


def _read(proc: subprocess.Popen, seconds: float) -> tuple[bytes, bool]:
    """communicate() for at most `seconds`. Returns (all output so far, whether the output pipe reached EOF).
    Python keeps what it has read across calls, so a TimeoutExpired carries the output collected so far."""
    try:
        out, _ = proc.communicate(timeout=max(0.0, seconds))
        return out or b"", True
    except subprocess.TimeoutExpired as e:
        return e.output or b"", False


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)  # kill the whole process group, not just bash
    except (ProcessLookupError, PermissionError):
        pass


def _run(argv: list[str], cwd: str, env: dict, timeout: int, limit: int) -> tuple[str, int, bool, bool]:
    """Run argv and return (output, exit code, timed out, output pipe still held open).

    Never blocks for much longer than `timeout`. A process that left bash's process group (setsid, a
    self-daemonising server, tmux, ssh -f, ...) survives killpg and keeps the output pipe open; waiting for EOF
    would then hang the whole turn. So once the command itself has ended or been killed, we read for at most
    OUTPUT_GRACE seconds (twice: before and after killing leftovers in its group) and then stop listening."""
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + timeout
    timed_out = False
    out, done = b"", False
    try:
        while not done:
            out, done = _read(proc, min(_POLL, deadline - time.monotonic()))
            if done:
                break
            if proc.poll() is not None:
                # The command finished, but something it started still holds the pipe. Give it a moment to
                # finish writing, then kill what is left in its process group (as the timeout would anyway).
                out, done = _read(proc, OUTPUT_GRACE)
                if not done:
                    _kill_group(proc)
                    out, done = _read(proc, OUTPUT_GRACE)
                break
            if time.monotonic() >= deadline:
                timed_out = True
                _kill_group(proc)
                out, done = _read(proc, OUTPUT_GRACE)
                break
    except BaseException:
        # Cut off from outside (watchdog Deadline, Ctrl+C): don't leave the command running behind us.
        _kill_group(proc)
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        raise
    held_open = not done
    if held_open and proc.stdout is not None:
        try:
            proc.stdout.close()  # stop listening; the detached process gets EPIPE if it writes again
        except OSError:
            pass
    try:
        proc.wait(timeout=OUTPUT_GRACE)
    except subprocess.TimeoutExpired:
        pass
    code = proc.returncode if proc.returncode is not None else -1
    return truncate_middle(out.decode("utf-8", errors="replace"), limit), code, timed_out, held_open


def requested_seconds(args: dict) -> int:
    """How long this run_shell call may legitimately take (its timeout argument), for the dispatch watchdog."""
    t = args.get("timeout")
    return max(1, min(int(t), MAX_SHELL_TIMEOUT)) if isinstance(t, int) and not isinstance(t, bool) else 0


def run_shell(args: dict, ctx: ToolContext) -> str:
    command = args["command"]
    if not command.strip():
        raise ToolError("command is empty")
    cwd = str(ctx.cfg.workspace)
    timeout = requested_seconds(args) or ctx.cfg.shell_timeout
    background = args.get("background") is True
    full_access = args.get("full_access") is True
    sandboxed = ctx.cfg.shell_sandbox and args.get("sandbox", True) is not False and not full_access
    from ..danger import classify, script_download
    from .base import auto_mode
    danger = classify(command)
    fetch = script_download(command)
    auto = auto_mode(ctx)
    # Auto mode: a command that needs the network runs in the network sandbox without asking, unless it's
    # dangerous (blocked). Full access asks, unless AUTO_FULL_ACCESS=allow: then it runs in the full-access box.
    # Without bubblewrap there's no sandbox, so it asks as before.
    network_box = not sandboxed and not full_access and auto and ctx.cfg.shell_sandbox
    full_box = (full_access and auto and ctx.cfg.shell_sandbox
                and getattr(ctx.cfg, "auto_full_access", "ask") == "allow")
    ask_anyway = bool(fetch) and (network_box or full_box)   # downloaded scripts and programs always ask
    if network_box or full_box or (sandboxed and auto):  # auto mode blocks dangerous commands wherever it skips asking
        from .. import scope
        if (network_box or full_box) and scope.active() is not None:
            danger = danger or ("would reach the network outside the assessment scope (use run_network, which "
                                "enforces the scope)")
        if danger:
            if ctx.log:
                ctx.log.event("approval", tool="run_shell", command=command, cwd=cwd, decision="blocked (auto mode)",
                              reason=danger)
            if ctx.display:
                try:
                    ctx.display("shell_blocked", danger, command, [])
                except Exception:
                    pass
            return (f"BLOCKED by auto mode: this command {danger}. It was NOT run. Find a safer way to do it, or "
                    "tell the user what you wanted to run so they can run it themselves or switch to ask mode "
                    "(/auto off).")
    if sandboxed:
        ok, why = sandbox_works(cwd)
        if not ok:
            raise ToolError(f"the shell sandbox is unavailable ({why}). Retry with sandbox=false; the user will "
                            "be asked to approve the command.")
    warnings = []
    if ctx.web_content_this_turn:
        warnings.append("Proposed after reading web content. A web page may have suggested this command.")
    elif ctx.web_content_in_session:
        warnings.append("Web content was read earlier in this session.")

    if fetch:
        warnings.append(f"Downloads a script or program: this command {fetch}.")
    if danger and not sandboxed and not network_box and not full_box:  # ask mode / full access: the user decides
        warnings.append(f"Looks dangerous: this command {danger}.")
    if sandboxed:
        decision = "auto (sandboxed)"
        approved = True
        if ctx.display:
            try:
                ctx.display("shell_sandboxed", cwd, command, warnings)
            except Exception:
                pass
    elif (network_box or full_box) and not ask_anyway:
        decision = "auto (network sandbox)" if network_box else "auto (full access, keys hidden)"
        approved = True
        if ctx.display:
            try:
                ctx.display("shell_network" if network_box else "shell_full", cwd, command, warnings)
            except Exception:
                pass
    else:
        if ask_anyway:
            warnings.append("Auto mode asks before running commands that download scripts or programs.")
        elif full_access and auto:
            warnings.append("Full access requested: auto mode asks for this (AUTO_FULL_ACCESS=allow or /auto full "
                            "runs these without asking, with keys hidden).")
        if network_box:
            warnings.append("Runs in the network sandbox: internet on, only the workspace visible.")
        elif full_box:
            warnings.append("Runs with full access to your files and the network; keys and saved logins stay "
                            "hidden, the harness and logs read-only.")
        elif ctx.cfg.shell_sandbox:
            warnings.append("Runs WITHOUT the sandbox: full network access and access to your files.")
        from .. import scope
        if scope.active() is not None:
            warnings.append("An assessment scope is active, and this command is NOT limited by it.")
        try:
            approved = ctx.approver(command, cwd, warnings, "shell") is True  # strictly True, not merely truthy
        except Exception:
            approved = False  # any failure to get an answer counts as "no"
        decision = "approved" if approved else "denied"
    if ctx.log:
        ctx.log.event("approval", tool="run_shell", command=command, cwd=cwd, warnings=warnings,
                      sandboxed=sandboxed, decision=decision)
    if not approved:
        return ("The user DENIED this command; it was NOT run. Do not retry it. "
                "Ask the user how they want to proceed.")
    if ctx.snapshots is not None:
        try:
            ctx.snapshots.snapshot(f"run_shell: {command[:80]}")
        except Exception as e:
            raise ToolError(f"workspace snapshot failed, so the command was NOT run: {e}")
    tools = toolchain_args(ctx.cfg)
    if sandboxed:
        argv, env, where = bwrap_argv(cwd, command, tools), {"PATH": "/usr/bin:/bin"}, "sandboxed, no network"
    elif network_box:
        argv, env, where = network_sandbox_argv(cwd, command, tools), {"PATH": "/usr/bin:/bin"}, "network sandbox"
    elif full_box:
        argv, env, where = full_access_argv(ctx.cfg, command), scrubbed_env(), "full access, keys hidden"
    else:
        argv, env, where = ["/bin/bash", "-c", command], scrubbed_env(), "full access"
    if background:
        from . import jobs
        job = jobs.start(ctx, command, argv, cwd, env, where)
        return (f"Started background job {job.id} ({where}); it runs on while you work. Check it with "
                f"job(action=\"status\", id={job.id}, wait=60), which shows its latest output, and stop it with "
                f"job(action=\"stop\", id={job.id}). Each sandboxed command has its own network, so a server started "
                "here can't be reached from a later run_shell call: start a server and its client in one command.")
    text, code, timed_out, held_open = _run(argv, cwd, env, timeout, ctx.cfg.shell_output_chars)
    status = f"exit code {code}"
    if timed_out:
        status += (f" (killed after {timeout}s timeout; pass a larger timeout, up to {MAX_SHELL_TIMEOUT}, or "
                   "background=true for long commands)")
    if held_open:
        status += (" [a detached background process started by this command is probably still running; output "
                   "after this point was not captured]")
    if sandboxed:
        status += " [sandboxed: no network, only the workspace is visible]"
    elif network_box:
        status += " [auto mode, network sandbox: internet on, only the workspace is visible]"
    elif full_box:
        status += " [auto mode, full access: keys and saved logins hidden, harness and logs read-only]"
    return f"{status}\n{text}" if text else status


SHELL_TOOL = Tool(
    "run_shell", "Run a bash command in the workspace folder (default timeout 60 seconds, SHELL_TIMEOUT; set timeout "
    f"up to {MAX_SHELL_TIMEOUT} for long builds or test suites, or background=true to start it and check on it later "
    "with the job tool; output is truncated). By default it runs immediately inside an isolated sandbox: NO network, "
    "and only the workspace is visible (writable). python3 there has pytest; node and npm are installed. "
    "Set sandbox=false only when the command truly needs the network (e.g. pip install, git clone, curl) or files "
    "outside the workspace; the user must approve those and may refuse.",
    {"type": "object", "properties": {
        "command": {"type": "string", "description": "The exact bash command"},
        "sandbox": {"type": "boolean", "description": "Default true. false = the command needs the network. In ask "
                    "mode the user approves it (it runs with full access); in auto mode it runs without asking in "
                    "a network sandbox (internet on, only the workspace visible) unless it looks dangerous, which "
                    "is blocked"},
        "full_access": {"type": "boolean", "description": "Only when the command needs files outside the workspace: "
                        "runs with network and full access. The user is asked, except in auto mode with "
                        "AUTO_FULL_ACCESS=allow (then keys and saved logins are hidden and the harness and logs "
                        "read-only). Commands that download scripts or programs always ask in auto mode"},
        "timeout": {"type": "integer", "description": f"Seconds before the command is killed (default 60, max "
                    f"{MAX_SHELL_TIMEOUT})"},
        "background": {"type": "boolean", "description": "Start the command and return at once with a job id (for "
                       "long builds, test suites, watchers); see the job tool"}},
     "required": ["command"]}, run_shell, extra_time=requested_seconds)
