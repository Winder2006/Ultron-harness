"""Auto mode's blocklist: shell commands that are refused outright instead of being run without asking.

This is a HEURISTIC over the command text and can be written around (variables, encodings, scripts). It is not the
main protection: in auto mode, commands that need the network run in the network sandbox (bubblewrap with the
network on but only the workspace visible: no keys, harness, saved logins or logs), so a missed pattern still can't
reach your secrets. The list exists to stop obviously destructive or outward-facing actions early, with a clear
reason the model can act on.

script_download() is separate: downloading a script or program (and piping a download into a shell) is not blocked
but always ASKS in auto mode, wherever the command would run.
"""
from __future__ import annotations

import re

_FLAGS_RECURSIVE_OR_FORCE = re.compile(r"(?:^|\s)-(?:[a-zA-Z]*[rRf][a-zA-Z]*)(?=\s|$)|--(?:recursive|force)\b")
# Targets that make a recursive/forced delete broad: the filesystem root, home, the parent folder, the whole current
# folder, everything (*), or absolute paths.
_BROAD_TARGET = re.compile(r"""(?:^|\s)["']?(?:/|/\*|~|~/|~/\*|\$HOME|\$\{HOME\}|\.\.?|\.\./?\*?|\*|\./\*|/[^\s"']*)["']?(?=\s|$)""")

RULES: list[tuple[str, re.Pattern]] = [
    ("needs root (sudo/su). This sandbox has no root access, and auto mode never grants it",
     re.compile(r"(?:^|[;&|(`]\s*|\s)(?:sudo|su|doas|pkexec|runuser)(?:\s|$)")),
    ("formats or overwrites a disk",
     re.compile(r"\b(?:mkfs(?:\.\w+)?|wipefs|fdisk|parted|shred)\b|\bdd\b[^|;&]*\bof=/dev/")),
    ("decodes hidden content and runs it",
     re.compile(r"base64\s+(?:-d|--decode)[^|;&]*\|\s*(?:ba|z)?sh\b|\beval\s+[\"']?\$\(\s*(?:echo|printf)[^)]*base64")),
    ("uploads data off the machine",
     re.compile(r"\bcurl\b[^|;&]*(?:\s-T\s|--upload-file|\s-F\s+\S*=@|--form\s+\S*=@|\s-d\s+@|--data(?:-binary|-raw)?\s+@)|"
                r"\b(?:nc|ncat|netcat|socat|scp|sftp|ftp|telnet)\b|\brsync\b[^|;&]*\S+:\S*")),
    ("publishes code or packages",
     re.compile(r"\bgit\s+push\b|\b(?:npm|pnpm|yarn)\s+publish\b|\btwine\s+upload\b|\bgh\s+(?:pr|release|repo|gist)\s+create\b")),
    ("touches harness files, keys or saved logins",
     re.compile(r"auth\.json|\.ssh/|id_(?:rsa|ed25519|ecdsa)|agent-sandbox/(?:harness|profiles|logs|sessions|backups|"
                r"\.snapshots|tools|SCOPE\.toml|AGENTS\.md|NOTES\.md)|\.\./+(?:harness|profiles)\b|\.pi/")),
    ("changes system settings, services or the firewall",
     re.compile(r"\b(?:systemctl|service|shutdown|reboot|halt|poweroff|init\s+[06]|crontab|iptables|nft|mount|umount|"
                r"modprobe|insmod|sysctl\s+-w|chroot|wsl(?:\.exe)?|cmd\.exe|powershell(?:\.exe)?)\b")),
    ("kills every process", re.compile(r"\bkill\s+(?:-9\s+|-KILL\s+|-s\s+KILL\s+)?-1\b|\bkillall\b|\bpkill\s+-9\b")),
    ("edits shell startup files", re.compile(r">>?\s*~?/?[^\s]*\.(?:bashrc|bash_profile|profile|zshrc)\b")),
    ("is a fork bomb", re.compile(r":\s*\(\s*\)\s*\{[^}]*:\s*\|\s*:")),
    ("changes permissions or ownership recursively on a broad path",
     re.compile(r"\b(?:chmod|chown|chgrp)\b[^|;&]*\s-R\b[^|;&]*\s(?:/|~|\$HOME)(?:\s|$|/\s)")),
]


_PIPE_TO_SHELL = re.compile(
    r"\b(?:curl|wget|fetch)\b[^|;&]*\|\s*(?:sudo\s+)?(?:ba|z|da|k)?sh\b|"
    r"\b(?:curl|wget)\b[^|;&]*\|\s*(?:python3?|perl|ruby|node)\b(?!\s+-m\s+json\.tool)|"
    r"(?:ba|z)?sh\s+<\(\s*(?:curl|wget)|\$\(\s*(?:curl|wget)[^)]*\)\s*$|eval\s+[\"']?\$\(\s*(?:curl|wget)|"
    r"\bsource\s+<\(\s*(?:curl|wget)")
_DOWNLOADER = re.compile(r"\b(?:curl|wget|aria2c|axel)\b|\burlretrieve\b|\burlopen\b|\brequests\.get\b|"
                         r"\bhttpx\.get\b|Invoke-WebRequest|\biwr\b")
_SCRIPT_FILE = re.compile(r"\.(?:sh|bash|zsh|ksh|fish|py|pyw|pl|rb|js|mjs|cjs|ps1|psm1|bat|cmd|vbs|exe|msi|bin|run|"
                          r"appimage|deb|rpm|apk|jar|dmg|pkg|elf)(?=[\s\"'?#&;|)]|$)", re.IGNORECASE)
_RUNS_IT = re.compile(r"\bchmod\s+(?:[ugoa]*\+[rwx]*x|0?[0-7]?[1357][0-7]{2}\b)|(?:^|[;&|]\s*)\./\S|"
                      r"(?:^|[;&|]\s*)(?:ba|z|da|k)?sh\s+(?!-c\b)\S|(?:^|[;&|]\s*)(?:source|\.)\s+\S")


def script_download(command: str) -> str:
    """Why `command` downloads a script or program, or ''. Auto mode asks before running these (a heuristic like
    classify(): it catches the usual forms, not every way of writing one)."""
    text = command.replace("\\\n", " ")
    if _PIPE_TO_SHELL.search(text):
        return "downloads a script and runs it"
    if not _DOWNLOADER.search(text):
        return ""
    if _SCRIPT_FILE.search(text):
        return "downloads a script or program file"
    if _RUNS_IT.search(text):
        return "downloads something and makes it executable or runs it"
    return ""


def _broad_delete(command: str) -> str:
    """rm (or find -delete) that is recursive or forced and aims at something broad."""
    for part in re.split(r"[;&|]|\$\(|`", command):
        words = part.strip()
        if re.match(r"^(?:\w+=\S+\s+)*(?:command\s+|exec\s+|nice\s+|time\s+)?(?:/(?:usr/)?bin/)?rm\b", words):
            args = words.split(None, 1)[1] if len(words.split(None, 1)) > 1 else ""
            if _FLAGS_RECURSIVE_OR_FORCE.search(" " + args) and _BROAD_TARGET.search(" " + args):
                return "deletes recursively or by force on a broad path (/, ~, .., *, the whole folder or an absolute path)"
        if re.search(r"\bfind\s+(?:/|~|\$HOME|\.\.)(?:\s|$)[^;&|]*-delete\b", words):
            return "deletes files across a broad path (find ... -delete)"
    return ""


def classify(command: str) -> str:
    """'' if auto mode may run `command`, otherwise the reason it is blocked."""
    text = command.replace("\\\n", " ")
    why = _broad_delete(text)
    if why:
        return why
    for reason, pattern in RULES:
        if pattern.search(text):
            return reason
    return ""
