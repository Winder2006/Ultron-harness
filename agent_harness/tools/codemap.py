"""code_map: a compact map of the code in the workspace, and a symbol finder.

map:  files with their classes, functions and methods (definition lines with line numbers), ranked by how often each
      file's symbols are used in OTHER files, so the code everything depends on comes first. This is Aider's repo-map
      idea without tree-sitter: Python is parsed with ast, other languages with definition-line patterns.
find: where a symbol is defined (file:line, signature) and where it is used (file:line, the line).

Read-only and confined like the file tools: the walk never follows symlinks, and files with several hard links are
skipped. Bounded: at most MAX_FILES files of at most MAX_FILE_BYTES each.
"""
from __future__ import annotations

import ast
import difflib
import os
import re
import stat
from collections import Counter
from dataclasses import dataclass

from ..coding import _SKIP_DIRS
from .base import Tool, ToolContext, ToolError
from .files import open_dir_chain, split_relative

MAX_FILES = 3000
MAX_FILE_BYTES = 400_000
MAX_TOTAL_BYTES = 40_000_000
DEFAULT_CHARS, MAX_CHARS = 6000, 30_000

LANGS = {".py": "python", ".js": "js", ".mjs": "js", ".cjs": "js", ".jsx": "js", ".ts": "js", ".tsx": "js",
         ".go": "go", ".rs": "rust", ".rb": "ruby", ".java": "c-like", ".kt": "c-like", ".cs": "c-like",
         ".scala": "c-like", ".swift": "c-like", ".php": "c-like", ".c": "c", ".h": "c", ".cc": "c", ".cpp": "c",
         ".hpp": "c"}
_KEYWORDS = {"if", "for", "while", "switch", "catch", "function", "return", "else", "do", "try", "with", "new",
             "typeof", "await", "yield", "super", "constructor"}
_ID = r"[A-Za-z_$][\w$]*"
PATTERNS: dict[str, list[tuple[re.Pattern, str]]] = {
    "js": [
        (re.compile(rf"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s*({_ID})\s*\("), "function"),
        (re.compile(rf"^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+({_ID})"), "class"),
        (re.compile(rf"^\s*(?:export\s+)?(?:const|let|var)\s+({_ID})\s*(?::[^=]+)?=\s*(?:async\s+)?"
                    rf"(?:function\b|\([^)]*\)\s*(?::[^=]+)?=>|{_ID}\s*=>)"), "function"),
        (re.compile(rf"^\s*(?:export\s+)?(?:interface|type|enum)\s+({_ID})"), "type"),
        (re.compile(rf"^\s+(?:(?:public|private|protected|static|async|get|set|override|readonly)\s+)*({_ID})\s*"
                    r"\([^)]*\)\s*(?::\s*[^{]+)?\{\s*$"), "method"),
    ],
    "go": [(re.compile(r"^func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)\s*[\[(]"), "func"),
           (re.compile(r"^type\s+([A-Za-z_]\w*)\s+(?:struct|interface)\b"), "type")],
    "rust": [(re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_]\w*)"), "fn"),
             (re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait)\s+([A-Za-z_]\w*)"), "type")],
    "ruby": [(re.compile(r"^\s*def\s+(?:self\.)?([A-Za-z_]\w*[?!=]?)"), "def"),
             (re.compile(r"^\s*(?:class|module)\s+([A-Z]\w*)"), "class")],
    "c-like": [(re.compile(r"^\s*(?:(?:public|private|protected|internal|abstract|final|static|sealed|open|data|"
                           r"partial)\s+)*(?:class|interface|enum|struct|record|object|trait)\s+([A-Za-z_]\w*)"),
                "class"),
               (re.compile(r"^\s+(?:(?:public|private|protected|internal|static|final|override|async|virtual|"
                           r"abstract|suspend)\s+)+(?:fun\s+|func\s+|function\s+)?(?:[\w<>\[\],.?]+\s+)?"
                           r"([A-Za-z_]\w*)\s*\("), "method"),
               (re.compile(r"^\s*(?:fun|func|function)\s+([A-Za-z_]\w*)\s*[(<]"), "function")],
    "c": [(re.compile(r"^(?:static\s+|inline\s+|extern\s+)*[A-Za-z_][\w\s\*&:<>,]*?\b([A-Za-z_]\w*)\s*\([^;]*$"),
           "function"),
          (re.compile(r"^\s*(?:typedef\s+)?(?:struct|class|enum|union)\s+([A-Za-z_]\w*)\s*\{?\s*$"), "type")],
}


@dataclass
class Sym:
    name: str
    kind: str
    line: int
    sig: str
    member: bool
    file: str


def _sig(lines: list[str], lineno: int, until: str = ":") -> str:
    """The definition line (joined with following lines while a Python signature is still open), trimmed."""
    text = lines[lineno - 1].strip()
    n = lineno
    while until and not text.rstrip().endswith(until) and n < min(len(lines), lineno + 6) and text.count("(") > \
            text.count(")"):
        text += " " + lines[n].strip()
        n += 1
    text = re.sub(r"\s+", " ", text)
    return text if len(text) <= 160 else text[:157] + "..."


def _python_symbols(rel: str, text: str, lines: list[str]) -> list[Sym] | None:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    out: list[Sym] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(Sym(node.name, "def", node.lineno, _sig(lines, node.lineno), False, rel))
        elif isinstance(node, ast.ClassDef):
            out.append(Sym(node.name, "class", node.lineno, _sig(lines, node.lineno), False, rel))
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.append(Sym(item.name, "method", item.lineno, _sig(lines, item.lineno), True, rel))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id.isupper() and len(t.id) > 1:
                    out.append(Sym(t.id, "const", node.lineno, _sig(lines, node.lineno, ""), False, rel))
    return out


def _pattern_symbols(rel: str, lang: str, lines: list[str]) -> list[Sym]:
    out: list[Sym] = []
    for i, line in enumerate(lines, 1):
        if len(line) > 400:
            continue
        for pattern, kind in PATTERNS.get(lang, ()):
            m = pattern.match(line)
            if m and m.group(1) not in _KEYWORDS:
                member = kind == "method" or (kind in ("def", "fn", "func") and line[:1] in (" ", "\t"))
                out.append(Sym(m.group(1), kind, i, _sig(lines, i, ""), member, rel))
                break
    return out


def _read(dirpath_fd: int, name: str) -> str | None:
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dirpath_fd)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > MAX_FILE_BYTES:
            return None
        data = os.read(fd, MAX_FILE_BYTES + 1)
    finally:
        os.close(fd)
    if b"\x00" in data[:4096]:
        return None
    return data.decode("utf-8", errors="replace")


def scan(ctx: ToolContext, path: str = "") -> tuple[dict[str, str], str]:
    """{workspace-relative path: text} for the code files under `path` (a folder or one file), and a note if the scan
    hit a limit."""
    parts = split_relative(path) if path and path.strip() not in (".", "./") else []
    workspace = str(ctx.cfg.workspace)
    files: dict[str, str] = {}
    note = ""
    total = 0
    # A single file?
    if parts:
        dfd = open_dir_chain(workspace, parts[:-1], create=False)  # refuses symlinked folders
        try:
            st = os.stat(parts[-1], dir_fd=dfd, follow_symlinks=False)
            if stat.S_ISLNK(st.st_mode):
                raise ToolError(f"{path} is a symlink; refusing to follow it")
            if stat.S_ISREG(st.st_mode):
                text = _read(dfd, parts[-1])
                if text is None:
                    raise ToolError(f"{path}: not a readable text file (or larger than {MAX_FILE_BYTES} bytes)")
                return {"/".join(parts): text}, ""
            if not stat.S_ISDIR(st.st_mode):
                raise ToolError(f"{path} is not a file or folder")
        except FileNotFoundError:
            raise ToolError(f"{path} does not exist")
        finally:
            os.close(dfd)
    # fwalk opens every folder relative to its parent's descriptor and skips symlinked folders (checked against the
    # opened folder, so a symlink swapped in mid-walk by a background job is refused too); files open O_NOFOLLOW.
    top = open_dir_chain(workspace, parts, create=False)  # refuses a symlink anywhere in the folder path
    try:
        for dirpath, dirnames, filenames, dfd in os.fwalk(".", dir_fd=top, follow_symlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
            sub = [p for p in dirpath.split("/") if p not in ("", ".")]
            for name in sorted(filenames):
                if os.path.splitext(name)[1].lower() not in LANGS or name.endswith((".min.js", ".bundle.js")):
                    continue
                if len(files) >= MAX_FILES or total >= MAX_TOTAL_BYTES:
                    note = f"(stopped after {len(files)} files; give path to map one folder)"
                    break
                text = _read(dfd, name)
                if text is None:
                    continue
                files["/".join([*parts, *sub, name])] = text
                total += len(text)
            if note:
                break
    finally:
        os.close(top)
    return files, note


def symbols_of(files: dict[str, str]) -> dict[str, list[Sym]]:
    out: dict[str, list[Sym]] = {}
    for rel, text in files.items():
        lines = text.splitlines()
        lang = LANGS[os.path.splitext(rel)[1].lower()]
        if lang != "python":
            out[rel] = _pattern_symbols(rel, lang, lines)
            continue
        syms = _python_symbols(rel, text, lines)
        if syms is None:  # unparseable Python: fall back to the def/class lines
            syms = [Sym(m.group(2), m.group(1), i, _sig(lines, i), line[:1] in " \t", rel)
                    for i, line in enumerate(lines, 1)
                    for m in [re.match(r"^\s*(?:async\s+)?(def|class)\s+([A-Za-z_]\w*)", line)] if m]
        out[rel] = syms
    return out


def _is_test(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return bool(re.match(r"(?:test_|.*_test\.|.*\.(?:test|spec)\.)", name)) or "/tests/" in f"/{rel}"


def rank(files: dict[str, str], syms: dict[str, list[Sym]], focus: str = "") -> tuple[list[str], dict[tuple, int]]:
    """Files ordered by how much other files use their symbols (plus `focus`), and each symbol's use count."""
    counts = {rel: Counter(re.findall(r"[A-Za-z_$][\w$]*", text)) for rel, text in files.items()}
    total = Counter()
    for c in counts.values():
        total.update(c)
    uses: dict[tuple, int] = {}
    score: dict[str, float] = {}
    for rel, items in syms.items():
        s = 0.0
        for sym in items:
            if len(sym.name) < 3 or (sym.name.startswith("__") and sym.name.endswith("__")):
                uses[(rel, sym.line)] = 0
                continue
            elsewhere = total[sym.name] - counts[rel][sym.name]
            uses[(rel, sym.line)] = elsewhere
            s += elsewhere * (0.5 if sym.member else 1.0)
        s += min(len(items), 10) * 0.1
        if _is_test(rel):
            s *= 0.3
        if focus and (focus in rel or counts[rel][focus] or any(sym.name == focus for sym in items)):
            s += 1000
        score[rel] = s
    return sorted(files, key=lambda r: (-score.get(r, 0), r)), uses


def _block(rel: str, text: str, items: list[Sym], uses: dict, compact: bool) -> str:
    """One file's entry. compact: only what other code uses, plus public classes and functions."""
    block = [f"{rel} ({text.count(chr(10)) + 1} lines)"]
    hidden = 0
    for sym in items:
        n = uses.get((sym.file, sym.line), 0)
        if compact and not n and (sym.name.startswith("_") or sym.member or sym.kind == "const"):
            hidden += 1
            continue
        block.append(f"  {sym.line:>5}  {'  ' if sym.member else ''}{sym.sig}" + (f"  ({n})" if n else ""))
    cap = 25 if compact else 60
    out = "\n".join(block[:cap + 1])
    more = hidden + max(0, len(block) - 1 - cap)
    return out + (f"\n  ... {more} more definitions (path={rel} shows them all)" if more else "")


def render_map(files, syms, order, uses, limit: int, note: str) -> str:
    langs = Counter(LANGS[os.path.splitext(r)[1].lower()] for r in files)
    head = (f"Code map: {len(files)} files ({', '.join(f'{k} {v}' for k, v in langs.most_common())}), ranked by "
            "how often other files use their symbols. Lines: line number, definition; (n) = times other files use it. "
            "code_map action=find symbol=NAME shows where something is defined and used.")
    out = [head + (f" {note}" if note else ""), ""]
    size = sum(len(x) + 1 for x in out)
    full = sum(len(_block(r, files[r], syms.get(r, []), uses, False)) + 1 for r in order)
    compact = size + full > limit and len(order) > 1  # doesn't all fit: show more files, fewer details each
    shown = 0
    for rel in order:
        text = _block(rel, files[rel], syms.get(rel, []), uses, compact)
        if size + len(text) + 1 > limit:
            if shown == 0:
                text = text[:limit - size - 40] + "\n  ... [cut]"
                out.append(text)
                shown += 1
            break
        out.append(text)
        size += len(text) + 1
        shown += 1
    rest = order[shown:]
    if rest:
        names, used = [], size
        for r in rest:
            if used + len(r) + 2 > limit + 1500:
                break
            names.append(r)
            used += len(r) + 2
        out.append(f"\n... {len(rest)} more files (lower ranked): {', '.join(names)}"
                   + (" ..." if len(names) < len(rest) else "") + ". Use path= to map one folder.")
    return "\n".join(out)


def find_symbol(files, syms, name: str, limit: int) -> str:
    defs = [s for items in syms.values() for s in items if s.name == name]
    pattern = re.compile(rf"(?<![\w$]){re.escape(name)}(?![\w$])")
    def_lines = {(s.file, s.line) for s in defs}
    refs, total = [], 0
    for rel, text in files.items():
        for i, line in enumerate(text.splitlines(), 1):
            if (rel, i) in def_lines or not pattern.search(line):
                continue
            total += 1
            if len(refs) < 60:
                refs.append(f"  {rel}:{i}: {line.strip()[:160]}")
    if not defs and not total:
        names = sorted({s.name for items in syms.values() for s in items})
        close = difflib.get_close_matches(name, names, n=8, cutoff=0.6)
        return (f"No definition or use of {name!r} in {len(files)} code files."
                + (f" Similar names: {', '.join(close)}." if close else ""))
    out = [f"{name}: {len(defs)} definition(s), {total} other line(s) that use it."]
    if defs:
        out.append("Defined:")
        out += [f"  {s.file}:{s.line}  {s.sig}" for s in defs[:20]]
    if refs:
        out.append("Used:")
        out += refs
        if total > len(refs):
            out.append(f"  ... {total - len(refs)} more (grep for the rest)")
    text = "\n".join(out)
    return text if len(text) <= limit else text[:limit] + "\n... [cut]"


def code_map(args: dict, ctx: ToolContext) -> str:
    action = (args.get("action") or "map").lower()
    limit = max(1000, min(int(args.get("max_chars") or DEFAULT_CHARS), MAX_CHARS))
    files, note = scan(ctx, args.get("path") or "")
    if not files:
        return "No code files found there (Python, JS/TS, Go, Rust, Ruby, Java/Kotlin/C#/Swift/PHP, C/C++)."
    syms = symbols_of(files)
    if action == "find":
        name = (args.get("symbol") or "").strip()
        if not re.fullmatch(r"[A-Za-z_$][\w$]*[?!=]?", name):
            raise ToolError("find needs symbol: one identifier, e.g. symbol=parse_config")
        return find_symbol(files, syms, name, max(limit, 8000))
    if action != "map":
        raise ToolError("action must be map (default) or find")
    order, uses = rank(files, syms, (args.get("focus") or "").strip())
    return render_map(files, syms, order, uses, limit, note)


CODE_MAP_TOOL = Tool(
    "code_map", "Understand a codebase fast. action=map (default): the code files with their classes, functions and "
    "methods (line numbers and signatures), most-used code first; path= limits it to a folder or one file, focus= "
    "(a file or symbol) puts what relates to it first. action=find symbol=NAME: where NAME is defined and every line "
    "that uses it (callers, imports). Start here before reading files one by one.",
    {"type": "object", "properties": {
        "action": {"type": "string", "description": "map (default) or find"},
        "path": {"type": "string", "description": "Folder or file to map, relative to the workspace (default: all)"},
        "symbol": {"type": "string", "description": "find: the identifier to look up"},
        "focus": {"type": "string", "description": "map: a file name or symbol to rank first"},
        "max_chars": {"type": "integer", "description": f"Size of the map (default {DEFAULT_CHARS}, max {MAX_CHARS})"}},
     "required": []}, code_map)
