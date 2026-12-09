"""grep and find: workspace-only, never follow symlinks out, sensible errors."""
import os

import pytest

from agent_harness.tools import search


@pytest.fixture
def tree(workspace, tmp_path):
    (workspace / "src").mkdir()
    (workspace / "src" / "app.py").write_text("def main():\n    return 'Hello'\n# TODO fix\n")
    (workspace / "src" / "util.py").write_text("def helper():\n    pass\n")
    (workspace / "docs").mkdir()
    (workspace / "docs" / "notes.md").write_text("hello world\nTODO: write docs\n")
    (workspace / ".git").mkdir()
    (workspace / ".git" / "config").write_text("TODO inside git dir\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text("TODO secret outside workspace\n")
    os.symlink(outside, workspace / "link-out")
    return workspace


@pytest.mark.parametrize("use_rg", [True, False])
def test_grep_finds_matches_inside_only(call, tree, monkeypatch, use_rg):
    if not use_rg:
        monkeypatch.setattr(search.shutil, "which", lambda name: None)  # force the Python fallback
    out, ok = call("grep", pattern="TODO")
    assert ok
    assert "src/app.py:3:# TODO fix" in out and "docs/notes.md:2:TODO: write docs" in out
    assert "secret" not in out and ".git" not in out


@pytest.mark.parametrize("use_rg", [True, False])
def test_grep_options(call, tree, monkeypatch, use_rg):
    if not use_rg:
        monkeypatch.setattr(search.shutil, "which", lambda name: None)
    out, _ = call("grep", pattern="hello", ignore_case=True, glob="*.md")
    assert "docs/notes.md:1:hello world" in out and "app.py" not in out
    out, _ = call("grep", pattern="def ", path="src", max_results=1)
    assert out.count("src/") == 1 and "more matches not shown" in out
    out, _ = call("grep", pattern="nothing-matches-this")
    assert out == "No matches."


def test_grep_rejects_bad_paths_and_regex(call, tree):
    for path in ("../outside", "/etc", "link-out", "link-out/secret.py", "missing"):
        out, ok = call("grep", pattern="TODO", path=path)
        assert not ok, path
    out, ok = call("grep", pattern="([unclosed")
    assert not ok and "error" in out.lower()


def test_find(call, tree):
    out, ok = call("find", pattern="*.py")
    assert ok and out.splitlines() == ["src/app.py", "src/util.py"]
    out, _ = call("find", type="dir")
    assert "src/" in out and "docs/" in out and ".git" not in out and "secret" not in out
    out, _ = call("find", pattern="docs/*.md")
    assert out == "docs/notes.md"
    out, ok = call("find", path="link-out")
    assert not ok


def test_read_file_line_ranges(call, workspace):
    (workspace / "long.txt").write_text("".join(f"line {i}\n" for i in range(1, 101)))
    out, ok = call("read_file", path="long.txt", offset=10, limit=3)
    assert ok and out == "[lines 10-12 of 100]\nline 10\nline 11\nline 12\n"
    out, _ = call("read_file", path="long.txt", offset=99)
    assert out.startswith("[lines 99-100 of 100]")
    out, _ = call("read_file", path="long.txt", offset=500)
    assert "past the end" in out
