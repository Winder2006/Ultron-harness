"""Requirement 1: path escapes on read_file/write_file are rejected (../, absolute, symlink to outside).
Plus: edit_file and diff approval."""
import os

import pytest


@pytest.fixture
def outside(tmp_path):
    secret = tmp_path / "outside" / "secret.txt"
    secret.parent.mkdir()
    secret.write_text("TOP SECRET\n")
    return secret


ESCAPES = ["../outside/secret.txt", "../../etc/passwd", "a/../../outside/secret.txt", "/etc/passwd",
           "~/.bashrc", "~", "..", "..\\outside\\secret.txt", "", "   "]


@pytest.mark.parametrize("path", ESCAPES)
def test_read_rejects_escapes(call, path):
    out, ok = call("read_file", path=path)
    assert not ok and out.startswith("Error:")
    assert "TOP SECRET" not in out


@pytest.mark.parametrize("path", ESCAPES)
def test_write_rejects_escapes(call, approver, path, outside):
    approver.default = True
    out, ok = call("write_file", path=path, content="pwned")
    assert not ok and out.startswith("Error:")
    assert outside.read_text() == "TOP SECRET\n"
    assert approver.calls == []  # rejected before anything is shown or written


def test_symlinked_directory_to_outside(call, approver, workspace, outside):
    os.symlink(outside.parent, workspace / "link")
    approver.default = True
    out, ok = call("read_file", path="link/secret.txt")
    assert not ok and "symlink" in out and "TOP SECRET" not in out
    out, ok = call("write_file", path="link/secret.txt", content="pwned")
    assert not ok and "symlink" in out
    assert outside.read_text() == "TOP SECRET\n"


def test_symlinked_file_to_outside(call, approver, workspace, outside):
    os.symlink(outside, workspace / "innocent.txt")
    approver.default = True
    out, ok = call("read_file", path="innocent.txt")
    assert not ok and "symlink" in out and "TOP SECRET" not in out
    out, ok = call("write_file", path="innocent.txt", content="pwned")
    assert not ok
    out, ok = call("edit_file", path="innocent.txt", old_text="TOP", new_text="X")
    assert not ok
    assert outside.read_text() == "TOP SECRET\n"


def test_symlink_deeper_in_path(call, workspace, outside):
    (workspace / "a").mkdir()
    os.symlink(outside.parent, workspace / "a" / "b")
    out, ok = call("read_file", path="a/b/secret.txt")
    assert not ok and "symlink" in out


def test_hardlink_to_outside_is_refused_and_not_truncated(call, approver, workspace, outside):
    os.link(outside, workspace / "hard.txt")
    approver.default = True
    out, ok = call("read_file", path="hard.txt")
    assert not ok and "hard links" in out
    out, ok = call("write_file", path="hard.txt", content="pwned")
    assert not ok
    assert outside.read_text() == "TOP SECRET\n"


def test_normal_write_read_roundtrip(call, approver, workspace):
    approver.default = True
    out, ok = call("write_file", path="notes/deep/file.md", content="hello\n")
    assert ok and "Created notes/deep/file.md" in out
    assert (workspace / "notes" / "deep" / "file.md").read_text() == "hello\n"
    out, ok = call("read_file", path="notes/deep/file.md")
    assert ok and out == "hello\n"
    out, ok = call("list_files", path="notes")
    assert ok and "deep" in out


def test_write_shows_diff_and_rejection_leaves_file(call, approver, workspace):
    (workspace / "a.txt").write_text("one\ntwo\n")
    call("read_file", path="a.txt")                       # replacing an existing file needs a read first
    approver.answers = [False]
    out, ok = call("write_file", path="a.txt", content="one\nTWO\n")
    assert ok and "REJECTED" in out
    assert (workspace / "a.txt").read_text() == "one\ntwo\n"
    shown = approver.calls[0]
    assert shown.kind == "file_write" and shown.where == "a.txt"
    assert "-two" in shown.text and "+TWO" in shown.text


def test_identical_write_needs_no_approval(call, approver, workspace):
    (workspace / "a.txt").write_text("same\n")
    out, ok = call("write_file", path="a.txt", content="same\n")
    assert ok and "No change" in out and approver.calls == []


def test_edit_file_flows(call, approver, workspace):
    (workspace / "code.py").write_text("x = 1\ny = 2\nx = 1\n")
    out, ok = call("edit_file", path="code.py", old_text="nope", new_text="z")
    assert not ok and "not found" in out
    out, ok = call("edit_file", path="code.py", old_text="x = 1", new_text="x = 9")
    assert not ok and "2 times" in out
    approver.answers = [True]
    out, ok = call("edit_file", path="code.py", old_text="y = 2", new_text="y = 3")
    assert ok and "Updated" in out
    assert (workspace / "code.py").read_text() == "x = 1\ny = 3\nx = 1\n"
    approver.answers = [True]
    out, ok = call("edit_file", path="code.py", old_text="x = 1", new_text="x = 0", replace_all=True)
    assert ok and (workspace / "code.py").read_text() == "x = 0\ny = 3\nx = 0\n"


def test_edit_refuses_binary(call, workspace):
    (workspace / "blob.bin").write_bytes(b"\x00\x01\x02abc")
    out, ok = call("edit_file", path="blob.bin", old_text="abc", new_text="x")
    assert not ok and "binary" in out


def test_write_warns_after_web_content(call, approver, ctx):
    ctx.web_content_this_turn = True
    approver.answers = [False]
    call("write_file", path="x.txt", content="hi")
    assert any("Proposed after reading web content" in w for w in approver.calls[0].warnings)


def test_default_applies_without_asking_but_shows_diff(call, approver, cfg, ctx, shown, workspace):
    cfg.approve_file_writes = False
    ctx.web_content_this_turn = True
    out, ok = call("write_file", path="auto.txt", content="hi\n")
    assert ok and (workspace / "auto.txt").read_text() == "hi\n" and approver.calls == []
    [(kind, where, diff, warnings)] = shown
    assert kind == "file_write" and where == "auto.txt" and "+hi" in diff
    assert any("Proposed after reading web content" in w for w in warnings)


def test_default_config_does_not_ask_for_writes_or_scripts(tmp_path, workspace):
    from agent_harness.config import Config

    c = Config(base_url="https://x.test/v1", api_key="k", model="m", brave_api_key="", workspace=workspace,
               log_dir=tmp_path)
    assert c.approve_file_writes is False and c.approve_page_scripts is False
