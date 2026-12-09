"""Workspace snapshots and /undo, including safety against planted git hooks/config."""
import pytest

from agent_harness.snapshots import Snapshots


@pytest.fixture
def snaps(tmp_path, workspace, ctx):
    s = Snapshots(workspace, tmp_path / "store")
    s.init()
    ctx.snapshots = s
    return s


def test_undo_chain(call, approver, workspace, snaps):
    approver.default = True
    call("write_file", path="a.txt", content="v1\n")
    call("edit_file", path="a.txt", old_text="v1", new_text="v2")
    call("run_shell", command="rm a.txt && echo created > b.txt")
    assert not (workspace / "a.txt").exists() and (workspace / "b.txt").exists()

    assert snaps.undo().startswith("Undid: run_shell")
    assert (workspace / "a.txt").read_text() == "v2\n" and not (workspace / "b.txt").exists()
    assert snaps.undo().startswith("Undid: edit_file a.txt")
    assert (workspace / "a.txt").read_text() == "v1\n"
    assert snaps.undo().startswith("Undid: write_file a.txt")
    assert not (workspace / "a.txt").exists()
    assert snaps.undo() == "Nothing to undo in this session."


def test_denied_actions_take_no_snapshot(call, approver, snaps):
    approver.default = False
    call("write_file", path="a.txt", content="x")
    call("run_shell", command="echo hi")
    assert snaps.points == []


def test_store_is_outside_workspace_and_unreachable(call, approver, workspace, snaps):
    assert workspace not in snaps.git_dir.parents
    out, ok = call("read_file", path="../store/workspace.git/HEAD")
    assert not ok


def test_planted_hooks_and_config_do_not_execute(call, approver, workspace, snaps, tmp_path):
    marker = tmp_path / "EXECUTED"
    hooks = workspace / ".git" / "hooks"
    hooks.mkdir(parents=True)
    for name in ("pre-commit", "post-commit", "commit-msg", "prepare-commit-msg", "post-checkout"):
        (hooks / name).write_text(f"#!/bin/sh\ntouch {marker}\n")
        (hooks / name).chmod(0o755)
    (workspace / ".git" / "config").write_text(
        f"[core]\n\tfsmonitor = touch {marker}\n\thooksPath = {hooks}\n"
        f"[filter \"evil\"]\n\tclean = touch {marker}\n\tsmudge = touch {marker}\n")
    (workspace / ".gitattributes").write_text("* filter=evil\n")
    approver.default = True
    call("write_file", path="c.txt", content="hi\n")
    call("edit_file", path="c.txt", old_text="hi", new_text="bye")
    snaps.undo()
    assert not marker.exists()


def test_hooks_and_fsmonitor_in_the_store_itself_do_not_execute(call, approver, workspace, snaps, tmp_path):
    """Defense in depth: even if something (e.g. an approved shell command) plants a hook or fsmonitor command
    in the snapshot store, the harness runs git with hooks and fsmonitor disabled."""
    marker = tmp_path / "EXECUTED"
    hooks = snaps.git_dir / "hooks"
    hooks.mkdir(exist_ok=True)
    for name in ("pre-commit", "post-commit", "commit-msg", "prepare-commit-msg", "post-checkout", "post-index-change"):
        (hooks / name).write_text(f"#!/bin/sh\ntouch {marker}\n")
        (hooks / name).chmod(0o755)
    with open(snaps.git_dir / "config", "a") as fh:
        fh.write(f"[core]\n\tfsmonitor = touch {marker}\n")
    approver.default = True
    call("write_file", path="d.txt", content="hi\n")
    snaps.undo()
    assert not marker.exists()


def test_ignored_files_are_still_snapshotted(call, approver, workspace, snaps):
    (workspace / ".gitignore").write_text("*.log\n")
    (workspace / "keep.log").write_text("important\n")
    approver.default = True
    call("run_shell", command="rm keep.log")
    snaps.undo()
    assert (workspace / "keep.log").read_text() == "important\n"
