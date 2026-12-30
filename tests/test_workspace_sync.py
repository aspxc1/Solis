from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from fakes import InMemoryFakeSandbox
from solis.runtime.paths import UnsafePathError
from solis.runtime.workspace_sync import (
    LiveHostSyncer,
    SyncSummary,
    collect_workspace_files,
    sync_single_file,
)
from solis.types import ToolCall, ToolResult


def _try_symlink(link_path: Path, target: Path, *, target_is_directory: bool = False) -> bool:
    try:
        os.symlink(target, link_path, target_is_directory=target_is_directory)
    except OSError:
        return False
    return True


def test_collect_workspace_files_filters_forbidden_and_symlinks(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    (workspace / "src").mkdir(parents=True)
    (workspace / "app.py").write_bytes(b"print('hi')\n")
    (workspace / "src" / "util.py").write_bytes(b"x = 1\n")

    for skip_dir in (".git", ".venv", "__pycache__", ".idea", ".vscode", "node_modules"):
        d = workspace / skip_dir
        d.mkdir()
        (d / "skip.txt").write_bytes(b"nope")

    (workspace / ".env").write_bytes(b"SECRET=1")
    (workspace / ".env.local").write_bytes(b"SECRET=2")

    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"secret")
    created_symlink = _try_symlink(workspace / "link.txt", outside)

    collected = collect_workspace_files(workspace)
    assert collected == {
        "app.py": b"print('hi')\n",
        "src/util.py": b"x = 1\n",
    }
    if created_symlink:
        assert "link.txt" not in collected


def test_collect_workspace_files_respects_gitignore(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    (repo / ".gitignore").write_text("dist/\n*.log\n", encoding="utf-8")
    (repo / "tracked.py").write_text("x = 1\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "tracked.py", ".env"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    (repo / "new.py").write_text("y = 2\n", encoding="utf-8")
    (repo / "dist").mkdir()
    (repo / "dist" / "bundle.js").write_text("big\n", encoding="utf-8")
    (repo / "ignored.log").write_text("log\n", encoding="utf-8")

    collected = collect_workspace_files(repo)
    assert sorted(collected.keys()) == [".gitignore", "new.py", "tracked.py"]


def test_collect_workspace_files_enforces_size_caps(tmp_path: Path) -> None:
    big_ws = tmp_path / "big"
    big_ws.mkdir()
    (big_ws / "a.txt").write_bytes(b"12345")
    (big_ws / "b.txt").write_bytes(b"67890")
    with pytest.raises(ValueError, match="files"):
        collect_workspace_files(big_ws, max_files=1)
    with pytest.raises(ValueError, match="MB"):
        collect_workspace_files(big_ws, max_bytes=8)


def test_live_host_syncer_diff_export_skips_unchanged_and_blocks_unsafe(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "keep.py").write_bytes(b"same\n")
    (workspace / "edit.py").write_bytes(b"old\n")
    (workspace / "remove.py").write_bytes(b"bye\n")

    before = collect_workspace_files(workspace)
    syncer = LiveHostSyncer(workspace, before, check_hook=None)
    cmd_call = ToolCall(id="c1", name="run_command", arguments={"command": "echo hi"})
    ok_res = ToolResult(tool_call_id="c1", tool_name="run_command", output="exit_code: 0")

    with InMemoryFakeSandbox(initial_files=before) as sb:
        # 1. Non-mutating command skips export_files entirely.
        syncer.post_tool_hook(cmd_call, ok_res, sb)
        assert sb.export_calls == []

        # 2. Mutating command fetches only changed non-cache files.
        sb.write_file("edit.py", "new\n")
        sb.write_file("nested/add.py", "added\n")
        sb.write_file("__pycache__/mod.pyc", "cache")
        sb.delete_file("remove.py")
        syncer.post_tool_hook(cmd_call, ok_res, sb)
        assert sb.export_calls == [["edit.py", "nested/add.py"]]
        assert (workspace / "edit.py").read_bytes() == b"new\n"
        assert (workspace / "nested" / "add.py").read_bytes() == b"added\n"
        assert not (workspace / "remove.py").exists()
        assert not (workspace / "__pycache__").exists()
        assert syncer.notes["c1"] == "synced +1 ~1 -1"

        # 3. Delete-only command skips export_files entirely.
        sb.export_calls.clear()
        sb.delete_file("nested/add.py")
        syncer.post_tool_hook(cmd_call, ok_res, sb)
        assert sb.export_calls == []
        assert not (workspace / "nested" / "add.py").exists()

        # 4. Unsafe path blocks entire batch BEFORE export_files and without partial writes.
        outside = tmp_path / "outside.txt"
        outside.write_bytes(b"orig")
        unsafe_paths = [".git/config", ".env", ".env.prod"]
        if _try_symlink(workspace / "sym.py", outside):
            unsafe_paths.append("sym.py")
        for bad_path in unsafe_paths:
            sb.export_calls.clear()
            sb.write_file("edit.py", "blocked\n")
            sb.write_file(bad_path, "bad")
            blocked_res = syncer.post_tool_hook(cmd_call, ok_res, sb)
            assert "host sync blocked" in blocked_res.output
            assert syncer.has_blocked_sync is True
            assert sb.export_calls == []
            assert (workspace / "edit.py").read_bytes() == b"new\n"
            sb.delete_file(bad_path)

        syncer.finalize(sb)
        assert syncer.has_blocked_sync is False
        assert (workspace / "edit.py").read_bytes() == b"blocked\n"


def test_in_workspace_symlinks_collected_and_resolved_on_single_file_sync(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "repo"
    (workspace / "docs").mkdir(parents=True)
    target = workspace / "docs" / "README.md"
    target.write_text("hello\n", encoding="utf-8")
    (workspace / ".env").write_text("SECRET=1\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside\n", encoding="utf-8")

    link = workspace / "README.md"
    if not _try_symlink(link, target):
        pytest.skip("os.symlink not permitted in this Windows environment")

    _try_symlink(workspace / "escape.txt", outside)
    _try_symlink(workspace / "env_link", workspace / ".env")
    _try_symlink(workspace / "dangling.txt", workspace / "missing.txt")

    symlinks: dict[str, str] = {}
    synced_files = collect_workspace_files(workspace, symlinks_out=symlinks)
    assert symlinks == {"README.md": "docs/README.md"}

    delta = sync_single_file(workspace, synced_files, "README.md", b"updated\n")
    assert delta == SyncSummary(added=[], modified=["docs/README.md"], deleted=[])
    assert target.read_bytes() == b"updated\n"
    assert link.is_symlink()
    assert synced_files["docs/README.md"] == b"updated\n"
    assert "README.md" not in synced_files

    with pytest.raises(UnsafePathError):
        sync_single_file(workspace, synced_files, "escape.txt", b"bad")
    with pytest.raises(UnsafePathError):
        sync_single_file(workspace, synced_files, "env_link", b"bad")
