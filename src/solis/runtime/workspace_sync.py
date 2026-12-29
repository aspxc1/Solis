from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from solis.runtime.agent_loop import PostToolHook
from solis.runtime.paths import (
    MAX_WORKSPACE_BYTES,
    MAX_WORKSPACE_FILES,
    PROTECTED_WORKSPACE_DIRS,
    UnsafePathError,
    is_env_filename,
    normalize_workspace_path,
    validate_writable_workspace_path,
)
from solis.runtime.sandbox import SandboxProtocol
from solis.types import ToolCall, ToolResult

FORBIDDEN_SYNC_DIRS: frozenset[str] = PROTECTED_WORKSPACE_DIRS
CACHE_SKIP_DIRS: frozenset[str] = frozenset(
    {".venv", "__pycache__", "node_modules", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
)
SEED_SKIP_DIRS: frozenset[str] = FORBIDDEN_SYNC_DIRS | CACHE_SKIP_DIRS
_LIVE_SYNC_SINGLE_FILE_TOOLS: frozenset[str] = frozenset({"write_file", "edit_file"})


@dataclass(frozen=True)
class SyncSummary:
    added: list[str]
    modified: list[str]
    deleted: list[str]

    @property
    def changed_count(self) -> int:
        return len(self.added) + len(self.modified) + len(self.deleted)


def _filter_cache_files(files: dict[str, bytes]) -> dict[str, bytes]:
    return {
        path: data
        for path, data in files.items()
        if not any(part in CACHE_SKIP_DIRS for part in PurePosixPath(path).parts[:-1])
    }


def _require_workspace_dir(root: Path) -> None:
    if root.is_symlink():
        raise UnsafePathError(f"Workspace root must not be a symlink: {root}")
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Workspace directory not found: {root}")


def _list_git_workspace_paths(root: Path) -> list[str] | None:
    if not (root / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
            ],
            capture_output=True,
            check=False,
            timeout=10.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    paths: list[str] = []
    for raw in proc.stdout.split(b"\x00"):
        if not raw:
            continue
        try:
            paths.append(raw.decode("utf-8"))
        except UnicodeDecodeError:
            continue
    return paths


def collect_workspace_files(
    root: Path,
    *,
    max_files: int = MAX_WORKSPACE_FILES,
    max_bytes: int = MAX_WORKSPACE_BYTES,
) -> dict[str, bytes]:
    _require_workspace_dir(root)
    git_paths = _list_git_workspace_paths(root)
    files: dict[str, bytes] = {}
    total_bytes = 0

    def _add_file(rel_path: str, file_path: Path) -> None:
        nonlocal total_bytes
        if len(files) >= max_files:
            raise ValueError(
                f"Workspace exceeds {max_files} files — "
                "pass -w <project-dir> or omit -w for an empty scratch workspace."
            )
        file_size = file_path.stat().st_size
        if total_bytes + file_size > max_bytes:
            limit_mb = max_bytes // (1024 * 1024)
            raise ValueError(
                f"Workspace exceeds {limit_mb} MB — "
                "pass -w <project-dir> or omit -w for an empty scratch workspace."
            )
        files[rel_path] = file_path.read_bytes()
        total_bytes += file_size

    if git_paths is not None:
        for raw_rel in sorted(set(git_paths)):
            try:
                rel_path = normalize_workspace_path(raw_rel)
            except UnsafePathError:
                continue
            parts = PurePosixPath(rel_path).parts
            if any(part in SEED_SKIP_DIRS for part in parts[:-1]):
                continue
            if is_env_filename(parts[-1]) or any(part.startswith("-") for part in parts):
                continue
            cur = root
            has_symlink = False
            for part in parts:
                cur = cur / part
                if cur.is_symlink():
                    has_symlink = True
                    break
            if has_symlink or not cur.is_file():
                continue
            _add_file(rel_path, cur)
        return files

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current_dir = Path(dirpath)
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            if dirname in SEED_SKIP_DIRS or dirname.startswith("-"):
                continue
            if (current_dir / dirname).is_symlink():
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            if is_env_filename(filename) or filename.startswith("-"):
                continue
            full_path = current_dir / filename
            if full_path.is_symlink() or not full_path.is_file():
                continue
            rel_path = normalize_workspace_path(full_path.relative_to(root).as_posix())
            _add_file(rel_path, full_path)
    return files


def _safe_in_workspace_symlink_target(root_resolved: Path, link_path: Path) -> str | None:
    try:
        resolved = link_path.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if not resolved.is_relative_to(root_resolved):
        return None
    rel_target = resolved.relative_to(root_resolved)
    if not rel_target.parts:
        return None
    if any(part in SEED_SKIP_DIRS or part.startswith("-") for part in rel_target.parts):
        return None
    if is_env_filename(rel_target.parts[-1]):
        return None
    return os.path.relpath(resolved, link_path.parent.resolve()).replace("\\", "/")


def collect_workspace_symlinks(
    root: Path,
    *,
    max_symlinks: int = MAX_WORKSPACE_FILES,
) -> dict[str, str]:
    _require_workspace_dir(root)
    root_resolved = root.resolve()
    git_paths = _list_git_workspace_paths(root)
    symlinks: dict[str, str] = {}

    def _add_symlink(rel_path: str, link_path: Path) -> None:
        target = _safe_in_workspace_symlink_target(root_resolved, link_path)
        if target is None:
            return
        if len(symlinks) >= max_symlinks:
            raise ValueError(
                f"Workspace exceeds {max_symlinks} symlinks — "
                "pass -w <project-dir> or omit -w for an empty scratch workspace."
            )
        symlinks[rel_path] = target

    if git_paths is not None:
        for raw_rel in sorted(set(git_paths)):
            try:
                rel_path = normalize_workspace_path(raw_rel)
            except UnsafePathError:
                continue
            parts = PurePosixPath(rel_path).parts
            if any(part in SEED_SKIP_DIRS for part in parts[:-1]):
                continue
            if is_env_filename(parts[-1]) or any(part.startswith("-") for part in parts):
                continue
            cur = root
            ancestor_is_symlink = False
            for part in parts[:-1]:
                cur = cur / part
                if cur.is_symlink():
                    ancestor_is_symlink = True
                    break
            if ancestor_is_symlink:
                continue
            leaf = cur / parts[-1]
            if leaf.is_symlink():
                _add_symlink(rel_path, leaf)
        return symlinks

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current_dir = Path(dirpath)
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            if dirname in SEED_SKIP_DIRS or dirname.startswith("-"):
                continue
            full_dir = current_dir / dirname
            if full_dir.is_symlink():
                rel_path = normalize_workspace_path(full_dir.relative_to(root).as_posix())
                _add_symlink(rel_path, full_dir)
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            if is_env_filename(filename) or filename.startswith("-"):
                continue
            full_path = current_dir / filename
            if full_path.is_symlink():
                rel_path = normalize_workspace_path(full_path.relative_to(root).as_posix())
                _add_symlink(rel_path, full_path)
    return symlinks


def _validate_sync_target(root: Path, raw_path: str) -> tuple[str, Path]:
    norm = validate_writable_workspace_path(raw_path)
    current = root
    for part in PurePosixPath(norm).parts:
        current = current / part
        if current.is_symlink():
            raise UnsafePathError(f"Refusing to traverse or overwrite symlink: {norm!r}")
    return norm, current


def _validate_writable_target(root: Path, raw_path: str) -> tuple[str, Path]:
    norm = validate_writable_workspace_path(raw_path)
    current = root
    has_symlink = False
    for part in PurePosixPath(norm).parts:
        current = current / part
        if current.is_symlink():
            has_symlink = True
            break

    if has_symlink:
        root_resolved = root.resolve()
        try:
            resolved = (root / norm).resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise UnsafePathError(f"Refusing to follow symlink loop: {norm!r}") from exc
        if not resolved.is_relative_to(root_resolved):
            raise UnsafePathError(
                f"Refusing to traverse or overwrite symlink outside workspace: {norm!r}"
            )
        real_rel = resolved.relative_to(root_resolved).as_posix()
        norm = validate_writable_workspace_path(real_rel)
        base = root_resolved
        target = resolved
    else:
        base = root
        target = current

    if target.exists() and target.is_dir():
        raise UnsafePathError(f"Cannot overwrite directory with file: {norm!r}")
    parent_cur = base
    for parent_part in PurePosixPath(norm).parts[:-1]:
        parent_cur = parent_cur / parent_part
        if parent_cur.exists() and not parent_cur.is_dir():
            raise UnsafePathError(f"Parent path is not a directory: {norm!r}")
    return norm, target


def sync_workspace_files(
    root: Path,
    before: dict[str, bytes],
    after: dict[str, bytes],
) -> SyncSummary:
    _require_workspace_dir(root)
    to_write: list[tuple[str, Path, bytes, bool]] = []
    to_delete: list[tuple[str, Path]] = []

    for raw_path in sorted(set(before) | set(after)):
        if before.get(raw_path) == after.get(raw_path):
            continue
        if raw_path not in after:
            norm, target = _validate_sync_target(root, raw_path)
            to_delete.append((norm, target))
            continue
        norm, target = _validate_writable_target(root, raw_path)
        to_write.append((norm, target, after[raw_path], raw_path not in before))

    added: list[str] = []
    modified: list[str] = []
    deleted: list[str] = []

    for norm, target, data, is_added in to_write:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if is_added:
            added.append(norm)
        else:
            modified.append(norm)

    for norm, target in to_delete:
        if target.exists() and target.is_file() and not target.is_symlink():
            target.unlink()
        deleted.append(norm)

    return SyncSummary(added=added, modified=modified, deleted=deleted)


def _compute_sync_summary(before: dict[str, bytes], after: dict[str, bytes]) -> SyncSummary:
    added: list[str] = []
    modified: list[str] = []
    deleted: list[str] = []
    for path in sorted(set(before) | set(after)):
        if before.get(path) == after.get(path):
            continue
        if path not in before:
            added.append(path)
        elif path not in after:
            deleted.append(path)
        else:
            modified.append(path)
    return SyncSummary(added=added, modified=modified, deleted=deleted)


def sync_single_file(
    root: Path,
    synced_files: dict[str, bytes],
    raw_path: str,
    data: bytes,
) -> SyncSummary:
    _require_workspace_dir(root)
    norm, target = _validate_writable_target(root, raw_path)
    if synced_files.get(norm) == data:
        return SyncSummary(added=[], modified=[], deleted=[])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    is_added = norm not in synced_files
    synced_files[norm] = data
    if is_added:
        return SyncSummary(added=[norm], modified=[], deleted=[])
    return SyncSummary(added=[], modified=[norm], deleted=[])


class LiveHostSyncer:
    def __init__(
        self,
        workspace: Path,
        before_files: dict[str, bytes],
        *,
        before_symlinks: dict[str, str] | None = None,
        check_hook: PostToolHook | None,
    ) -> None:
        self.workspace = workspace
        self.before_files = before_files
        self.synced_files: dict[str, bytes] = dict(before_files)
        self.synced_symlinks: dict[str, str] = (
            dict(before_symlinks) if before_symlinks is not None else {}
        )
        self.check_hook = check_hook
        self.notes: dict[str, str] = {}
        self.has_blocked_sync = False

    def _record_blocked_sync(
        self,
        call_id: str,
        exc: UnsafePathError,
        result: ToolResult,
        *,
        action_hint: str,
    ) -> ToolResult:
        self.has_blocked_sync = True
        self.notes[call_id] = "sync blocked"
        hint = f"[host sync blocked: {exc} — {action_hint}]"
        return result.model_copy(update={"output": f"{result.output}\n{hint}"})

    def post_tool_hook(
        self,
        call: ToolCall,
        result: ToolResult,
        sb: SandboxProtocol,
    ) -> ToolResult:
        updated = self.check_hook(call, result, sb) if self.check_hook is not None else result
        if updated.is_error:
            return updated
        if call.name in _LIVE_SYNC_SINGLE_FILE_TOOLS:
            raw_path = call.arguments.get("path")
            if not isinstance(raw_path, str):
                return updated
            try:
                data = sb.read_bytes(raw_path)
                delta = sync_single_file(self.workspace, self.synced_files, raw_path, data)
            except UnsafePathError as exc:
                return self._record_blocked_sync(
                    call.id,
                    exc,
                    updated,
                    action_hint="remove or avoid the unsafe path so edits can sync to host",
                )
            if delta.changed_count > 0:
                self.notes[call.id] = "synced"
            return updated
        if call.name == "run_command":
            current_after = _filter_cache_files(sb.export_files())
            try:
                delta = sync_workspace_files(self.workspace, self.synced_files, current_after)
            except UnsafePathError as exc:
                return self._record_blocked_sync(
                    call.id,
                    exc,
                    updated,
                    action_hint="remove or undo the unsafe file so edits can sync to host",
                )
            self.synced_files = current_after
            self.has_blocked_sync = False
            if delta.changed_count > 0:
                self.notes[call.id] = (
                    f"synced +{len(delta.added)} ~{len(delta.modified)} -{len(delta.deleted)}"
                )
        return updated

    def finalize(self, sandbox: SandboxProtocol) -> None:
        if not self.has_blocked_sync:
            return
        after_files = _filter_cache_files(sandbox.export_files())
        sync_workspace_files(self.workspace, self.synced_files, after_files)
        self.synced_files = after_files
        self.has_blocked_sync = False

    def pull_host_changes(self, sandbox: SandboxProtocol) -> SyncSummary:
        current_host = collect_workspace_files(self.workspace)
        current_symlinks = collect_workspace_symlinks(self.workspace)
        delta = _compute_sync_summary(self.synced_files, current_host)
        to_push = {path: current_host[path] for path in delta.added + delta.modified}
        changed_symlinks = {
            path: target
            for path, target in current_symlinks.items()
            if self.synced_symlinks.get(path) != target
        }
        deleted_symlinks = [
            path for path in self.synced_symlinks if path not in current_symlinks
        ]
        if to_push or changed_symlinks:
            sandbox.seed_files(to_push, symlinks=changed_symlinks or None)
        deleted_set = set(delta.deleted)
        for path in delta.deleted:
            sandbox.delete_file(path)
        for path in deleted_symlinks:
            if path not in deleted_set:
                sandbox.delete_file(path)
        self.synced_files = current_host
        self.synced_symlinks = current_symlinks
        return delta

    def net_summary(self) -> SyncSummary:
        return _compute_sync_summary(self.before_files, self.synced_files)
