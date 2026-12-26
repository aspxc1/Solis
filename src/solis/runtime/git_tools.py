from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Literal

from solis.runtime.paths import (
    UnsafePathError,
    normalize_workspace_path,
    validate_writable_workspace_path,
)

GitReadAction = Literal["status", "diff", "log", "branches"]
GitBranchAction = Literal["create", "switch"]

GIT_WRITE_TOOLS: frozenset[str] = frozenset({"git_commit", "git_branch", "git_push"})
DEFAULT_GIT_TIMEOUT_S = 30.0
DEFAULT_GIT_MAX_OUTPUT_CHARS = 16_000
MAX_LOG_LIMIT = 50
MAX_COMMIT_PATHS = 100


class GitToolError(RuntimeError):
    pass


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _run_git(
    workspace: Path,
    args: Sequence[str],
    *,
    timeout_s: float = DEFAULT_GIT_TIMEOUT_S,
) -> str:
    cmd = ["git", "-C", str(workspace), *args]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            env=_git_env(),
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise GitToolError(f"git {args[0]} timed out after {timeout_s:.0f}s") from exc
    except OSError as exc:
        raise GitToolError(f"Failed to run git: {exc}") from exc

    stdout = proc.stdout.decode("utf-8", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        detail = stderr.strip() or stdout.strip() or f"exit code {proc.returncode}"
        raise GitToolError(f"git {args[0]} failed: {detail}")
    return stdout


def _truncate_output(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n[git output truncated — narrow with path or limit]"


def _has_whitespace_or_control(value: str) -> bool:
    return any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _validate_diff_ref(ref: str) -> str:
    cleaned = ref.strip()
    if not cleaned or cleaned.startswith("-") or _has_whitespace_or_control(cleaned):
        raise GitToolError(f"Invalid git ref: {ref!r}")
    return cleaned


def _validate_branch_name(workspace: Path, name: str) -> str:
    cleaned = name.strip()
    if not cleaned or cleaned.startswith("-") or _has_whitespace_or_control(cleaned):
        raise GitToolError(f"Invalid branch name: {name!r}")
    try:
        _run_git(workspace, ["check-ref-format", "--branch", cleaned], timeout_s=5.0)
    except GitToolError as exc:
        raise GitToolError(f"Invalid branch name: {cleaned!r}") from exc
    return cleaned


def _validate_commit_path(workspace: Path, raw_path: str) -> str:
    try:
        norm = validate_writable_workspace_path(raw_path)
    except UnsafePathError as exc:
        raise GitToolError(str(exc)) from exc
    current = workspace
    for part in PurePosixPath(norm).parts:
        current = current / part
        if current.is_symlink():
            raise GitToolError(f"Refusing to commit symlink path: {norm!r}")
    return norm


def is_git_repo_root(workspace: Path) -> bool:
    if workspace.is_symlink() or not workspace.is_dir():
        return False
    if not (workspace / ".git").exists():
        return False
    try:
        top = _run_git(workspace, ["rev-parse", "--show-toplevel"], timeout_s=5.0).strip()
    except GitToolError:
        return False
    if not top:
        return False
    try:
        return Path(top).resolve() == workspace.resolve()
    except OSError:
        return False


class HostGitRunner:
    def __init__(
        self,
        workspace: Path,
        *,
        is_sync_blocked: Callable[[], bool] | None = None,
        on_workspace_changed: Callable[[], str | None] | None = None,
        timeout_s: float = DEFAULT_GIT_TIMEOUT_S,
        max_output_chars: int = DEFAULT_GIT_MAX_OUTPUT_CHARS,
    ) -> None:
        self._workspace = workspace
        self._is_sync_blocked = is_sync_blocked
        self._on_workspace_changed = on_workspace_changed
        self._timeout_s = timeout_s
        self._max_output_chars = max_output_chars

    def _require_sync_clear(self) -> None:
        if self._is_sync_blocked is not None and self._is_sync_blocked():
            raise GitToolError(
                "Host sync is currently blocked by an unsafe file inside the sandbox; "
                "resolve it before running git write operations."
            )

    def read(
        self,
        action: GitReadAction,
        *,
        path: str | None = None,
        staged: bool = False,
        ref: str | None = None,
        limit: int = 10,
    ) -> str:
        if action == "status":
            out = _run_git(
                self._workspace,
                ["status", "--short", "--branch"],
                timeout_s=self._timeout_s,
            ).strip()
            return _truncate_output(out or "(clean working tree)", self._max_output_chars)

        if action == "branches":
            out = _run_git(
                self._workspace,
                ["branch", "--list", "--verbose"],
                timeout_s=self._timeout_s,
            ).strip()
            return _truncate_output(out or "(no branches)", self._max_output_chars)

        if action == "diff":
            args: list[str] = ["diff", "--no-ext-diff"]
            if staged:
                args.append("--cached")
            if ref is not None:
                args.append(_validate_diff_ref(ref))
            if path is not None:
                args.extend(["--", normalize_workspace_path(path)])
            out = _run_git(self._workspace, args, timeout_s=self._timeout_s).strip()
            return _truncate_output(out or "(no diff)", self._max_output_chars)

        if action == "log":
            if limit < 1 or limit > MAX_LOG_LIMIT:
                raise GitToolError(f"limit must be between 1 and {MAX_LOG_LIMIT}, got {limit}")
            args = ["log", "-n", str(limit), "--oneline", "--decorate"]
            if ref is not None:
                args.append(_validate_diff_ref(ref))
            if path is not None:
                args.extend(["--", normalize_workspace_path(path)])
            out = _run_git(self._workspace, args, timeout_s=self._timeout_s).strip()
            return _truncate_output(out or "(no commits)", self._max_output_chars)

        raise GitToolError(f"Unsupported git_read action: {action!r}")

    def commit(self, paths: Sequence[str], message: str) -> str:
        self._require_sync_clear()
        clean_message = message.strip()
        if not clean_message:
            raise GitToolError("Commit message must not be empty")
        if not paths:
            raise GitToolError("At least one file path must be specified for git_commit")
        if len(paths) > MAX_COMMIT_PATHS:
            raise GitToolError(
                f"Too many paths in one commit (max {MAX_COMMIT_PATHS})"
            )

        validated: list[str] = []
        seen: set[str] = set()
        for raw_path in paths:
            norm = _validate_commit_path(self._workspace, raw_path)
            if norm not in seen:
                seen.add(norm)
                validated.append(norm)

        _run_git(
            self._workspace,
            ["add", "--", *validated],
            timeout_s=self._timeout_s,
        )
        out = _run_git(
            self._workspace,
            ["commit", "-m", clean_message],
            timeout_s=self._timeout_s,
        ).strip()

        summary = out or _run_git(
            self._workspace,
            ["log", "-1", "--oneline"],
            timeout_s=self._timeout_s,
        ).strip()
        return _truncate_output(summary, self._max_output_chars)

    def branch(self, action: GitBranchAction, name: str) -> str:
        clean_name = _validate_branch_name(self._workspace, name)
        if action == "create":
            _run_git(
                self._workspace,
                ["switch", "-c", clean_name],
                timeout_s=self._timeout_s,
            )
            return f"Created and switched to branch '{clean_name}'."

        if action == "switch":
            self._require_sync_clear()
            _run_git(
                self._workspace,
                ["switch", clean_name],
                timeout_s=self._timeout_s,
            )
            sync_note: str | None = None
            if self._on_workspace_changed is not None:
                sync_note = self._on_workspace_changed()
            if sync_note:
                return f"Switched to branch '{clean_name}' (sandbox synced: {sync_note})."
            return f"Switched to branch '{clean_name}'."

        raise GitToolError(f"Unsupported git_branch action: {action!r}")

    def push(self, branch: str | None = None) -> str:
        configured = set(
            _run_git(self._workspace, ["remote"], timeout_s=self._timeout_s).split()
        )
        if "origin" not in configured:
            raise GitToolError("Git remote 'origin' is not configured")

        if branch is None:
            current = _run_git(
                self._workspace,
                ["branch", "--show-current"],
                timeout_s=self._timeout_s,
            ).strip()
            if not current:
                raise GitToolError("Cannot push from detached HEAD without a branch name")
            target_branch = current
        else:
            target_branch = _validate_branch_name(self._workspace, branch)

        out = _run_git(
            self._workspace,
            ["push", "--set-upstream", "origin", target_branch],
            timeout_s=self._timeout_s,
        ).strip()
        if out:
            return _truncate_output(out, self._max_output_chars)
        return f"Pushed '{target_branch}' to 'origin'."
