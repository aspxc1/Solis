from __future__ import annotations

import fnmatch
import posixpath
import re
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Self

from solis.runtime.packages import PackageManager, validate_package_specs
from solis.runtime.paths import normalize_workspace_path
from solis.runtime.sandbox import (
    SEARCH_MAX_LINE_CHARS,
    SEARCH_SKIP_DIRS,
    SandboxError,
    SandboxNotStartedError,
    _validate_search_glob,
    format_numbered_lines,
)
from solis.types import ChatMessage, ExecResult, LLMResponse, ToolDefinition


def _matches_search_glob(file_path: str, clean_glob: str) -> bool:
    negated = clean_glob.startswith("!")
    pattern = clean_glob[1:] if negated else clean_glob
    if "/" in pattern:
        matched = fnmatch.fnmatch(file_path, pattern)
    else:
        matched = fnmatch.fnmatch(PurePosixPath(file_path).name, pattern)
    return not matched if negated else matched


class InMemoryFakeSandbox:
    def __init__(
        self,
        initial_files: dict[str, bytes] | None = None,
        exec_results: list[ExecResult] | None = None,
        exec_handler: Callable[[list[str], float], ExecResult] | None = None,
        image_id: str = "fake-sandbox:test",
    ) -> None:
        self._initial_files: dict[str, bytes] = (
            dict(initial_files) if initial_files is not None else {}
        )
        self._files: dict[str, bytes] = {}
        self._symlinks: dict[str, str] = {}
        self._exec_queue: deque[ExecResult] = deque(exec_results or [])
        self._exec_handler = exec_handler
        self._image_id = image_id
        self._started = False
        self.exec_history: list[list[str]] = []
        self.installed_packages: list[tuple[PackageManager, list[str]]] = []

    @property
    def image_id(self) -> str | None:
        return self._image_id

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _require_started(self) -> None:
        if not self._started:
            raise SandboxNotStartedError("Sandbox is not started")

    def start(self) -> None:
        if self._started:
            return
        self._files = {}
        self._symlinks = {}
        self._started = True
        if self._initial_files:
            self.seed_files(self._initial_files)

    def close(self) -> None:
        self._files.clear()
        self._symlinks.clear()
        self._started = False

    def _resolve_symlink(self, norm: str) -> str | None:
        cur = norm
        for _ in range(8):
            target = self._symlinks.get(cur)
            if target is None:
                return cur
            parent = PurePosixPath(cur).parent.as_posix()
            joined = posixpath.normpath(posixpath.join(parent, target))
            if joined.startswith("/") or joined == ".." or joined.startswith("../"):
                return None
            cur = joined
        return None

    def seed_files(
        self,
        files: dict[str, bytes],
        *,
        symlinks: dict[str, str] | None = None,
    ) -> None:
        self._require_started()
        staged: dict[str, bytes] = {}
        for raw_path, data in files.items():
            norm = normalize_workspace_path(raw_path)
            staged[norm] = data
        self._files.update(staged)
        if symlinks:
            staged_links: dict[str, str] = {}
            for raw_path, target in symlinks.items():
                norm = normalize_workspace_path(raw_path)
                staged_links[norm] = target
            self._symlinks.update(staged_links)

    def export_files(self) -> dict[str, bytes]:
        self._require_started()
        return dict(self._files)

    def read_bytes(self, path: str) -> bytes:
        self._require_started()
        norm = normalize_workspace_path(path)
        resolved = self._resolve_symlink(norm)
        if resolved is None or resolved not in self._files:
            raise FileNotFoundError(norm)
        return self._files[resolved]

    def read_file(
        self,
        path: str,
        *,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        text = self.read_bytes(path).decode("utf-8")
        return format_numbered_lines(text, start_line=start_line, end_line=end_line)

    def write_file(self, path: str, content: str) -> None:
        self._require_started()
        norm = normalize_workspace_path(path)
        resolved = self._resolve_symlink(norm)
        if resolved is None:
            raise FileNotFoundError(norm)
        self._files[resolved] = content.encode("utf-8")

    def delete_file(self, path: str) -> None:
        self._require_started()
        norm = normalize_workspace_path(path)
        self._files.pop(norm, None)
        self._symlinks.pop(norm, None)

    def list_files(self, path: str = ".") -> list[str]:
        self._require_started()
        norm = normalize_workspace_path(path, allow_root=True)
        visible = set(self._files.keys())
        for link_path in self._symlinks:
            resolved = self._resolve_symlink(link_path)
            if resolved is not None and resolved in self._files:
                visible.add(link_path)
        if norm == ".":
            return sorted(visible)
        prefix = f"{norm}/"
        return sorted(file_path for file_path in visible if file_path.startswith(prefix))

    def search_files(
        self,
        pattern: str,
        *,
        path: str = ".",
        glob: str | None = None,
        max_results: int = 50,
    ) -> tuple[list[str], bool]:
        self._require_started()
        if not pattern:
            raise ValueError("Search pattern must not be empty")
        if max_results < 1:
            raise ValueError(f"max_results must be >= 1, got {max_results}")
        norm = normalize_workspace_path(path, allow_root=True)
        clean_glob = _validate_search_glob(glob) if glob is not None else None
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"Invalid search pattern: {exc}") from exc

        if norm == ".":
            candidate_paths = sorted(self._files.keys())
        elif norm in self._files:
            candidate_paths = [norm]
        else:
            prefix = f"{norm}/"
            candidate_paths = sorted(p for p in self._files if p.startswith(prefix))
            if not candidate_paths:
                raise FileNotFoundError(norm)

        matches: list[str] = []
        for file_path in candidate_paths:
            if any(part in SEARCH_SKIP_DIRS for part in PurePosixPath(file_path).parts[:-1]):
                continue
            if clean_glob is not None and not _matches_search_glob(file_path, clean_glob):
                continue
            raw = self._files[file_path]
            if b"\x00" in raw:
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            for line_no, line in enumerate(text.splitlines(), start=1):
                if regex.search(line) is None:
                    continue
                if len(matches) >= max_results:
                    return matches, True
                if len(line) > SEARCH_MAX_LINE_CHARS:
                    line = f"{line[:SEARCH_MAX_LINE_CHARS]}..."
                matches.append(f"{file_path}:{line_no}:{line}")

        return matches, False

    def exec(self, argv: list[str], *, timeout_s: float = 30.0) -> ExecResult:
        self._require_started()
        if not argv:
            raise ValueError("argv must not be empty")
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s}")

        cmd = list(argv)
        self.exec_history.append(cmd)
        if self._exec_handler is not None:
            return self._exec_handler(cmd, timeout_s)
        if not self._exec_queue:
            raise SandboxError("No scripted ExecResult remaining in InMemoryFakeSandbox")
        return self._exec_queue.popleft()

    def install_packages(
        self,
        packages: Sequence[str],
        *,
        manager: PackageManager = "pip",
    ) -> str:
        self._require_started()
        validated = validate_package_specs(packages, manager=manager)
        self.installed_packages.append((manager, validated))
        self._image_id = f"{self._image_id}+{manager}:{','.join(validated)}"
        return self._image_id


@dataclass(frozen=True, slots=True)
class CallRecord:
    messages: list[ChatMessage]
    tools: list[ToolDefinition] | None
    model: str | None
    temperature: float
    max_completion_tokens: int | None = None
    parallel_tool_calls: bool | None = None


class ScriptedMockLLMClient:
    def __init__(
        self,
        responses: Sequence[LLMResponse | BaseException],
        *,
        default_model: str = "mock-model",
    ) -> None:
        self._responses: list[LLMResponse | BaseException] = list(responses)
        self._cursor = 0
        self.default_model = default_model
        self.calls: list[CallRecord] = []

    def complete(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition] | None = None,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_completion_tokens: int | None = None,
        parallel_tool_calls: bool | None = None,
    ) -> LLMResponse:
        self.calls.append(
            CallRecord(
                messages=[m.model_copy(deep=True) for m in messages],
                tools=[t.model_copy(deep=True) for t in tools] if tools is not None else None,
                model=model,
                temperature=temperature,
                max_completion_tokens=max_completion_tokens,
                parallel_tool_calls=parallel_tool_calls,
            )
        )
        if self._cursor >= len(self._responses):
            raise RuntimeError("ScriptedMockLLMClient exhausted all scripted responses")

        item = self._responses[self._cursor]
        self._cursor += 1
        if isinstance(item, BaseException):
            raise item

        resolved_model = item.model or model or self.default_model
        return item.model_copy(update={"model": resolved_model})
