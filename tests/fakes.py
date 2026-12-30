from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Self

from solis.runtime.packages import PackageManager, validate_package_specs
from solis.runtime.paths import normalize_workspace_path
from solis.runtime.sandbox import (
    SandboxError,
    SandboxNotStartedError,
    format_numbered_lines,
)
from solis.types import ChatMessage, ExecResult, LLMResponse, ToolDefinition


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
        self._exec_queue: deque[ExecResult] = deque(exec_results or [])
        self._exec_handler = exec_handler
        self._image_id = image_id
        self._started = False
        self.exec_history: list[list[str]] = []
        self.export_calls: list[list[str] | None] = []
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
        self._started = True
        if self._initial_files:
            self.seed_files(self._initial_files)

    def close(self) -> None:
        self._files.clear()
        self._started = False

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

    def file_hashes(self, *, skip_dirs: Iterable[str] = ()) -> dict[str, str]:
        self._require_started()
        skipped = set(skip_dirs)
        hashes: dict[str, str] = {}
        for path, data in sorted(self._files.items()):
            if skipped and any(part in skipped for part in PurePosixPath(path).parts[:-1]):
                continue
            hashes[path] = hashlib.sha256(data).hexdigest()
        return hashes

    def export_files(self, paths: Sequence[str] | None = None) -> dict[str, bytes]:
        self._require_started()
        self.export_calls.append(None if paths is None else list(paths))
        if paths is None:
            return dict(self._files)
        exported: dict[str, bytes] = {}
        for raw_path in paths:
            norm = normalize_workspace_path(raw_path)
            if norm in self._files:
                exported[norm] = self._files[norm]
        return exported

    def read_bytes(self, path: str) -> bytes:
        self._require_started()
        norm = normalize_workspace_path(path)
        if norm not in self._files:
            raise FileNotFoundError(norm)
        return self._files[norm]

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
        self._files[norm] = content.encode("utf-8")

    def delete_file(self, path: str) -> None:
        self._require_started()
        norm = normalize_workspace_path(path)
        self._files.pop(norm, None)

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
