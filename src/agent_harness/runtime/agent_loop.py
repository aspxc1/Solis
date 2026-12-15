from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent_harness.llm import LLMClient
from agent_harness.runtime.paths import UnsafePathError
from agent_harness.runtime.sandbox import SandboxProtocol
from agent_harness.types import (
    BreakerReason,
    ChatMessage,
    LLMResponse,
    RunStatus,
    ToolCall,
    ToolDefinition,
    ToolResult,
)


class ReadFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)


class WriteFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    content: str


class ListFilesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(default=".", min_length=1)


class RunCommandArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: str = Field(min_length=1)
    timeout_s: float = Field(default=30.0, gt=0.0, le=300.0)


class FinishArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1)


PostToolHook = Callable[[ToolCall, ToolResult, SandboxProtocol], ToolResult]


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any, SandboxProtocol], str]


@dataclass(frozen=True)
class LoopTurn:
    step_index: int
    response: LLMResponse
    tool_calls: list[ToolCall]
    tool_results: list[ToolResult]


@dataclass(frozen=True)
class AgentLoopConfig:
    max_steps: int = 15
    temperature: float = 0.0
    max_completion_tokens: int | None = None
    max_tool_output_chars: int = 16_000
    model: str | None = None


@dataclass(frozen=True)
class AgentRunResult:
    status: RunStatus
    breaker_reason: BreakerReason | None
    final_summary: str | None
    messages: list[ChatMessage]
    turns: list[LoopTurn]
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cached_prompt_tokens: int


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register[TArgs: BaseModel](
        self,
        *,
        name: str,
        description: str,
        args_model: type[TArgs],
        handler: Callable[[TArgs, SandboxProtocol], str],
    ) -> None:
        if name in self._tools:
            raise ValueError(f"Duplicate tool name: {name!r}")
        self._tools[name] = RegisteredTool(
            name=name,
            description=description,
            args_model=args_model,
            handler=handler,
        )

    def definitions(self) -> list[ToolDefinition]:
        result: list[ToolDefinition] = []
        for tool in self._tools.values():
            result.append(
                ToolDefinition(
                    name=tool.name,
                    description=tool.description,
                    parameters=tool.args_model.model_json_schema(),
                )
            )
        return result

    def execute(self, tool_call: ToolCall, sandbox: SandboxProtocol) -> ToolResult:
        registered = self._tools.get(tool_call.name)
        if registered is None:
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                output=f"Unknown tool: {tool_call.name}",
                is_error=True,
                error_type="unknown_tool",
            )

        try:
            parsed_args = registered.args_model.model_validate(tool_call.arguments)
        except ValidationError as exc:
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                output=str(exc),
                is_error=True,
                error_type="validation_error",
            )

        try:
            output = registered.handler(parsed_args, sandbox)
        except UnsafePathError as exc:
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                output=str(exc),
                is_error=True,
                error_type="unsafe_path",
            )
        except Exception as exc:
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                output=f"{type(exc).__name__}: {exc}",
                is_error=True,
                error_type=type(exc).__name__,
            )

        return ToolResult(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            output=output,
            is_error=False,
        )


def _handle_read_file(args: ReadFileArgs, sandbox: SandboxProtocol) -> str:
    return sandbox.read_file(args.path, start_line=args.start_line, end_line=args.end_line)


def _handle_write_file(args: WriteFileArgs, sandbox: SandboxProtocol) -> str:
    sandbox.write_file(args.path, args.content)
    byte_count = len(args.content.encode("utf-8"))
    return f"Wrote {byte_count} bytes to {args.path}"


def _handle_list_files(args: ListFilesArgs, sandbox: SandboxProtocol) -> str:
    files = sandbox.list_files(args.path)
    if not files:
        return "(no files)"
    return "\n".join(files)


def _handle_run_command(args: RunCommandArgs, sandbox: SandboxProtocol) -> str:
    exec_res = sandbox.exec(["/bin/sh", "-c", args.command], timeout_s=args.timeout_s)
    parts: list[str] = [f"exit_code: {exec_res.exit_code}"]
    if exec_res.timed_out:
        parts.append("timed_out: true")
    if exec_res.oom_killed:
        parts.append("oom_killed: true")
    if exec_res.stdout:
        parts.append(f"stdout:\n{exec_res.stdout}")
    if exec_res.stderr:
        parts.append(f"stderr:\n{exec_res.stderr}")
    return "\n".join(parts)


def _handle_finish(args: FinishArgs, sandbox: SandboxProtocol) -> str:
    return args.summary


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        name="read_file",
        description="Read a file from the workspace with optional 1-based line bounds.",
        args_model=ReadFileArgs,
        handler=_handle_read_file,
    )
    registry.register(
        name="write_file",
        description="Write UTF-8 text content to a file in the workspace.",
        args_model=WriteFileArgs,
        handler=_handle_write_file,
    )
    registry.register(
        name="list_files",
        description="List files inside a workspace directory.",
        args_model=ListFilesArgs,
        handler=_handle_list_files,
    )
    registry.register(
        name="run_command",
        description="Execute a shell command inside the sandbox.",
        args_model=RunCommandArgs,
        handler=_handle_run_command,
    )
    registry.register(
        name="finish",
        description="Finish the task and report a concise final summary.",
        args_model=FinishArgs,
        handler=_handle_finish,
    )
    return registry


class AgentLoop:
    def __init__(
        self,
        *,
        llm: LLMClient,
        sandbox: SandboxProtocol,
        registry: ToolRegistry | None = None,
        config: AgentLoopConfig | None = None,
        post_tool_hook: PostToolHook | None = None,
    ) -> None:
        self._llm = llm
        self._sandbox = sandbox
        self._registry = registry
        self._config = config if config is not None else AgentLoopConfig()
        self._post_tool_hook = post_tool_hook

    def run(self, *, system_prompt: str, user_prompt: str) -> AgentRunResult:
        raise NotImplementedError
