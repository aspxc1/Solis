from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent_harness.llm import ContextOverflowError, LLMClient
from agent_harness.runtime.breakers import CircuitBreaker
from agent_harness.runtime.compaction import (
    CompactionEvent,
    clear_old_tool_outputs,
    summarize_older_turns,
)
from agent_harness.runtime.paths import UnsafePathError, validate_writable_workspace_path
from agent_harness.runtime.policy import ApprovalFn, ToolPolicy
from agent_harness.runtime.sandbox import SandboxProtocol
from agent_harness.types import (
    BreakerReason,
    ChatMessage,
    LLMResponse,
    MessageRole,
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


class EditFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    old_str: str = Field(min_length=1)
    new_str: str
    replace_all: bool = False


class ListFilesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(default=".", min_length=1)


class SearchFilesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pattern: str = Field(min_length=1)
    path: str = Field(default=".", min_length=1)
    glob: str | None = Field(default=None, min_length=1)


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
    delta_messages: list[ChatMessage] = field(default_factory=list)


OnTurnCallback = Callable[[LoopTurn], None]
OnCompactionCallback = Callable[[CompactionEvent], None]


@dataclass(frozen=True)
class AgentLoopConfig:
    max_steps: int | None = None
    temperature: float = 0.0
    max_completion_tokens: int | None = None
    max_tool_output_chars: int = 16_000
    model: str | None = None
    compact_at_tokens: int | None = None
    keep_recent_turns: int = 2
    max_compactions: int | None = None
    compaction_model: str | None = None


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
    compactions: list[CompactionEvent] = field(default_factory=list)


def make_post_edit_check_hook(
    checks_by_suffix: Mapping[str, Sequence[str]],
    *,
    timeout_s: float = 10.0,
) -> PostToolHook:
    if timeout_s <= 0:
        raise ValueError(f"timeout_s must be > 0, got {timeout_s}")

    normalized: dict[str, tuple[str, ...]] = {}
    for raw_suffix, cmd in checks_by_suffix.items():
        suffix = raw_suffix.strip().lower()
        if not suffix:
            raise ValueError("Check suffix must not be empty")
        if not suffix.startswith("."):
            suffix = f".{suffix}"
        if not cmd:
            raise ValueError(f"Check command for suffix {suffix!r} must not be empty")
        normalized[suffix] = tuple(cmd)

    def _hook(call: ToolCall, result: ToolResult, sandbox: SandboxProtocol) -> ToolResult:
        if call.name not in {"write_file", "edit_file"} or result.is_error:
            return result
        raw_path = call.arguments.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            return result
        suffix = PurePosixPath(raw_path).suffix.lower()
        template = normalized.get(suffix)
        if template is None:
            return result

        argv = [part.replace("{path}", raw_path) for part in template]
        exec_res = sandbox.exec(argv, timeout_s=timeout_s)
        if exec_res.exit_code == 0:
            return result

        detail_parts: list[str] = []
        stderr_text = exec_res.stderr.strip()
        stdout_text = exec_res.stdout.strip()
        if stderr_text:
            detail_parts.append(stderr_text)
        if stdout_text:
            detail_parts.append(stdout_text)
        if not detail_parts:
            if exec_res.timed_out:
                detail_parts.append("timed out")
            elif exec_res.oom_killed:
                detail_parts.append("oom killed")
            else:
                detail_parts.append("(no output)")
        detail = "\n".join(detail_parts)
        return result.model_copy(
            update={
                "output": (
                    f"{result.output}\n"
                    f"[post-edit check failed (exit {exec_res.exit_code})]:\n{detail}"
                )
            }
        )

    return _hook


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
    validate_writable_workspace_path(args.path)
    sandbox.write_file(args.path, args.content)
    byte_count = len(args.content.encode("utf-8"))
    return f"Wrote {byte_count} bytes to {args.path}"


def _handle_edit_file(args: EditFileArgs, sandbox: SandboxProtocol) -> str:
    validate_writable_workspace_path(args.path)
    if args.old_str == args.new_str:
        raise ValueError("Edit file must produce changes in the file.")
    content = sandbox.read_bytes(args.path).decode("utf-8")
    target_old = args.old_str
    target_new = args.new_str
    count = content.count(target_old)

    if count == 0 and "\r\n" in content and "\r\n" not in target_old:
        target_old = target_old.replace("\n","\r\n")
        target_new = target_new.replace("\n","\r\n")
        count = content.count(target_old)
    if count == 0:
        raise ValueError(
            "Target string found no match; omit line-number prefixes from read_file "
            "and match exact indentation."
        )
    if count > 1 and not args.replace_all:
        raise ValueError("Target string found more than one match and replace all is not on.")
    content = content.replace(target_old, target_new)
    sandbox.write_file(path=args.path, content=content)
    return f"Replaced {count} occurrences to {args.path}"


def _handle_list_files(args: ListFilesArgs, sandbox: SandboxProtocol) -> str:
    files = sandbox.list_files(args.path)
    if not files:
        return "(no files)"
    return "\n".join(files)


def _handle_search_files(args: SearchFilesArgs, sandbox: SandboxProtocol) -> str:
    search_matches, truncated = sandbox.search_files(args.pattern, path=args.path, glob=args.glob)
    if not search_matches:
        return "(no matches)"

    if truncated:
        search_matches.append("[results truncated — narrow with path or glob]")
    return "\n".join(search_matches)


def _handle_run_command(args: RunCommandArgs, sandbox: SandboxProtocol) -> str:
    exec_res = sandbox.exec(["/bin/sh", "-c", args.command], timeout_s=args.timeout_s)
    parts: list[str] = [f"exit_code: {exec_res.exit_code}"]
    if exec_res.timed_out:
        parts.append("timed_out: true")
    if exec_res.oom_killed:
        parts.append("oom_killed: true")
    if exec_res.stdout:
        parts.append(f"stdout:\n{exec_res.stdout}")
    if exec_res.stdout_truncated:
        parts.append("[stdout truncated at sandbox cap — narrow output or redirect to a file]")
    if exec_res.stderr:
        parts.append(f"stderr:\n{exec_res.stderr}")
    if exec_res.stderr_truncated:
        parts.append("[stderr truncated at sandbox cap — narrow output or redirect to a file]")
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
        name="edit_file",
        description=(
            "Replace an exact text snippet in an existing file. Omit line-number prefixes "
            "from read_file; include surrounding context lines so old_str matches uniquely "
            "(or set replace_all=true). Use write_file to create new files."
        ),
        args_model=EditFileArgs,
        handler=_handle_edit_file,
    )
    registry.register(
        name="list_files",
        description="List files inside a workspace directory.",
        args_model=ListFilesArgs,
        handler=_handle_list_files,
    )
    registry.register(
        name="search_files",
        description=(
            "Search workspace files with a regex pattern (ripgrep). "
            "Returns matching path:line:text entries; optionally narrow with path or glob."
        ),
        args_model=SearchFilesArgs,
        handler=_handle_search_files,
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
        breaker: CircuitBreaker | None = None,
        on_turn: OnTurnCallback | None = None,
        on_compaction: OnCompactionCallback | None = None,
        policy: ToolPolicy | None = None,
        approve_tool: ApprovalFn | None = None,
    ) -> None:
        self._llm = llm
        self._sandbox = sandbox
        self._registry = registry
        self._config = config if config is not None else AgentLoopConfig()
        self._post_tool_hook = post_tool_hook
        self._breaker = breaker
        self._on_turn = on_turn
        self._on_compaction = on_compaction
        self._policy = policy
        self._approve_tool = approve_tool

    def run(self, *, system_prompt: str, user_prompt: str) -> AgentRunResult:
        registry = self._registry if self._registry is not None else build_default_registry()
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_cached_prompt_tokens = 0
        last_prompt_tokens = 0
        step_index = 0
        messages: list[ChatMessage] = [
            ChatMessage(role=MessageRole.SYSTEM, content=system_prompt),
            ChatMessage(role=MessageRole.USER, content=user_prompt),
        ]
        tool_defs = registry.definitions()
        turns: list[LoopTurn] = []
        compactions: list[CompactionEvent] = []

        def _build_result(
            status: RunStatus,
            breaker_reason: BreakerReason | None,
            final_summary: str | None,
        ) -> AgentRunResult:
            return AgentRunResult(
                status=status,
                breaker_reason=breaker_reason,
                final_summary=final_summary,
                messages=messages,
                turns=turns,
                total_prompt_tokens=total_prompt_tokens,
                total_completion_tokens=total_completion_tokens,
                total_cached_prompt_tokens=total_cached_prompt_tokens,
                compactions=compactions,
            )

        def _record_turn(turn: LoopTurn) -> None:
            turns.append(turn)
            if self._on_turn is not None:
                self._on_turn(turn)

        def _record_compaction(event: CompactionEvent) -> None:
            compactions.append(event)
            if self._on_compaction is not None:
                self._on_compaction(event)

        def _can_compact() -> bool:
            return (
                self._config.max_compactions is None
                or len(compactions) < self._config.max_compactions
            )

        def _try_clear_stage() -> bool:
            nonlocal messages, last_prompt_tokens
            new_messages, cleared_count, chars_saved = clear_old_tool_outputs(
                messages,
                keep_recent_turns=self._config.keep_recent_turns,
            )
            if cleared_count == 0:
                return False
            messages = new_messages
            last_prompt_tokens = 0
            _record_compaction(
                CompactionEvent(
                    stage="tool_clear",
                    before_step_index=step_index,
                    affected_messages=cleared_count,
                    chars_saved=chars_saved,
                )
            )
            return True

        def _try_summary_stage() -> tuple[bool, BreakerReason | None]:
            nonlocal messages, last_prompt_tokens
            nonlocal total_prompt_tokens, total_completion_tokens, total_cached_prompt_tokens
            outcome = summarize_older_turns(
                messages,
                self._llm,
                keep_recent_turns=self._config.keep_recent_turns,
                model=self._config.compaction_model or self._config.model,
            )
            if outcome is None:
                return False, None
            new_messages, summary_resp, affected_count, chars_saved = outcome
            messages = new_messages
            last_prompt_tokens = 0
            prompt_tokens = 0
            completion_tokens = 0
            if summary_resp.usage is not None:
                prompt_tokens = summary_resp.usage.prompt_tokens
                completion_tokens = summary_resp.usage.completion_tokens
                total_prompt_tokens += prompt_tokens
                total_completion_tokens += completion_tokens
                total_cached_prompt_tokens += summary_resp.usage.cached_prompt_tokens
            _record_compaction(
                CompactionEvent(
                    stage="summary",
                    before_step_index=step_index,
                    affected_messages=affected_count,
                    chars_saved=chars_saved,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=summary_resp.latency_ms,
                )
            )
            if self._breaker is not None:
                usage_verdict = self._breaker.record_llm_response(summary_resp.usage)
                if usage_verdict.tripped:
                    return True, usage_verdict.reason
            return True, None

        while True:
            if self._breaker is not None:
                pre_verdict = self._breaker.check_before_step(step_index)
                if pre_verdict.tripped:
                    return _build_result(RunStatus.BREAKER_TRIPPED, pre_verdict.reason, None)
            if self._config.max_steps is not None and step_index >= self._config.max_steps:
                return _build_result(RunStatus.BREAKER_TRIPPED, BreakerReason.MAX_STEPS, None)

            if (
                self._config.compact_at_tokens is not None
                and last_prompt_tokens >= self._config.compact_at_tokens
                and _can_compact()
            ):
                if not _try_clear_stage():
                    _, tripped_reason = _try_summary_stage()
                    if tripped_reason is not None:
                        return _build_result(RunStatus.BREAKER_TRIPPED, tripped_reason, None)

            cleared_this_step = False
            summarized_this_step = False
            while True:
                try:
                    response = self._llm.complete(
                        messages=messages,
                        tools=tool_defs,
                        model=self._config.model,
                        temperature=self._config.temperature,
                        max_completion_tokens=self._config.max_completion_tokens,
                        parallel_tool_calls=False,
                    )
                    break
                except ContextOverflowError:
                    if _can_compact() and not cleared_this_step:
                        cleared_this_step = True
                        if _try_clear_stage():
                            continue
                    if _can_compact() and not summarized_this_step:
                        summarized_this_step = True
                        summarized, tripped_reason = _try_summary_stage()
                        if tripped_reason is not None:
                            return _build_result(RunStatus.BREAKER_TRIPPED, tripped_reason, None)
                        if summarized:
                            continue
                    return _build_result(
                        RunStatus.BREAKER_TRIPPED,
                        BreakerReason.CONTEXT_OVERFLOW,
                        None,
                    )

            msg_start = len(messages)
            if response.usage is not None:
                total_prompt_tokens += response.usage.prompt_tokens
                total_completion_tokens += response.usage.completion_tokens
                total_cached_prompt_tokens += response.usage.cached_prompt_tokens
                last_prompt_tokens = response.usage.prompt_tokens

            if self._breaker is not None:
                usage_verdict = self._breaker.record_llm_response(response.usage)
                if usage_verdict.tripped:
                    _record_turn(
                        LoopTurn(
                            step_index=step_index,
                            response=response,
                            tool_calls=list(response.tool_calls),
                            tool_results=[],
                            delta_messages=[],
                        )
                    )
                    return _build_result(RunStatus.BREAKER_TRIPPED, usage_verdict.reason, None)

            if response.raw_tool_call_errors:
                messages.append(
                    ChatMessage(role=MessageRole.ASSISTANT, content=response.content)
                )
                joined_errors = "; ".join(response.raw_tool_call_errors)
                truncation_note = (
                    " (output truncated at token limit)"
                    if response.finish_reason == "length"
                    else ""
                )
                messages.append(
                    ChatMessage(
                        role=MessageRole.USER,
                        content=(
                            f"Malformed tool call JSON{truncation_note}: "
                            f"{joined_errors}. Retry with a smaller valid tool call."
                        ),
                    )
                )
                _record_turn(
                    LoopTurn(
                        step_index=step_index,
                        response=response,
                        tool_calls=list(response.tool_calls),
                        tool_results=[],
                        delta_messages=messages[msg_start:],
                    )
                )
            elif not response.tool_calls:
                messages.append(
                    ChatMessage(role=MessageRole.ASSISTANT, content=response.content)
                )
                messages.append(
                    ChatMessage(
                        role=MessageRole.USER,
                        content=(
                            "Please invoke a tool to make progress, or call finish "
                            "explicitly when the task is complete."
                        ),
                    )
                )
                _record_turn(
                    LoopTurn(
                        step_index=step_index,
                        response=response,
                        tool_calls=[],
                        tool_results=[],
                        delta_messages=messages[msg_start:],
                    )
                )
            else:
                messages.append(
                    ChatMessage(
                        role=MessageRole.ASSISTANT,
                        content=response.content,
                        tool_calls=list(response.tool_calls),
                    )
                )
                first_call = response.tool_calls[0]
                allowed = True
                denial_reason = ""
                if self._policy is not None:
                    allowed, denial_reason = self._policy.authorize(
                        first_call,
                        self._approve_tool,
                    )
                if not allowed:
                    first_result = ToolResult(
                        tool_call_id=first_call.id,
                        tool_name=first_call.name,
                        output=denial_reason,
                        is_error=True,
                        error_type="policy_denied",
                    )
                else:
                    first_result = registry.execute(first_call, self._sandbox)
                    if self._post_tool_hook is not None:
                        first_result = self._post_tool_hook(
                            first_call, first_result, self._sandbox
                        )
                if len(first_result.output) > self._config.max_tool_output_chars:
                    limit = self._config.max_tool_output_chars
                    omitted = len(first_result.output) - limit
                    truncated_output = (
                        f"{first_result.output[:limit]}\n[truncated {omitted} chars]"
                    )
                    first_result = first_result.model_copy(
                        update={"output": truncated_output}
                    )

                turn_results: list[ToolResult] = [first_result]
                for extra_call in response.tool_calls[1:]:
                    turn_results.append(
                        ToolResult(
                            tool_call_id=extra_call.id,
                            tool_name=extra_call.name,
                            output=(
                                "Not executed: only one tool call per turn is allowed."
                            ),
                            is_error=True,
                            error_type="skipped_parallel_call",
                        )
                    )

                for result in turn_results:
                    messages.append(
                        ChatMessage(
                            role=MessageRole.TOOL,
                            content=result.output,
                            tool_call_id=result.tool_call_id,
                            name=result.tool_name,
                        )
                    )
                _record_turn(
                    LoopTurn(
                        step_index=step_index,
                        response=response,
                        tool_calls=list(response.tool_calls),
                        tool_results=turn_results,
                        delta_messages=messages[msg_start:],
                    )
                )
                if self._breaker is not None:
                    tool_verdict = self._breaker.record_tool_result(first_result)
                    if tool_verdict.tripped:
                        return _build_result(
                            RunStatus.BREAKER_TRIPPED,
                            tool_verdict.reason,
                            None,
                        )
                if first_call.name == "finish" and not first_result.is_error:
                    return _build_result(
                        RunStatus.COMPLETED,
                        None,
                        first_result.output,
                    )

            step_index += 1

