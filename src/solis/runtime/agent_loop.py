from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from solis.llm import ContextOverflowError, LLMClient
from solis.runtime.breakers import CircuitBreaker
from solis.runtime.compaction import (
    CompactionEvent,
    clear_old_tool_outputs,
    summarize_older_turns,
)
from solis.runtime.policy import ApprovalFn, ToolPolicy
from solis.runtime.sandbox import SandboxProtocol
from solis.runtime.tools import ToolRegistry, build_default_registry
from solis.types import (
    BreakerReason,
    ChatMessage,
    LLMResponse,
    MessageRole,
    RunStatus,
    ToolCall,
    ToolResult,
)

PostToolHook = Callable[[ToolCall, ToolResult, SandboxProtocol], ToolResult]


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


class AgentSession:
    def __init__(
        self,
        *,
        system_prompt: str,
        llm: LLMClient,
        sandbox: SandboxProtocol,
        registry: ToolRegistry,
        config: AgentLoopConfig,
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
        self._tool_defs = registry.definitions()
        self._config = config
        self._post_tool_hook = post_tool_hook
        self._breaker = breaker
        self._on_turn = on_turn
        self._on_compaction = on_compaction
        self._policy = policy
        self._approve_tool = approve_tool

        self.messages: list[ChatMessage] = [
            ChatMessage(role=MessageRole.SYSTEM, content=system_prompt)
        ]
        self.turns: list[LoopTurn] = []
        self.compactions: list[CompactionEvent] = []
        self.step_index = 0
        self.last_prompt_tokens = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cached_prompt_tokens = 0

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    def _build_result(
        self,
        status: RunStatus,
        breaker_reason: BreakerReason | None,
        final_summary: str | None,
    ) -> AgentRunResult:
        return AgentRunResult(
            status=status,
            breaker_reason=breaker_reason,
            final_summary=final_summary,
            messages=self.messages,
            turns=self.turns,
            total_prompt_tokens=self.total_prompt_tokens,
            total_completion_tokens=self.total_completion_tokens,
            total_cached_prompt_tokens=self.total_cached_prompt_tokens,
            compactions=self.compactions,
        )

    def _record_turn(self, turn: LoopTurn) -> None:
        self.turns.append(turn)
        if self._on_turn is not None:
            self._on_turn(turn)

    def _record_compaction(self, event: CompactionEvent) -> None:
        self.compactions.append(event)
        if self._on_compaction is not None:
            self._on_compaction(event)

    def _can_compact(self) -> bool:
        return (
            self._config.max_compactions is None
            or len(self.compactions) < self._config.max_compactions
        )

    def _try_clear_stage(self) -> CompactionEvent | None:
        new_messages, cleared_count, chars_saved = clear_old_tool_outputs(
            self.messages,
            keep_recent_turns=self._config.keep_recent_turns,
        )
        if cleared_count == 0:
            return None
        self.messages = new_messages
        self.last_prompt_tokens = 0
        event = CompactionEvent(
            stage="tool_clear",
            before_step_index=self.step_index,
            affected_messages=cleared_count,
            chars_saved=chars_saved,
        )
        self._record_compaction(event)
        return event

    def _try_summary_stage(self) -> tuple[CompactionEvent | None, BreakerReason | None]:
        outcome = summarize_older_turns(
            self.messages,
            self._llm,
            keep_recent_turns=self._config.keep_recent_turns,
            model=self._config.compaction_model or self._config.model,
        )
        if outcome is None:
            return None, None
        new_messages, summary_resp, affected_count, chars_saved = outcome
        self.messages = new_messages
        self.last_prompt_tokens = 0
        prompt_tokens = 0
        completion_tokens = 0
        if summary_resp.usage is not None:
            prompt_tokens = summary_resp.usage.prompt_tokens
            completion_tokens = summary_resp.usage.completion_tokens
            self.total_prompt_tokens += prompt_tokens
            self.total_completion_tokens += completion_tokens
            self.total_cached_prompt_tokens += summary_resp.usage.cached_prompt_tokens
        event = CompactionEvent(
            stage="summary",
            before_step_index=self.step_index,
            affected_messages=affected_count,
            chars_saved=chars_saved,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=summary_resp.latency_ms,
        )
        self._record_compaction(event)
        if self._breaker is not None:
            usage_verdict = self._breaker.record_llm_response(summary_resp.usage)
            if usage_verdict.tripped:
                return event, usage_verdict.reason
        return event, None

    def compact_now(self) -> CompactionEvent | None:
        cleared = self._try_clear_stage()
        if cleared is not None:
            return cleared
        event, _ = self._try_summary_stage()
        return event

    def send(self, user_prompt: str) -> AgentRunResult:
        self.messages.append(ChatMessage(role=MessageRole.USER, content=user_prompt))
        prompt_steps = 0
        if self._breaker is not None:
            self._breaker.reset_turn_counters()

        try:
            while True:
                if self._breaker is not None:
                    pre_verdict = self._breaker.check_before_step(prompt_steps)
                    if pre_verdict.tripped:
                        return self._build_result(
                            RunStatus.BREAKER_TRIPPED, pre_verdict.reason, None
                        )
                if (
                    self._config.max_steps is not None
                    and prompt_steps >= self._config.max_steps
                ):
                    return self._build_result(
                        RunStatus.BREAKER_TRIPPED, BreakerReason.MAX_STEPS, None
                    )

                if (
                    self._config.compact_at_tokens is not None
                    and self.last_prompt_tokens >= self._config.compact_at_tokens
                    and self._can_compact()
                ):
                    if self._try_clear_stage() is None:
                        _, tripped_reason = self._try_summary_stage()
                        if tripped_reason is not None:
                            return self._build_result(
                                RunStatus.BREAKER_TRIPPED, tripped_reason, None
                            )

                cleared_this_step = False
                summarized_this_step = False
                while True:
                    try:
                        response = self._llm.complete(
                            messages=self.messages,
                            tools=self._tool_defs,
                            model=self._config.model,
                            temperature=self._config.temperature,
                            max_completion_tokens=self._config.max_completion_tokens,
                            parallel_tool_calls=False,
                        )
                        break
                    except ContextOverflowError:
                        if self._can_compact() and not cleared_this_step:
                            cleared_this_step = True
                            if self._try_clear_stage() is not None:
                                continue
                        if self._can_compact() and not summarized_this_step:
                            summarized_this_step = True
                            event, tripped_reason = self._try_summary_stage()
                            if tripped_reason is not None:
                                return self._build_result(
                                    RunStatus.BREAKER_TRIPPED, tripped_reason, None
                                )
                            if event is not None:
                                continue
                        return self._build_result(
                            RunStatus.BREAKER_TRIPPED,
                            BreakerReason.CONTEXT_OVERFLOW,
                            None,
                        )

                msg_start = len(self.messages)
                if response.usage is not None:
                    self.total_prompt_tokens += response.usage.prompt_tokens
                    self.total_completion_tokens += response.usage.completion_tokens
                    self.total_cached_prompt_tokens += response.usage.cached_prompt_tokens
                    self.last_prompt_tokens = response.usage.prompt_tokens

                if self._breaker is not None:
                    usage_verdict = self._breaker.record_llm_response(response.usage)
                    if usage_verdict.tripped:
                        self._record_turn(
                            LoopTurn(
                                step_index=self.step_index,
                                response=response,
                                tool_calls=list(response.tool_calls),
                                tool_results=[],
                                delta_messages=[],
                            )
                        )
                        return self._build_result(
                            RunStatus.BREAKER_TRIPPED, usage_verdict.reason, None
                        )

                if response.raw_tool_call_errors:
                    self.messages.append(
                        ChatMessage(role=MessageRole.ASSISTANT, content=response.content)
                    )
                    joined_errors = "; ".join(response.raw_tool_call_errors)
                    truncation_note = (
                        " (output truncated at token limit)"
                        if response.finish_reason == "length"
                        else ""
                    )
                    self.messages.append(
                        ChatMessage(
                            role=MessageRole.USER,
                            content=(
                                f"Malformed tool call JSON{truncation_note}: "
                                f"{joined_errors}. Retry with a smaller valid tool call."
                            ),
                        )
                    )
                    self._record_turn(
                        LoopTurn(
                            step_index=self.step_index,
                            response=response,
                            tool_calls=list(response.tool_calls),
                            tool_results=[],
                            delta_messages=self.messages[msg_start:],
                        )
                    )
                elif not response.tool_calls:
                    self.messages.append(
                        ChatMessage(role=MessageRole.ASSISTANT, content=response.content)
                    )
                    self._record_turn(
                        LoopTurn(
                            step_index=self.step_index,
                            response=response,
                            tool_calls=[],
                            tool_results=[],
                            delta_messages=self.messages[msg_start:],
                        )
                    )
                    self.step_index += 1
                    return self._build_result(
                        RunStatus.COMPLETED, None, response.content or ""
                    )
                else:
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
                        first_result = self._registry.execute(first_call, self._sandbox)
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

                    self.messages.append(
                        ChatMessage(
                            role=MessageRole.ASSISTANT,
                            content=response.content,
                            tool_calls=list(response.tool_calls),
                        )
                    )
                    for result in turn_results:
                        self.messages.append(
                            ChatMessage(
                                role=MessageRole.TOOL,
                                content=result.output,
                                tool_call_id=result.tool_call_id,
                                name=result.tool_name,
                            )
                        )
                    self._record_turn(
                        LoopTurn(
                            step_index=self.step_index,
                            response=response,
                            tool_calls=list(response.tool_calls),
                            tool_results=turn_results,
                            delta_messages=self.messages[msg_start:],
                        )
                    )
                    if self._breaker is not None:
                        tool_verdict = self._breaker.record_tool_result(first_result)
                        if tool_verdict.tripped:
                            self.step_index += 1
                            return self._build_result(
                                RunStatus.BREAKER_TRIPPED,
                                tool_verdict.reason,
                                None,
                            )

                self.step_index += 1
                prompt_steps += 1
        except KeyboardInterrupt:
            if self.messages and self.messages[-1].role == MessageRole.USER:
                self.messages.append(
                    ChatMessage(
                        role=MessageRole.ASSISTANT,
                        content="[interrupted by user]",
                    )
                )
            raise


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

    def start_session(self, *, system_prompt: str) -> AgentSession:
        registry = self._registry if self._registry is not None else build_default_registry()
        return AgentSession(
            system_prompt=system_prompt,
            llm=self._llm,
            sandbox=self._sandbox,
            registry=registry,
            config=self._config,
            post_tool_hook=self._post_tool_hook,
            breaker=self._breaker,
            on_turn=self._on_turn,
            on_compaction=self._on_compaction,
            policy=self._policy,
            approve_tool=self._approve_tool,
        )

    def run(self, *, system_prompt: str, user_prompt: str) -> AgentRunResult:
        return self.start_session(system_prompt=system_prompt).send(user_prompt)
