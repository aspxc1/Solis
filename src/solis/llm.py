from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Protocol

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    OpenAIError,
    RateLimitError,
    omit,
)
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageParam,
    ChatCompletionMessageToolCallParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionToolUnionParam,
    ChatCompletionUserMessageParam,
)

from solis.types import (
    ChatMessage,
    LLMResponse,
    MessageRole,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)


class LLMClient(Protocol):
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
        ...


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


def _serialize_messages(messages: Sequence[ChatMessage]) -> list[ChatCompletionMessageParam]:
    wire_messages: list[ChatCompletionMessageParam] = []
    for msg in messages:
        if msg.role == MessageRole.SYSTEM:
            sys_param: ChatCompletionSystemMessageParam = {
                "role": "system",
                "content": msg.content or "",
            }
            if msg.name is not None:
                sys_param["name"] = msg.name
            wire_messages.append(sys_param)
        elif msg.role == MessageRole.USER:
            user_param: ChatCompletionUserMessageParam = {
                "role": "user",
                "content": msg.content or "",
            }
            if msg.name is not None:
                user_param["name"] = msg.name
            wire_messages.append(user_param)
        elif msg.role == MessageRole.ASSISTANT:
            assistant_param: ChatCompletionAssistantMessageParam = {"role": "assistant"}
            if msg.content is not None:
                assistant_param["content"] = msg.content
            if msg.tool_calls:
                wire_calls: list[ChatCompletionMessageToolCallParam] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, sort_keys=True),
                        },
                    }
                    for tc in msg.tool_calls
                ]
                assistant_param["tool_calls"] = wire_calls
            if msg.name is not None:
                assistant_param["name"] = msg.name
            wire_messages.append(assistant_param)
        elif msg.role == MessageRole.TOOL:
            if not msg.tool_call_id:
                raise ValueError("TOOL ChatMessage requires a non-empty tool_call_id")
            tool_param: ChatCompletionToolMessageParam = {
                "role": "tool",
                "tool_call_id": msg.tool_call_id,
                "content": msg.content or "",
            }
            wire_messages.append(tool_param)
    return wire_messages


def _serialize_tools(tools: Sequence[ToolDefinition]) -> list[ChatCompletionToolUnionParam]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in tools
    ]


def _parse_completion(completion: ChatCompletion, latency_ms: float) -> LLMResponse:
    if not completion.choices:
        raise ValueError("LLM completion response contained no choices")

    message = completion.choices[0].message
    parsed_calls: list[ToolCall] = []
    tool_errors: list[str] = []

    for raw_call in message.tool_calls or []:
        if not isinstance(raw_call, ChatCompletionMessageFunctionToolCall):
            tool_errors.append(f"Unsupported non-function tool call id={raw_call.id!r}")
            continue
        raw_args = raw_call.function.arguments or "{}"
        try:
            decoded = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            tool_errors.append(
                f"Malformed JSON arguments for tool {raw_call.function.name!r} "
                f"(id={raw_call.id!r}): {exc}"
            )
            continue
        if not isinstance(decoded, dict):
            tool_errors.append(
                f"Tool {raw_call.function.name!r} arguments must decode to a JSON object, "
                f"got {type(decoded).__name__}"
            )
            continue
        parsed_calls.append(
            ToolCall(
                id=raw_call.id,
                name=raw_call.function.name,
                arguments=decoded,
            )
        )

    usage: TokenUsage | None = None
    if completion.usage is not None:
        details = completion.usage.prompt_tokens_details
        cached_raw = details.cached_tokens if details is not None else None
        cached_tokens = max(0, cached_raw) if isinstance(cached_raw, int) else 0
        usage = TokenUsage(
            prompt_tokens=max(0, completion.usage.prompt_tokens),
            completion_tokens=max(0, completion.usage.completion_tokens),
            cached_prompt_tokens=cached_tokens,
        )

    return LLMResponse(
        content=message.content,
        tool_calls=parsed_calls,
        usage=usage,
        finish_reason=completion.choices[0].finish_reason,
        latency_ms=latency_ms,
        model=completion.model,
        raw_tool_call_errors=tool_errors,
    )


_CONTEXT_OVERFLOW_PHRASES = (
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "prompt is too long",
    "input is too long",
    "too many tokens",
)


class LLMError(RuntimeError):
    pass


class ContextOverflowError(LLMError):
    pass


class LLMTimeoutError(LLMError):
    pass


class LLMRequestError(LLMError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        attempts: int = 1,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.attempts = attempts


def _is_context_overflow(exc: APIStatusError) -> bool:
    if exc.status_code not in (400, 413, 422):
        return False
    if exc.code == "context_length_exceeded":
        return True
    if isinstance(exc.body, dict):
        if exc.body.get("code") == "context_length_exceeded":
            return True
        nested = exc.body.get("error")
        if isinstance(nested, dict) and nested.get("code") == "context_length_exceeded":
            return True
    lowered = str(exc).lower()
    for phrase in _CONTEXT_OVERFLOW_PHRASES:
        if phrase in lowered:
            return True
    return False


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in (408, 429) or exc.status_code >= 500
    return False


def _parse_retry_after(exc: Exception) -> float | None:
    if not isinstance(exc, APIStatusError) or exc.response is None:
        return None
    raw = exc.response.headers.get("retry-after")
    if not raw:
        return None
    stripped = raw.strip()
    try:
        seconds = float(stripped)
        if seconds >= 0:
            return seconds
        return None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(stripped)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return max(0.0, (dt - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError):
        return None


def _compute_backoff(
    attempt: int,
    *,
    base_delay_s: float,
    max_delay_s: float,
    retry_after_s: float | None,
    jitter_fn: Callable[[], float],
) -> float:
    if retry_after_s is not None:
        return max(0.0, retry_after_s)
    exp_delay = min(max_delay_s, base_delay_s * (2.0**attempt))
    jitter = max(0.0, min(1.0, jitter_fn()))
    return float(exp_delay * (0.5 + 0.5 * jitter))


class OpenAICompatibleClient:
    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        request_deadline_s: float | None = 180.0,
        backoff_base_s: float = 1.0,
        backoff_max_s: float = 30.0,
        client: OpenAI | None = None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
        jitter_fn: Callable[[], float] | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout}")
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        if request_deadline_s is not None and request_deadline_s <= 0:
            raise ValueError(
                f"request_deadline_s must be > 0 or None, got {request_deadline_s}"
            )
        if backoff_base_s < 0:
            raise ValueError(f"backoff_base_s must be >= 0, got {backoff_base_s}")
        if backoff_max_s < 0:
            raise ValueError(f"backoff_max_s must be >= 0, got {backoff_max_s}")

        self.default_model = model
        self.max_retries = max_retries
        self.total_retries = 0
        self._timeout = timeout
        self._request_deadline_s = request_deadline_s
        self._backoff_base_s = backoff_base_s
        self._backoff_max_s = backoff_max_s
        self._clock = clock if clock is not None else time.monotonic
        self._sleep = sleep if sleep is not None else time.sleep
        self._jitter_fn = jitter_fn if jitter_fn is not None else random.random
        self._client = (
            client
            if client is not None
            else OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout,
                max_retries=0,
            )
        )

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
        resolved_model = model or self.default_model
        wire_messages = _serialize_messages(messages)
        wire_tools = _serialize_tools(tools) if tools else omit

        started = self._clock()
        deadline = (
            started + self._request_deadline_s
            if self._request_deadline_s is not None
            else None
        )

        for attempt in range(self.max_retries + 1):
            attempt_timeout = self._timeout
            if deadline is not None:
                remaining = deadline - self._clock()
                if remaining <= 0:
                    raise LLMTimeoutError(
                        f"LLM request exceeded {self._request_deadline_s}s deadline"
                    )
                attempt_timeout = min(self._timeout, remaining)

            try:
                completion = self._client.chat.completions.create(
                    model=resolved_model,
                    messages=wire_messages,
                    tools=wire_tools,
                    temperature=temperature,
                    max_completion_tokens=(
                        max_completion_tokens if max_completion_tokens is not None else omit
                    ),
                    parallel_tool_calls=(
                        parallel_tool_calls if parallel_tool_calls is not None else omit
                    ),
                    timeout=attempt_timeout,
                )
                latency_ms = max(0.0, (self._clock() - started) * 1000.0)
                return _parse_completion(completion, latency_ms)
            except Exception as exc:
                if isinstance(exc, APIStatusError) and _is_context_overflow(exc):
                    raise ContextOverflowError(
                        f"Context window exceeded: {exc.message}"
                    ) from exc

                if _is_retryable_error(exc):
                    if attempt >= self.max_retries:
                        if isinstance(exc, APITimeoutError):
                            raise LLMTimeoutError(
                                f"LLM request timed out after {attempt + 1} attempts"
                            ) from exc
                        status_code = (
                            exc.status_code if isinstance(exc, APIStatusError) else None
                        )
                        raise LLMRequestError(
                            f"LLM request failed after {attempt + 1} attempts: {exc}",
                            status_code=status_code,
                            attempts=attempt + 1,
                        ) from exc

                    delay = _compute_backoff(
                        attempt,
                        base_delay_s=self._backoff_base_s,
                        max_delay_s=self._backoff_max_s,
                        retry_after_s=_parse_retry_after(exc),
                        jitter_fn=self._jitter_fn,
                    )
                    if deadline is not None:
                        remaining_now = deadline - self._clock()
                        if remaining_now <= 0 or delay >= remaining_now:
                            raise LLMTimeoutError(
                                f"LLM request deadline ({self._request_deadline_s}s) "
                                "reached before retry backoff"
                            ) from exc

                    self.total_retries += 1
                    if delay > 0:
                        self._sleep(delay)
                    continue

                if isinstance(exc, APIStatusError):
                    raise LLMRequestError(
                        f"LLM API error ({exc.status_code}): {exc.message}",
                        status_code=exc.status_code,
                        attempts=attempt + 1,
                    ) from exc
                if isinstance(exc, OpenAIError):
                    raise LLMRequestError(
                        f"LLM client error: {exc}",
                        attempts=attempt + 1,
                    ) from exc
                raise

        raise LLMRequestError("LLM request failed unexpectedly")
