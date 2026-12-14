"""Thin provider-agnostic LLM client protocol, mock player, and disk cache."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from openai import OpenAI, omit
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

from agent_harness.types import (
    ChatMessage,
    LLMResponse,
    MessageRole,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)


class LLMClient(Protocol):
    """Minimal synchronous chat-completion interface with tool-calling support."""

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
        """Request a single completion turn from the model."""
        ...


@dataclass(frozen=True, slots=True)
class CallRecord:
    """Recorded invocation captured by ScriptedMockLLMClient."""

    messages: list[ChatMessage]
    tools: list[ToolDefinition] | None
    model: str | None
    temperature: float
    max_completion_tokens: int | None = None
    parallel_tool_calls: bool | None = None


class ScriptedMockLLMClient:
    """Deterministic LLM mock that replays a scripted sequence of responses or errors."""

    def __init__(
        self,
        responses: Sequence[LLMResponse | Exception],
        *,
        default_model: str = "mock-model",
    ) -> None:
        self._responses: list[LLMResponse | Exception] = list(responses)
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
        if isinstance(item, Exception):
            raise item

        resolved_model = item.model or model or self.default_model
        return item.model_copy(update={"model": resolved_model})


def _serialize_messages(messages: Sequence[ChatMessage]) -> list[ChatCompletionMessageParam]:
    """Convert internal ChatMessage schemas to OpenAI wire-format message dictionaries."""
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
    """Convert ToolDefinition schemas to OpenAI function-tool declarations."""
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
    """Parse an OpenAI ChatCompletion object into an LLMResponse, isolating bad tool JSON."""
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


class OpenAICompatibleClient:
    """Thin chat-completion client compatible with OpenAI, OpenRouter, Groq, and Ollama."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 0,
        client: OpenAI | None = None,
    ) -> None:
        self.default_model = model
        self.max_retries = max_retries
        self._client = (
            client
            if client is not None
            else OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout,
                max_retries=max_retries,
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

        started = time.perf_counter()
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
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        return _parse_completion(completion, latency_ms)


class DiskCachedLLMClient:
    """Deterministic SHA-256 disk response cache wrapping any LLMClient."""

    def __init__(
        self,
        inner: LLMClient,
        cache_dir: Path,
        *,
        default_model: str | None = None,
    ) -> None:
        self._inner = inner
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        inferred_default = getattr(inner, "default_model", "")
        self._default_model = default_model if default_model is not None else str(inferred_default)
        self.hits = 0
        self.misses = 0

    def _cache_key(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolDefinition] | None,
        model: str | None,
        temperature: float,
        max_completion_tokens: int | None = None,
        parallel_tool_calls: bool | None = None,
    ) -> str:
        payload = {
            "model": model if model is not None else self._default_model,
            "temperature": temperature,
            "max_completion_tokens": max_completion_tokens,
            "parallel_tool_calls": parallel_tool_calls,
            "messages": [msg.model_dump(mode="json") for msg in messages],
            "tools": [tool.model_dump(mode="json") for tool in tools] if tools else [],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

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
        digest = self._cache_key(
            messages,
            tools,
            model,
            temperature,
            max_completion_tokens,
            parallel_tool_calls,
        )
        cache_path = self._cache_dir / f"{digest}.json"
        if cache_path.exists():
            self.hits += 1
            return LLMResponse.model_validate_json(cache_path.read_text(encoding="utf-8"))

        self.misses += 1
        response = self._inner.complete(
            messages,
            tools,
            model=model,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            parallel_tool_calls=parallel_tool_calls,
        )
        serialized = response.model_dump_json(indent=2)

        fd, tmp_name = tempfile.mkstemp(prefix=f"{digest}.", suffix=".tmp", dir=self._cache_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
            os.replace(tmp_name, cache_path)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        return response
