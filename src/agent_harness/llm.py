from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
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


class OpenAICompatibleClient:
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
