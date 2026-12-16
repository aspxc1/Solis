from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import httpx
import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)
from openai.types.chat import ChatCompletion

from agent_harness.llm import (
    ContextOverflowError,
    LLMRequestError,
    LLMTimeoutError,
    OpenAICompatibleClient,
    ScriptedMockLLMClient,
    _parse_completion,
    _serialize_messages,
    _serialize_tools,
)
from agent_harness.types import (
    ChatMessage,
    LLMResponse,
    MessageRole,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)


def _sample_messages() -> list[ChatMessage]:
    return [
        ChatMessage(role=MessageRole.SYSTEM, content="You are a careful coding agent."),
        ChatMessage(role=MessageRole.USER, content="Fix the bug in app.py."),
    ]


def _sample_tools() -> list[ToolDefinition]:
    return [
        ToolDefinition(
            name="read_file",
            description="Read lines from a workspace file.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        )
    ]


def test_scripted_mock_llm_client_playback_errors_and_exhaustion() -> None:
    r1 = LLMResponse(
        content=None,
        tool_calls=[ToolCall(id="tc-1", name="read_file", arguments={"path": "app.py"})],
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
    )
    client = ScriptedMockLLMClient([r1, ValueError("simulated api error")], default_model="mock-v1")

    first = client.complete(_sample_messages(), _sample_tools())
    assert first.model == "mock-v1"
    assert first.tool_calls[0].name == "read_file"
    assert len(client.calls) == 1

    with pytest.raises(ValueError, match="simulated api error"):
        client.complete(_sample_messages())

    with pytest.raises(RuntimeError, match="exhausted"):
        client.complete(_sample_messages())


def test_serialize_messages_and_tools_wire_format() -> None:
    tc = ToolCall(id="call-9", name="read_file", arguments={"path": "main.py", "start_line": 1})
    msgs = [
        ChatMessage(role=MessageRole.SYSTEM, content="sys"),
        ChatMessage(role=MessageRole.USER, content="usr"),
        ChatMessage(role=MessageRole.ASSISTANT, content=None, tool_calls=[tc]),
        ChatMessage(role=MessageRole.TOOL, content="line1", tool_call_id="call-9"),
    ]
    wire_msgs = _serialize_messages(msgs)
    assert wire_msgs[0] == {"role": "system", "content": "sys"}
    assert wire_msgs[2] == {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call-9",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": '{"path": "main.py", "start_line": 1}',
                },
            }
        ],
    }
    assert wire_msgs[3] == {"role": "tool", "tool_call_id": "call-9", "content": "line1"}

    wire_tools = _serialize_tools(_sample_tools())
    assert wire_tools[0]["type"] == "function"
    assert wire_tools[0]["function"]["name"] == "read_file"

    with pytest.raises(ValueError, match="tool_call_id"):
        _serialize_messages([ChatMessage(role=MessageRole.TOOL, content="orphan")])


def test_parse_completion_valid_and_malformed_tool_json() -> None:
    completion = ChatCompletion.model_validate(
        {
            "id": "chatcmpl-123",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "object": "chat.completion",
            "usage": {
                "prompt_tokens": 33,
                "completion_tokens": 12,
                "total_tokens": 45,
                "prompt_tokens_details": {"cached_tokens": 16},
            },
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-ok",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "app.py"}',
                                },
                            },
                            {
                                "id": "call-bad-json",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": '{"path": "app.py",',
                                },
                            },
                            {
                                "id": "call-non-dict",
                                "type": "function",
                                "function": {
                                    "name": "run_tests",
                                    "arguments": "[1, 2, 3]",
                                },
                            },
                        ],
                    },
                }
            ],
        }
    )

    parsed = _parse_completion(completion, latency_ms=42.0)
    assert parsed.model == "gpt-4o-mini"
    assert parsed.finish_reason == "tool_calls"
    assert parsed.usage is not None
    assert parsed.usage.prompt_tokens == 33
    assert parsed.usage.completion_tokens == 12
    assert parsed.usage.cached_prompt_tokens == 16
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].id == "call-ok"
    assert parsed.tool_calls[0].arguments == {"path": "app.py"}
    assert len(parsed.raw_tool_call_errors) == 2
    assert "Malformed JSON arguments" in parsed.raw_tool_call_errors[0]
    assert "must decode to a JSON object" in parsed.raw_tool_call_errors[1]

    empty_choices = ChatCompletion.model_validate(
        {
            "id": "chatcmpl-empty",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "object": "chat.completion",
            "choices": [],
        }
    )
    with pytest.raises(ValueError, match="no choices"):
        _parse_completion(empty_choices, latency_ms=1.0)

    no_usage = ChatCompletion.model_validate(
        {
            "id": "chatcmpl-nousage",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "object": "chat.completion",
            "usage": None,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "length",
                    "message": {"role": "assistant", "content": "partial"},
                }
            ],
        }
    )
    parsed_no_usage = _parse_completion(no_usage, latency_ms=5.0)
    assert parsed_no_usage.usage is None
    assert parsed_no_usage.finish_reason == "length"


def test_openai_compatible_client_instantiation() -> None:
    client = OpenAICompatibleClient(
        model="llama3.2",
        api_key="ollama",
        base_url="http://localhost:11434/v1",
        timeout=15.0,
    )
    assert client.default_model == "llama3.2"
    assert client.max_retries == 3
    assert client._client.max_retries == 0


def _dummy_completion(content: str = "ok") -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-test",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "object": "chat.completion",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
        }
    )


def _dummy_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.example.com/v1/chat/completions")


def _status_response(status_code: int, *, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(status_code, headers=headers, request=_dummy_request())


class _FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _FakeCompletions:
    def __init__(
        self,
        outcomes: Sequence[ChatCompletion | Exception],
        *,
        on_attempt: _FakeClock | None = None,
        step_per_attempt_s: float = 0.0,
    ) -> None:
        self._outcomes = list(outcomes)
        self._on_attempt = on_attempt
        self._step_per_attempt_s = step_per_attempt_s
        self.timeouts: list[float | None] = []

    def create(self, **kwargs: Any) -> ChatCompletion:
        self.timeouts.append(kwargs.get("timeout"))
        if self._on_attempt is not None and self._step_per_attempt_s > 0:
            self._on_attempt.now += self._step_per_attempt_s
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeOpenAI:
    def __init__(self, completions: _FakeCompletions) -> None:
        class _Chat:
            def __init__(self, comp: _FakeCompletions) -> None:
                self.completions = comp

        self.chat = _Chat(completions)


@pytest.mark.parametrize(
    ("error", "expected_sleep"),
    [
        (
            RateLimitError(
                "rate limit",
                response=_status_response(429, headers={"retry-after": "2.5"}),
                body=None,
            ),
            2.5,
        ),
        (
            InternalServerError("server error", response=_status_response(500), body=None),
            1.0,
        ),
        (APITimeoutError(request=_dummy_request()), 1.0),
        (APIConnectionError(request=_dummy_request()), 1.0),
    ],
)
def test_openai_client_retries_transient_errors_and_succeeds(
    error: Exception,
    expected_sleep: float,
) -> None:
    clock = _FakeClock()
    completions = _FakeCompletions([error, _dummy_completion("recovered")])
    client = OpenAICompatibleClient(
        model="gpt-4o-mini",
        client=cast(OpenAI, _FakeOpenAI(completions)),
        clock=clock,
        sleep=clock.sleep,
        jitter_fn=lambda: 1.0,
    )

    res = client.complete(_sample_messages())
    assert res.content == "recovered"
    assert client.total_retries == 1
    assert clock.sleeps == [expected_sleep]


@pytest.mark.parametrize(
    ("error_factory", "expected_status"),
    [
        (
            lambda: AuthenticationError(
                "bad key", response=_status_response(401), body=None
            ),
            401,
        ),
        (
            lambda: PermissionDeniedError(
                "forbidden", response=_status_response(403), body=None
            ),
            403,
        ),
        (
            lambda: BadRequestError(
                "invalid param", response=_status_response(400), body=None
            ),
            400,
        ),
    ],
)
def test_openai_client_fails_fast_on_non_retryable_status(
    error_factory: Any,
    expected_status: int,
) -> None:
    clock = _FakeClock()
    completions = _FakeCompletions([error_factory(), _dummy_completion("unreachable")])
    client = OpenAICompatibleClient(
        model="gpt-4o-mini",
        client=cast(OpenAI, _FakeOpenAI(completions)),
        clock=clock,
        sleep=clock.sleep,
    )

    with pytest.raises(LLMRequestError) as exc_info:
        client.complete(_sample_messages())

    assert exc_info.value.status_code == expected_status
    assert exc_info.value.attempts == 1
    assert client.total_retries == 0
    assert clock.sleeps == []


@pytest.mark.parametrize(
    ("message", "body"),
    [
        ("This model's maximum context length is 8192 tokens.", None),
        ("Bad request", {"code": "context_length_exceeded"}),
        ("Bad request", {"error": {"code": "context_length_exceeded"}}),
    ],
)
def test_openai_client_detects_context_overflow_without_retrying(
    message: str,
    body: dict[str, Any] | None,
) -> None:
    clock = _FakeClock()
    err = BadRequestError(message, response=_status_response(400), body=body)
    completions = _FakeCompletions([err])
    client = OpenAICompatibleClient(
        model="gpt-4o-mini",
        client=cast(OpenAI, _FakeOpenAI(completions)),
        clock=clock,
        sleep=clock.sleep,
    )

    with pytest.raises(ContextOverflowError):
        client.complete(_sample_messages())

    assert client.total_retries == 0
    assert clock.sleeps == []


def test_openai_client_enforces_request_deadline_and_exhaustion() -> None:
    clock = _FakeClock()
    timeout_err = APITimeoutError(request=_dummy_request())
    completions_timeout = _FakeCompletions(
        [timeout_err, timeout_err, _dummy_completion("late")],
        on_attempt=clock,
        step_per_attempt_s=4.0,
    )
    bounded_client = OpenAICompatibleClient(
        model="gpt-4o-mini",
        timeout=50.0,
        max_retries=3,
        request_deadline_s=10.0,
        backoff_base_s=1.0,
        client=cast(OpenAI, _FakeOpenAI(completions_timeout)),
        clock=clock,
        sleep=clock.sleep,
        jitter_fn=lambda: 1.0,
    )

    with pytest.raises(LLMTimeoutError, match="deadline"):
        bounded_client.complete(_sample_messages())

    assert completions_timeout.timeouts == [10.0, 5.0]
    assert clock.sleeps == [1.0]

    clock2 = _FakeClock()
    completions_5xx = _FakeCompletions(
        [
            InternalServerError("down", response=_status_response(503), body=None),
            InternalServerError("down", response=_status_response(503), body=None),
            InternalServerError("down", response=_status_response(503), body=None),
        ]
    )
    exhausted_client = OpenAICompatibleClient(
        model="gpt-4o-mini",
        max_retries=2,
        backoff_base_s=0.5,
        client=cast(OpenAI, _FakeOpenAI(completions_5xx)),
        clock=clock2,
        sleep=clock2.sleep,
        jitter_fn=lambda: 1.0,
    )

    with pytest.raises(LLMRequestError) as exc_info:
        exhausted_client.complete(_sample_messages())

    assert exc_info.value.status_code == 503
    assert exc_info.value.attempts == 3
    assert clock2.sleeps == [0.5, 1.0]
