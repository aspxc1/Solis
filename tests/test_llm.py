from __future__ import annotations

import pytest
from openai.types.chat import ChatCompletion

from agent_harness.llm import (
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
    assert client.max_retries == 0
    assert client._client.max_retries == 0
