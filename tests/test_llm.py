"""Tests for thin LLM client layer, scripted player, and disk cache."""

from __future__ import annotations

from pathlib import Path

import pytest
from openai.types.chat import ChatCompletion

from agent_harness.llm import (
    DiskCachedLLMClient,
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


def test_disk_cached_llm_client_hits_and_misses_on_real_filesystem(tmp_path: Path) -> None:
    r1 = LLMResponse(
        content="first answer",
        usage=TokenUsage(prompt_tokens=15, completion_tokens=8),
        model="test-model",
    )
    r2 = LLMResponse(
        content="second answer",
        usage=TokenUsage(prompt_tokens=20, completion_tokens=9),
        model="test-model",
    )
    inner = ScriptedMockLLMClient([r1, r2], default_model="test-model")
    cached = DiskCachedLLMClient(inner, tmp_path)

    # First call is a cache miss and writes one JSON artifact to disk.
    out1 = cached.complete(_sample_messages(), _sample_tools(), model="test-model", temperature=0.0)
    assert out1.content == "first answer"
    assert cached.misses == 1
    assert cached.hits == 0
    cache_files = list(tmp_path.glob("*.json"))
    assert len(cache_files) == 1

    # Fresh DiskCachedLLMClient with an empty underlying client proves disk reload works.
    cold_loader = DiskCachedLLMClient(ScriptedMockLLMClient([]), tmp_path)
    reloaded = cold_loader.complete(
        _sample_messages(), _sample_tools(), model="test-model", temperature=0.0
    )
    assert reloaded == out1
    assert cold_loader.hits == 1
    assert cold_loader.misses == 0

    # Changing temperature or sampling/tool settings creates new cache keys.
    out2 = cached.complete(_sample_messages(), _sample_tools(), model="test-model", temperature=0.5)
    assert out2.content == "second answer"
    assert cached.misses == 2
    assert len(list(tmp_path.glob("*.json"))) == 2

    inner_params = ScriptedMockLLMClient([r1, r2], default_model="test-model")
    cached_params = DiskCachedLLMClient(inner_params, tmp_path)
    cached_params.complete(
        _sample_messages(),
        _sample_tools(),
        model="test-model",
        temperature=0.0,
        max_completion_tokens=256,
        parallel_tool_calls=False,
    )
    cached_params.complete(
        _sample_messages(),
        _sample_tools(),
        model="test-model",
        temperature=0.0,
        max_completion_tokens=512,
        parallel_tool_calls=False,
    )
    assert cached_params.misses == 2
    assert len(list(tmp_path.glob("*.json"))) == 4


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
