from __future__ import annotations

from agent_harness.llm import ContextOverflowError, ScriptedMockLLMClient
from agent_harness.runtime.agent_loop import AgentLoop, AgentLoopConfig
from agent_harness.runtime.breakers import CircuitBreaker
from agent_harness.runtime.compaction import (
    CLEARED_TOOL_OUTPUT,
    COMPACTION_SUMMARY_PREFIX,
    CompactionEvent,
    clear_old_tool_outputs,
    format_transcript_for_summary,
    summarize_older_turns,
)
from agent_harness.runtime.sandbox import InMemoryFakeSandbox
from agent_harness.types import (
    BreakerConfig,
    BreakerReason,
    ChatMessage,
    LLMResponse,
    MessageRole,
    RunStatus,
    TokenUsage,
    ToolCall,
)


def _sample_messages() -> list[ChatMessage]:
    big_old = "A" * 700
    small_old = "ok"
    big_recent = "B" * 700
    return [
        ChatMessage(role=MessageRole.SYSTEM, content="sys"),
        ChatMessage(role=MessageRole.USER, content="goal"),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=[ToolCall(id="t0", name="read_file", arguments={"path": "a.py"})],
        ),
        ChatMessage(role=MessageRole.TOOL, tool_call_id="t0", name="read_file", content=big_old),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=[ToolCall(id="t1", name="list_files", arguments={"path": "."})],
        ),
        ChatMessage(
            role=MessageRole.TOOL, tool_call_id="t1", name="list_files", content=small_old
        ),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=[ToolCall(id="t2", name="read_file", arguments={"path": "b.py"})],
        ),
        ChatMessage(
            role=MessageRole.TOOL, tool_call_id="t2", name="read_file", content=big_recent
        ),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=[ToolCall(id="t3", name="read_file", arguments={"path": "c.py"})],
        ),
        ChatMessage(
            role=MessageRole.TOOL, tool_call_id="t3", name="read_file", content=big_recent
        ),
    ]


def test_clear_old_tool_outputs_respects_turn_boundaries_and_idempotency() -> None:
    msgs = _sample_messages()
    cleared, count, saved = clear_old_tool_outputs(msgs, keep_recent_turns=2)
    assert count == 1
    assert saved == 700 - len(CLEARED_TOOL_OUTPUT)
    assert cleared[3].content == CLEARED_TOOL_OUTPUT
    assert cleared[5].content == "ok"
    assert cleared[7].content == "B" * 700
    assert cleared[9].content == "B" * 700

    again, count2, saved2 = clear_old_tool_outputs(cleared, keep_recent_turns=2)
    assert (count2, saved2) == (0, 0)
    assert again == cleared

    short_msgs = msgs[:6]
    untouched, short_count, short_saved = clear_old_tool_outputs(short_msgs, keep_recent_turns=2)
    assert (short_count, short_saved) == (0, 0)
    assert untouched == short_msgs


def test_format_transcript_and_summarize_older_turns() -> None:
    msgs = _sample_messages()
    msgs[2] = ChatMessage(
        role=MessageRole.ASSISTANT,
        tool_calls=[
            ToolCall(id="t0", name="write_file", arguments={"path": "a.py", "content": "X" * 2000})
        ],
    )
    transcript = format_transcript_for_summary(
        msgs[2:6],
        max_tool_chars=100,
        max_total_chars=300,
    )
    assert "[truncated]" in transcript
    assert len(transcript) <= 350

    llm = ScriptedMockLLMClient(
        [
            LLMResponse(
                content="Read a.py and listed root.",
                usage=TokenUsage(prompt_tokens=50, completion_tokens=10),
                latency_ms=120.0,
            ),
            LLMResponse(
                content="Rolled summary including b.py.",
                usage=TokenUsage(prompt_tokens=60, completion_tokens=12),
                latency_ms=130.0,
            ),
            ContextOverflowError("too big"),
            LLMResponse(content="   "),
        ]
    )
    res1 = summarize_older_turns(msgs, llm, keep_recent_turns=2, model="mini-model")
    assert res1 is not None
    new_msgs, resp1, affected1, saved1 = res1
    assert affected1 == 4
    assert saved1 > 0
    assert resp1.model == "mini-model"
    assert llm.calls[0].model == "mini-model"
    assert llm.calls[0].tools is None
    assert new_msgs[0] == msgs[0]
    assert new_msgs[1] == msgs[1]
    assert new_msgs[2].role == MessageRole.USER
    assert (new_msgs[2].content or "").startswith(COMPACTION_SUMMARY_PREFIX)
    assert new_msgs[3:] == msgs[6:]

    res2 = summarize_older_turns(new_msgs, llm, keep_recent_turns=1)
    assert res2 is not None
    rolled_msgs, _, _, _ = res2
    assert "Read a.py and listed root." in (llm.calls[1].messages[1].content or "")
    assert "Rolled summary including b.py." in (rolled_msgs[2].content or "")

    assert summarize_older_turns(msgs[:6], llm, keep_recent_turns=2) is None
    assert summarize_older_turns(msgs, llm, keep_recent_turns=2) is None
    assert summarize_older_turns(msgs, llm, keep_recent_turns=2) is None


def test_agent_loop_proactive_two_stage_compaction_and_token_accounting() -> None:
    big_content = "line\n" * 200
    events: list[CompactionEvent] = []
    llm = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="c0", name="read_file", arguments={"path": "big.txt"})],
                usage=TokenUsage(prompt_tokens=100, completion_tokens=10),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "small.txt"})],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=10),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c2", name="read_file", arguments={"path": "small.txt"})],
                usage=TokenUsage(prompt_tokens=300, completion_tokens=10),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c3", name="read_file", arguments={"path": "small.txt"})],
                usage=TokenUsage(prompt_tokens=500, completion_tokens=10),
            ),
            # Trigger Stage 2 on turn 4 (nothing large left to clear).
            LLMResponse(
                content="Read big.txt and small.txt.",
                usage=TokenUsage(prompt_tokens=80, completion_tokens=20),
                latency_ms=250.0,
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c4", name="finish", arguments={"summary": "Done"})],
                usage=TokenUsage(prompt_tokens=150, completion_tokens=10),
            ),
        ]
    )
    with InMemoryFakeSandbox(
        initial_files={"big.txt": big_content.encode(), "small.txt": b"tiny\n"}
    ) as sb:
        result = AgentLoop(
            llm=llm,
            sandbox=sb,
            config=AgentLoopConfig(
                model="main-model",
                compact_at_tokens=300,
                keep_recent_turns=2,
                compaction_model="summarizer-model",
            ),
            on_compaction=events.append,
        ).run(system_prompt="sys", user_prompt="go")

    assert result.status == RunStatus.COMPLETED
    assert [e.stage for e in events] == ["tool_clear", "summary"]
    assert events[0].before_step_index == 3
    assert events[0].affected_messages == 1
    assert events[1].before_step_index == 4
    assert events[1].prompt_tokens == 80
    assert events[1].completion_tokens == 20
    assert llm.calls[4].model == "summarizer-model"
    assert len(result.turns) == 5
    assert [t.step_index for t in result.turns] == [0, 1, 2, 3, 4]
    assert result.total_prompt_tokens == 100 + 200 + 300 + 500 + 80 + 150
    assert result.total_completion_tokens == 10 + 10 + 10 + 10 + 20 + 10
    assert "200: line" in result.turns[0].tool_results[0].output


def test_agent_loop_reactive_overflow_escalates_and_stops_on_unshrinkable() -> None:
    big_content = "data\n" * 200
    events_ok: list[CompactionEvent] = []
    llm_ok = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="c0", name="read_file", arguments={"path": "big.txt"})]
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "small.txt"})]
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c2", name="read_file", arguments={"path": "small.txt"})]
            ),
            ContextOverflowError("overflow 1"),
            ContextOverflowError("overflow 2 after clear"),
            LLMResponse(content="Read big.txt and small.txt."),
            LLMResponse(
                tool_calls=[ToolCall(id="c3", name="finish", arguments={"summary": "Recovered"})]
            ),
        ]
    )
    with InMemoryFakeSandbox(
        initial_files={"big.txt": big_content.encode(), "small.txt": b"hi\n"}
    ) as sb:
        res_ok = AgentLoop(
            llm=llm_ok,
            sandbox=sb,
            config=AgentLoopConfig(keep_recent_turns=2),
            on_compaction=events_ok.append,
        ).run(system_prompt="sys", user_prompt="go")

    assert res_ok.status == RunStatus.COMPLETED
    assert [e.stage for e in events_ok] == ["tool_clear", "summary"]

    llm_stuck = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="c0", name="read_file", arguments={"path": "big.txt"})]
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "small.txt"})]
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c2", name="read_file", arguments={"path": "small.txt"})]
            ),
            ContextOverflowError("still overflow 1"),
            ContextOverflowError("still overflow 2"),
            LLMResponse(content="Summary"),
            ContextOverflowError("still overflow 3"),
        ]
    )
    with InMemoryFakeSandbox(
        initial_files={"big.txt": big_content.encode(), "small.txt": b"hi\n"}
    ) as sb:
        res_stuck = AgentLoop(
            llm=llm_stuck,
            sandbox=sb,
            config=AgentLoopConfig(keep_recent_turns=2),
        ).run(system_prompt="sys", user_prompt="go")

    assert res_stuck.status == RunStatus.BREAKER_TRIPPED
    assert res_stuck.breaker_reason == BreakerReason.CONTEXT_OVERFLOW

    llm_cap = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="c0", name="read_file", arguments={"path": "big.txt"})]
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "small.txt"})]
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c2", name="read_file", arguments={"path": "small.txt"})]
            ),
            ContextOverflowError("overflow 1"),
            ContextOverflowError("overflow 2"),
        ]
    )
    with InMemoryFakeSandbox(
        initial_files={"big.txt": big_content.encode(), "small.txt": b"hi\n"}
    ) as sb:
        res_cap = AgentLoop(
            llm=llm_cap,
            sandbox=sb,
            config=AgentLoopConfig(keep_recent_turns=2, max_compactions=1),
        ).run(system_prompt="sys", user_prompt="go")

    assert res_cap.status == RunStatus.BREAKER_TRIPPED
    assert res_cap.breaker_reason == BreakerReason.CONTEXT_OVERFLOW
    assert len(res_cap.compactions) == 1

    llm_token_cap = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="c0", name="read_file", arguments={"path": "small.txt"})],
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "small.txt"})],
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c2", name="read_file", arguments={"path": "small.txt"})],
                usage=TokenUsage(prompt_tokens=50, completion_tokens=5),
            ),
            LLMResponse(
                content="Summary",
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20),
            ),
        ]
    )
    with InMemoryFakeSandbox(initial_files={"small.txt": b"hi\n"}) as sb:
        res_tok = AgentLoop(
            llm=llm_token_cap,
            sandbox=sb,
            config=AgentLoopConfig(compact_at_tokens=50, keep_recent_turns=2),
            breaker=CircuitBreaker(BreakerConfig(max_tokens=150)),
        ).run(system_prompt="sys", user_prompt="go")

    assert res_tok.status == RunStatus.BREAKER_TRIPPED
    assert res_tok.breaker_reason == BreakerReason.TOKEN_LIMIT_EXCEEDED
