from __future__ import annotations

import pytest

from agent_harness.llm import ScriptedMockLLMClient
from agent_harness.runtime.agent_loop import AgentLoop
from agent_harness.runtime.breakers import CircuitBreaker
from agent_harness.runtime.sandbox import InMemoryFakeSandbox
from agent_harness.types import (
    BreakerConfig,
    BreakerReason,
    LLMResponse,
    RunStatus,
    TokenUsage,
    ToolCall,
    ToolResult,
)


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_circuit_breaker_default_opt_in_caps_do_not_trip() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(clock=clock)

    assert breaker.check_before_step(500).tripped is False
    clock.advance(50_000.0)
    assert (
        breaker.record_llm_response(
            TokenUsage(prompt_tokens=500_000, completion_tokens=500_000),
        ).tripped
        is False
    )
    assert breaker.total_tokens == 1_000_000
    assert breaker.check_before_step(501).tripped is False

    err = ToolResult(tool_call_id="c1", tool_name="read_file", output="err", is_error=True)
    ok = ToolResult(tool_call_id="c2", tool_name="read_file", output="ok", is_error=False)
    for _ in range(3):
        assert breaker.record_tool_result(err).tripped is False
    assert breaker.record_tool_result(ok).tripped is False
    assert breaker.consecutive_tool_errors == 0

    for _ in range(3):
        assert breaker.record_tool_result(err).tripped is False
    verdict = breaker.record_tool_result(err)
    assert verdict.tripped is True
    assert verdict.reason == BreakerReason.CONSECUTIVE_TOOL_ERRORS


@pytest.mark.parametrize(
    ("config", "advance_s", "usage", "step_index", "expected_reason"),
    [
        (BreakerConfig(max_steps=3), 0.0, None, 3, BreakerReason.MAX_STEPS),
        (BreakerConfig(max_wall_time_s=10.0), 10.0, None, 0, BreakerReason.WALL_TIME_EXCEEDED),
        (
            BreakerConfig(max_tokens=100),
            0.0,
            TokenUsage(prompt_tokens=60, completion_tokens=40),
            1,
            BreakerReason.TOKEN_LIMIT_EXCEEDED,
        ),
    ],
)
def test_circuit_breaker_before_step_caps(
    config: BreakerConfig,
    advance_s: float,
    usage: TokenUsage | None,
    step_index: int,
    expected_reason: BreakerReason,
) -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(config=config, clock=clock)
    if usage is not None:
        breaker.record_llm_response(usage)
    if advance_s > 0.0:
        clock.advance(advance_s)

    verdict = breaker.check_before_step(step_index)
    assert verdict.tripped is True
    assert verdict.reason == expected_reason


@pytest.mark.parametrize(
    ("config", "advance_s", "usage", "expected_reason"),
    [
        (
            BreakerConfig(max_tokens=100),
            0.0,
            TokenUsage(prompt_tokens=60, completion_tokens=40),
            BreakerReason.TOKEN_LIMIT_EXCEEDED,
        ),
        (
            BreakerConfig(max_wall_time_s=5.0),
            5.0,
            TokenUsage(prompt_tokens=10, completion_tokens=5),
            BreakerReason.WALL_TIME_EXCEEDED,
        ),
    ],
)
def test_circuit_breaker_record_llm_response_trips_caps(
    config: BreakerConfig,
    advance_s: float,
    usage: TokenUsage,
    expected_reason: BreakerReason,
) -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(config=config, clock=clock)
    assert breaker.record_llm_response(None).tripped is False

    if advance_s > 0.0:
        clock.advance(advance_s)

    verdict = breaker.record_llm_response(usage)
    assert verdict.tripped is True
    assert verdict.reason == expected_reason


@pytest.mark.parametrize(
    ("config", "responses", "advance_on_llm", "expected_reason"),
    [
        (
            BreakerConfig(max_steps=1),
            [
                LLMResponse(
                    model="gpt-4o-mini",
                    tool_calls=[ToolCall(id="t1", name="list_files", arguments={"path": "."})],
                )
            ],
            False,
            BreakerReason.MAX_STEPS,
        ),
        (
            BreakerConfig(max_tokens=50),
            [
                LLMResponse(
                    model="gpt-4o-mini",
                    tool_calls=[ToolCall(id="t1", name="list_files", arguments={"path": "."})],
                    usage=TokenUsage(prompt_tokens=30, completion_tokens=20),
                )
            ],
            False,
            BreakerReason.TOKEN_LIMIT_EXCEEDED,
        ),
        (
            BreakerConfig(max_wall_time_s=5.0),
            [
                LLMResponse(
                    model="gpt-4o-mini",
                    tool_calls=[ToolCall(id="t1", name="list_files", arguments={"path": "."})],
                )
            ],
            True,
            BreakerReason.WALL_TIME_EXCEEDED,
        ),
        (
            BreakerConfig(max_consecutive_tool_errors=2),
            [
                LLMResponse(
                    model="gpt-4o-mini",
                    tool_calls=[
                        ToolCall(id="t1", name="read_file", arguments={"path": "missing.py"}),
                        ToolCall(id="t2", name="read_file", arguments={"path": "extra.py"}),
                    ],
                ),
                LLMResponse(
                    model="gpt-4o-mini",
                    tool_calls=[
                        ToolCall(id="t3", name="read_file", arguments={"path": "missing2.py"})
                    ],
                ),
            ],
            False,
            BreakerReason.CONSECUTIVE_TOOL_ERRORS,
        ),
    ],
)
def test_agent_loop_with_circuit_breaker(
    config: BreakerConfig,
    responses: list[LLMResponse],
    advance_on_llm: bool,
    expected_reason: BreakerReason,
) -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(config=config, clock=clock)
    inner_llm = ScriptedMockLLMClient(responses=responses)

    class AdvancingLLM:
        def complete(self, *args: object, **kwargs: object) -> LLMResponse:
            res = inner_llm.complete(*args, **kwargs)  # type: ignore[arg-type]
            if advance_on_llm:
                clock.advance(10.0)
            return res

    with InMemoryFakeSandbox() as sb:
        result = AgentLoop(
            llm=AdvancingLLM(),
            sandbox=sb,
            breaker=breaker,
        ).run(system_prompt="sys", user_prompt="go")

    assert result.status == RunStatus.BREAKER_TRIPPED
    assert result.breaker_reason == expected_reason
    if expected_reason == BreakerReason.CONSECUTIVE_TOOL_ERRORS:
        assert len(result.turns) == 2
        assert breaker.consecutive_tool_errors == 2
