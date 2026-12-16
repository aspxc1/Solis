from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from agent_harness.types import (
    BenchmarkTask,
    BreakerConfig,
    BreakerReason,
    BreakerVerdict,
    ChatMessage,
    EvalResultRecord,
    EvalSweepRecord,
    ExecResult,
    FailureCategory,
    ForkOverrides,
    LLMResponse,
    MessageRole,
    RunRecord,
    RunStatus,
    SnapshotArtifact,
    StepRecord,
    SweepComparison,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    ToolResult,
)

VALID_SHA = "a" * 64
VALID_SHA_2 = "b" * 64


def test_snapshot_artifact_bytes_round_trip() -> None:
    payload = b"\x1f\x8b\x08\x00binary-gzip-bytes\xff\x00"
    artifact = SnapshotArtifact(sha256=VALID_SHA, archive_bytes=payload, file_count=3)
    assert artifact.size_bytes == len(payload)

    dumped = artifact.model_dump_json()
    restored = SnapshotArtifact.model_validate_json(dumped)
    assert restored == artifact
    assert restored.archive_bytes == payload


@pytest.mark.parametrize(
    "bad_sha",
    [
        "",
        "abc",
        "A" * 64,
        "g" * 64,
        "a" * 63,
        "a" * 65,
    ],
)
def test_snapshot_and_step_reject_invalid_sha256(bad_sha: str) -> None:
    with pytest.raises(ValidationError):
        SnapshotArtifact(sha256=bad_sha, archive_bytes=b"x", file_count=1)

    with pytest.raises(ValidationError):
        StepRecord(
            run_id="run-1",
            step_index=0,
            role=MessageRole.ASSISTANT,
            pre_snapshot_hash=bad_sha,
            post_snapshot_hash=VALID_SHA,
        )


def test_breaker_verdict_consistency_validator() -> None:
    ok_clean = BreakerVerdict(tripped=False)
    assert ok_clean.reason is None

    ok_tripped = BreakerVerdict(
        tripped=True,
        reason=BreakerReason.MAX_STEPS,
        detail="Reached step cap",
    )
    assert ok_tripped.reason == BreakerReason.MAX_STEPS

    with pytest.raises(ValidationError):
        BreakerVerdict(tripped=True, reason=None)

    with pytest.raises(ValidationError):
        BreakerVerdict(tripped=False, reason=BreakerReason.BUDGET_EXCEEDED)


def test_token_usage_and_eval_result_validation() -> None:
    usage = TokenUsage(prompt_tokens=120, completion_tokens=30, cached_prompt_tokens=64)
    assert usage.total_tokens == 150
    assert usage.cached_prompt_tokens == 64

    with pytest.raises(ValidationError):
        TokenUsage(prompt_tokens=-1, completion_tokens=0)

    with pytest.raises(ValidationError):
        EvalResultRecord(
            sweep_id="sweep-1",
            task_id="01_lru_cache_eviction",
            attempt_index=0,
            run_id="run-1",
            passed=False,
            hidden_tests_passed=5,
            hidden_tests_total=4,
            cost_usd=0.01,
            steps_used=3,
            failure_category=FailureCategory.WRONG_PATCH_HIDDEN_FAIL,
        )


def test_full_run_and_step_json_round_trip() -> None:
    now = datetime(2026, 11, 22, 12, 0, 0, tzinfo=UTC)
    run = RunRecord(
        run_id="run-01",
        task_id="01_lru_cache_eviction",
        model="gpt-4o-mini",
        image_id="sha256:" + VALID_SHA,
        system_prompt="Fix the bug.",
        status=RunStatus.COMPLETED,
        total_tokens=42,
        total_cost_usd=0.002,
        started_at=now,
        finished_at=now,
    )
    restored_run = RunRecord.model_validate_json(run.model_dump_json())
    assert restored_run == run

    tc = ToolCall(id="call-1", name="read_file", arguments={"path": "lru_cache.py"})
    tr = ToolResult(tool_call_id="call-1", tool_name="read_file", output="class LRUCache:")
    msg = ChatMessage(role=MessageRole.ASSISTANT, content=None, tool_calls=[tc])
    step = StepRecord(
        run_id="run-01",
        step_index=1,
        role=MessageRole.ASSISTANT,
        messages=[msg],
        tool_calls=[tc],
        tool_results=[tr],
        pre_snapshot_hash=VALID_SHA,
        post_snapshot_hash=VALID_SHA_2,
        diff_patch="--- a/lru_cache.py\n+++ b/lru_cache.py\n",
        prompt_tokens=20,
        completion_tokens=22,
        latency_ms=145.5,
    )
    restored_step = StepRecord.model_validate_json(step.model_dump_json())
    assert restored_step == step


def test_remaining_schemas_reject_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ExecResult(exit_code=0, unexpected="boom")  # type: ignore[call-arg]

    exec_oom = ExecResult(
        exit_code=137,
        oom_killed=True,
        stdout_truncated=True,
        stderr_truncated=False,
    )
    assert exec_oom.oom_killed and exec_oom.stdout_truncated

    assert BreakerReason.CONTEXT_OVERFLOW == "context_overflow"

    cfg = BreakerConfig()
    assert cfg.max_steps is None
    assert cfg.max_budget_usd is None
    assert cfg.max_tokens is None
    assert cfg.max_wall_time_s is None
    assert cfg.max_consecutive_tool_errors == 4
    with pytest.raises(ValidationError):
        BreakerConfig(max_steps=0)

    overrides = ForkOverrides(injected_user_hint="Check edge case")
    assert overrides.injected_user_hint == "Check edge case"

    task = BenchmarkTask(
        task_id="01_lru_cache_eviction",
        title="LRU Cache Eviction",
        difficulty="easy",
        prompt="Fix the cache.",
        entrypoint_files=["lru_cache.py"],
    )
    assert task.hidden_test_file == "test_hidden.py"

    sweep = EvalSweepRecord(
        sweep_id="sw-1",
        name="baseline",
        model="gpt-4o-mini",
        created_at=datetime(2026, 11, 22, 12, 0, 0, tzinfo=UTC),
    )
    assert sweep.config == {}

    comp = SweepComparison(
        baseline_sweep_id="sw-1",
        candidate_sweep_id="sw-2",
        regressions=[],
        improvements=["01_lru_cache_eviction"],
        cost_delta_usd=-0.01,
        avg_steps_delta=-1.5,
        pass_at_1_delta=0.25,
    )
    assert comp.improvements == ["01_lru_cache_eviction"]

    tool_def = ToolDefinition(
        name="read_file",
        description="Read a file",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
    )
    resp = LLMResponse(content="Done", model="mock", finish_reason="length", usage=None)
    assert tool_def.name == "read_file"
    assert resp.content == "Done"
    assert resp.finish_reason == "length"
    assert resp.usage is None
