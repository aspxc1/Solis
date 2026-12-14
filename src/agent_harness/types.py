"""Core Pydantic v2 schemas for the coding agent runtime and evaluation harness."""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _validate_sha256_hex(value: str) -> str:
    """Validate that a digest string is 64 lowercase hexadecimal characters."""
    if not _SHA256_RE.fullmatch(value):
        raise ValueError(f"Expected 64-character lowercase hex SHA-256 digest, got {value!r}")
    return value


class _StrictModel(BaseModel):
    """Base schema rejecting unknown fields across runtime boundaries."""

    model_config = ConfigDict(extra="forbid")


class RunStatus(StrEnum):
    """Terminal or in-flight status of an agent execution run."""

    RUNNING = "running"
    COMPLETED = "completed"
    BREAKER_TRIPPED = "breaker_tripped"
    FAILED = "failed"


class BreakerReason(StrEnum):
    """Specific reason a circuit breaker halted an agent run."""

    MAX_STEPS = "max_steps"
    BUDGET_EXCEEDED = "budget_exceeded"
    TOKEN_LIMIT_EXCEEDED = "token_limit_exceeded"
    WALL_TIME_EXCEEDED = "wall_time_exceeded"
    EXACT_DUPLICATE_LOOP = "exact_duplicate_loop"
    OSCILLATION_LOOP = "oscillation_loop"
    CONSECUTIVE_TOOL_ERRORS = "consecutive_tool_errors"
    CONTEXT_OVERFLOW = "context_overflow"


class FailureCategory(StrEnum):
    """High-level outcome classification for evaluated benchmark attempts."""

    PASSED = "passed"
    WRONG_PATCH_HIDDEN_FAIL = "wrong_patch_hidden_fail"
    BREAKER_LOOP = "breaker_loop"
    BREAKER_BUDGET = "breaker_budget"
    BREAKER_MAX_STEPS = "breaker_max_steps"
    SANDBOX_TIMEOUT = "sandbox_timeout"
    INVALID_TOOL_JSON = "invalid_tool_json"
    RUNTIME_ERROR = "runtime_error"


class MessageRole(StrEnum):
    """Chat message participant roles."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ExecResult(_StrictModel):
    """Structured result of running a command inside a sandbox."""

    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    oom_killed: bool = False
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    duration_ms: float = Field(default=0.0, ge=0.0)


class SnapshotArtifact(_StrictModel):
    """Deterministic compressed snapshot of a sandbox workspace."""

    model_config = ConfigDict(
        extra="forbid",
        ser_json_bytes="base64",
        val_json_bytes="base64",
    )

    sha256: str
    archive_bytes: bytes
    file_count: int = Field(ge=0)

    @field_validator("sha256")
    @classmethod
    def _check_sha256(cls, value: str) -> str:
        return _validate_sha256_hex(value)

    @property
    def size_bytes(self) -> int:
        """Return the byte length of the compressed archive payload."""
        return len(self.archive_bytes)


class ToolDefinition(_StrictModel):
    """JSON Schema specification of an agent tool."""

    name: str = Field(min_length=1)
    description: str
    parameters: dict[str, Any]


class ToolCall(_StrictModel):
    """Parsed tool invocation requested by an LLM."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(_StrictModel):
    """Output returned to the LLM after executing a tool call."""

    tool_call_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    output: str
    is_error: bool = False
    error_type: str | None = None


class ChatMessage(_StrictModel):
    """Provider-agnostic chat transcript message."""

    role: MessageRole
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class TokenUsage(_StrictModel):
    """Token counts reported for a single model completion."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cached_prompt_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        """Return the sum of prompt and completion tokens."""
        return self.prompt_tokens + self.completion_tokens


class LLMResponse(_StrictModel):
    """Normalized completion response from an LLM provider."""

    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage | None = None
    finish_reason: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    model: str = ""
    raw_tool_call_errors: list[str] = Field(default_factory=list)


class BreakerConfig(_StrictModel):
    """Thresholds governing agent runtime circuit breakers."""

    max_steps: int = Field(default=15, ge=1)
    max_budget_usd: float = Field(default=0.50, ge=0.0)
    max_tokens: int = Field(default=100_000, ge=1)
    max_wall_time_s: float = Field(default=120.0, gt=0.0)
    duplicate_call_threshold: int = Field(default=3, ge=2)
    oscillation_window: int = Field(default=4, ge=4)
    max_consecutive_tool_errors: int = Field(default=4, ge=1)


class BreakerVerdict(_StrictModel):
    """Decision returned by the circuit breaker evaluator."""

    tripped: bool
    reason: BreakerReason | None = None
    detail: str = ""

    @model_validator(mode="after")
    def _check_consistency(self) -> BreakerVerdict:
        if self.tripped and self.reason is None:
            raise ValueError("BreakerVerdict with tripped=True must include a reason")
        if not self.tripped and self.reason is not None:
            raise ValueError("BreakerVerdict with tripped=False must have reason=None")
        return self


class RunRecord(_StrictModel):
    """Persisted metadata and lineage for a single agent run."""

    run_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    model: str = Field(min_length=1)
    image_id: str | None = None
    system_prompt: str
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    status: RunStatus = RunStatus.RUNNING
    breaker_reason: BreakerReason | None = None
    parent_run_id: str | None = None
    forked_from_step: int | None = Field(default=None, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    started_at: datetime
    finished_at: datetime | None = None


class StepRecord(_StrictModel):
    """Persisted state transition for one step inside an agent run.

    ``messages`` holds only the delta messages appended during this step; the
    SQLite trace store persists them as ordered rows rather than duplicating the
    full conversation prefix on every step.
    """

    run_id: str = Field(min_length=1)
    step_index: int = Field(ge=0)
    role: MessageRole
    messages: list[ChatMessage] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    pre_snapshot_hash: str
    post_snapshot_hash: str
    diff_patch: str = ""
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    error_text: str | None = None

    @field_validator("pre_snapshot_hash", "post_snapshot_hash")
    @classmethod
    def _check_snapshot_hashes(cls, value: str) -> str:
        return _validate_sha256_hex(value)


class ForkOverrides(_StrictModel):
    """Optional parameter overrides applied when forking a run from a checkpoint."""

    model: str | None = None
    system_prompt: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    injected_user_hint: str | None = None
    max_steps: int | None = Field(default=None, ge=1)
    max_budget_usd: float | None = Field(default=None, ge=0.0)


class BenchmarkTask(_StrictModel):
    """Definition of a single self-contained debugging benchmark task."""

    task_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    difficulty: Literal["easy", "medium", "hard"]
    prompt: str = Field(min_length=1)
    entrypoint_files: list[str] = Field(min_length=1)
    public_test_file: str = "test_public.py"
    hidden_test_file: str = "test_hidden.py"


class EvalSweepRecord(_StrictModel):
    """Metadata describing an evaluation sweep across tasks and attempts."""

    sweep_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    model: str = Field(min_length=1)
    config: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class EvalResultRecord(_StrictModel):
    """Graded outcome for a single benchmark task attempt."""

    sweep_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    attempt_index: int = Field(ge=0)
    run_id: str = Field(min_length=1)
    passed: bool
    hidden_tests_passed: int = Field(ge=0)
    hidden_tests_total: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    steps_used: int = Field(ge=0)
    failure_category: FailureCategory

    @model_validator(mode="after")
    def _check_test_counts(self) -> EvalResultRecord:
        if self.hidden_tests_passed > self.hidden_tests_total:
            raise ValueError(
                "hidden_tests_passed cannot exceed hidden_tests_total "
                f"({self.hidden_tests_passed} > {self.hidden_tests_total})"
            )
        return self


class SweepComparison(_StrictModel):
    """A/B comparison summary between a baseline and candidate eval sweep."""

    baseline_sweep_id: str = Field(min_length=1)
    candidate_sweep_id: str = Field(min_length=1)
    regressions: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    cost_delta_usd: float
    avg_steps_delta: float
    pass_at_1_delta: float
