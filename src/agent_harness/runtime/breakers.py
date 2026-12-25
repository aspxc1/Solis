from __future__ import annotations

import time
from collections.abc import Callable

from agent_harness.types import (
    BreakerConfig,
    BreakerReason,
    BreakerVerdict,
    TokenUsage,
    ToolResult,
)


class CircuitBreaker:
    def __init__(
        self,
        config: BreakerConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config if config is not None else BreakerConfig()
        self._clock = clock
        self._started_at: float = self._clock()
        self._total_tokens: int = 0
        self._consecutive_tool_errors: int = 0

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @property
    def consecutive_tool_errors(self) -> int:
        return self._consecutive_tool_errors

    @property
    def elapsed_s(self) -> float:
        return max(0.0, self._clock() - self._started_at)

    def reset_turn_counters(self) -> None:
        self._consecutive_tool_errors = 0

    def _check_shared_caps(self) -> BreakerVerdict:
        if self.config.max_wall_time_s is not None:
            elapsed = self.elapsed_s
            if elapsed >= self.config.max_wall_time_s:
                return BreakerVerdict(
                    tripped=True,
                    reason=BreakerReason.WALL_TIME_EXCEEDED,
                    detail=f"Elapsed {elapsed:.2f}s >= limit {self.config.max_wall_time_s:.2f}s",
                )
        if (
            self.config.max_tokens is not None
            and self._total_tokens >= self.config.max_tokens
        ):
            return BreakerVerdict(
                tripped=True,
                reason=BreakerReason.TOKEN_LIMIT_EXCEEDED,
                detail=f"Total tokens {self._total_tokens} >= limit {self.config.max_tokens}",
            )
        return BreakerVerdict(tripped=False)

    def check_before_step(self, step_index: int) -> BreakerVerdict:
        if self.config.max_steps is not None and step_index >= self.config.max_steps:
            return BreakerVerdict(
                tripped=True,
                reason=BreakerReason.MAX_STEPS,
                detail=f"Step {step_index} >= limit {self.config.max_steps}",
            )
        return self._check_shared_caps()

    def record_llm_response(self, usage: TokenUsage | None) -> BreakerVerdict:
        if usage is not None:
            self._total_tokens += usage.total_tokens
        return self._check_shared_caps()

    def record_tool_result(self, result: ToolResult) -> BreakerVerdict:
        if result.is_error:
            self._consecutive_tool_errors += 1
            if (
                self.config.max_consecutive_tool_errors is not None
                and self._consecutive_tool_errors >= self.config.max_consecutive_tool_errors
            ):
                return BreakerVerdict(
                    tripped=True,
                    reason=BreakerReason.CONSECUTIVE_TOOL_ERRORS,
                    detail=(
                        f"{self._consecutive_tool_errors} consecutive tool errors "
                        f">= limit {self.config.max_consecutive_tool_errors}"
                    ),
                )
            return BreakerVerdict(tripped=False)

        self._consecutive_tool_errors = 0
        return BreakerVerdict(tripped=False)
