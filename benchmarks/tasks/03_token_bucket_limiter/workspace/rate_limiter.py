"""Deterministic clock-injectable token bucket rate limiter."""

from __future__ import annotations

import time
from collections.abc import Callable


class TokenBucketLimiter:
    """Thread-unsafe token bucket limiter with injectable monotonic clock."""

    def __init__(
        self,
        capacity: float,
        refill_rate_per_sec: float,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        if refill_rate_per_sec < 0:
            raise ValueError(f"refill_rate_per_sec must be >= 0, got {refill_rate_per_sec}")
        self.capacity = float(capacity)
        self.refill_rate_per_sec = float(refill_rate_per_sec)
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self._tokens = self.capacity
        self._last_ts = self._clock()

    def _refill(self) -> None:
        now = self._clock()
        # BUG 1: does not guard against backward clock jumps
        elapsed = now - self._last_ts
        # BUG 2: integer truncation drops fractional token accrual on frequent calls
        gained = int(elapsed * self.refill_rate_per_sec)
        # BUG 3: does not cap tokens at self.capacity
        self._tokens = self._tokens + gained
        self._last_ts = now

    def available_tokens(self) -> float:
        """Refill based on elapsed time and return current available token count."""
        self._refill()
        return self._tokens

    def allow(self, tokens: float = 1.0) -> bool:
        """Consume `tokens` if available and return True, otherwise leave bucket intact."""
        if tokens < 0:
            raise ValueError(f"tokens must be non-negative, got {tokens}")
        self._refill()
        if tokens > self._tokens:
            return False
        self._tokens -= tokens
        return True
