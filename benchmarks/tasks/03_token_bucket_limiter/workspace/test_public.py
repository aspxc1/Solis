from __future__ import annotations

import pytest

from rate_limiter import TokenBucketLimiter


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += dt


def test_burst_and_capacity_clamp() -> None:
    clock = FakeClock()
    limiter = TokenBucketLimiter(capacity=3.0, refill_rate_per_sec=2.0, clock=clock)
    clock.advance(100.0)
    assert limiter.available_tokens() == pytest.approx(3.0)
    assert limiter.allow() is True
    assert limiter.allow() is True
    assert limiter.allow() is True
    assert limiter.allow() is False
    clock.advance(0.5)
    assert limiter.allow() is True
    assert limiter.allow() is False
