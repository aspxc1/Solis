from __future__ import annotations

import pytest

from rate_limiter import TokenBucketLimiter


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def test_fractional_accrual_across_rapid_calls() -> None:
    clock = FakeClock(0.0)
    limiter = TokenBucketLimiter(capacity=5.0, refill_rate_per_sec=2.0, clock=clock)
    assert limiter.allow(5.0) is True
    assert limiter.allow(1.0) is False

    # Advance in eight 0.125s increments (0.25 tokens each) while polling allow(1.0) each time.
    allowed = 0
    for _ in range(8):
        clock.now += 0.125
        if limiter.allow(1.0):
            allowed += 1
    assert allowed == 2


def test_backward_clock_jump_does_not_lose_tokens() -> None:
    clock = FakeClock(10.0)
    limiter = TokenBucketLimiter(capacity=4.0, refill_rate_per_sec=1.0, clock=clock)
    assert limiter.allow(2.0) is True
    clock.now = 5.0
    assert limiter.available_tokens() == pytest.approx(2.0)
    clock.now = 11.0
    assert limiter.available_tokens() == pytest.approx(3.0)


def test_multi_token_and_validation_edge_cases() -> None:
    with pytest.raises(ValueError):
        TokenBucketLimiter(capacity=0, refill_rate_per_sec=1.0)
    with pytest.raises(ValueError):
        TokenBucketLimiter(capacity=1.0, refill_rate_per_sec=-0.1)

    clock = FakeClock(0.0)
    limiter = TokenBucketLimiter(capacity=3.0, refill_rate_per_sec=1.0, clock=clock)
    with pytest.raises(ValueError):
        limiter.allow(-1.0)
    assert limiter.allow(0.0) is True
    assert limiter.allow(4.0) is False
    assert limiter.available_tokens() == pytest.approx(3.0)
