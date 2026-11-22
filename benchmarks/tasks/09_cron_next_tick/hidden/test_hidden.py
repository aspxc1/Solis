from __future__ import annotations

from datetime import UTC, datetime

import pytest

from cron import next_tick


def test_sub_minute_seconds_still_advance_to_next_minute() -> None:
    base = datetime(2026, 5, 1, 10, 15, 45, tzinfo=UTC)
    # 10:15 is NOT > 10:15:45, so it must advance to 10:16.
    assert next_tick("* * * * *", base) == datetime(2026, 5, 1, 10, 16, 0, tzinfo=UTC)


def test_vixie_dom_and_dow_union_semantics() -> None:
    # 2026-11-20 is Friday (cron dow=5); 2026-11-25 is Wednesday, 25th day of month.
    start = datetime(2026, 11, 19, 12, 0, tzinfo=UTC)
    # Matches Friday (Nov 20) OR 25th of month.
    assert next_tick("0 8 25 * 5", start) == datetime(2026, 11, 20, 8, 0, tzinfo=UTC)


def test_month_boundary_and_impossible_date_rejected() -> None:
    start = datetime(2026, 1, 31, 23, 59, tzinfo=UTC)
    # 31st skips Feb (28 days) and lands on March 31.
    assert next_tick("0 0 31 * *", start) == datetime(2026, 3, 31, 0, 0, tzinfo=UTC)

    with pytest.raises(ValueError):
        next_tick("0 0 31 2 *", start)
    with pytest.raises(ValueError):
        next_tick("0 0 30 2 *", start)
    with pytest.raises(ValueError):
        next_tick("* * * *", start)
    with pytest.raises(ValueError):
        next_tick("*/0 * * * *", start)
