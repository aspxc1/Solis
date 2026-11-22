from __future__ import annotations

from datetime import UTC, datetime

from cron import next_tick


def test_strictly_after_exact_match() -> None:
    base = datetime(2026, 3, 10, 14, 30, 0, tzinfo=UTC)
    assert next_tick("30 14 * * *", base) == datetime(2026, 3, 11, 14, 30, 0, tzinfo=UTC)


def test_leap_year_feb_29() -> None:
    base = datetime(2025, 3, 1, 0, 0, tzinfo=UTC)
    assert next_tick("0 0 29 2 *", base) == datetime(2028, 2, 29, 0, 0, tzinfo=UTC)


def test_sunday_cron_weekday_zero_and_seven() -> None:
    # 2026-11-22 is a Sunday.
    saturday = datetime(2026, 11, 21, 23, 59, tzinfo=UTC)
    assert next_tick("0 9 * * 0", saturday) == datetime(2026, 11, 22, 9, 0, tzinfo=UTC)
    assert next_tick("0 9 * * 7", saturday) == datetime(2026, 11, 22, 9, 0, tzinfo=UTC)
