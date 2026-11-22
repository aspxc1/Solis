"""5-field cron expression parser and next-tick calculator."""

from __future__ import annotations

import calendar
from datetime import datetime, timedelta


def _parse_field(token: str, min_val: int, max_val: int, *, wrap_sunday: bool = False) -> set[int]:
    values: set[int] = set()
    for part in token.split(","):
        if "/" in part:
            base, step_s = part.split("/", 1)
            step = int(step_s)
            if step <= 0:
                raise ValueError(f"Cron step must be positive: {part!r}")
        else:
            base, step = part, 1

        if base == "*":
            start, end = min_val, max_val
        elif "-" in base:
            lo_s, hi_s = base.split("-", 1)
            start, end = int(lo_s), int(hi_s)
        else:
            val = int(base)
            start = val
            end = max_val if "/" in part else val

        if start < min_val or end > max_val or start > end:
            raise ValueError(f"Cron range out of bounds [{min_val}, {max_val}]: {part!r}")

        for num in range(start, end + 1, step):
            values.add(0 if (wrap_sunday and num == 7) else num)
    return values


def next_tick(expr: str, after: datetime) -> datetime:
    """Return the earliest datetime strictly after `after` matching 5-field `expr`.

    Format: 'minute hour day_of_month month day_of_week'.
    Day of week uses 0 or 7 for Sunday, 1 for Monday .. 6 for Saturday.
    If both day_of_month and day_of_week are restricted (neither '*'), either match qualifies.
    """
    parts = expr.split()
    if len(parts) != 5:
        raise ValueError(f"Expected 5 cron fields, got {len(parts)}: {expr!r}")

    minutes = sorted(_parse_field(parts[0], 0, 59))
    hours = sorted(_parse_field(parts[1], 0, 23))
    doms = _parse_field(parts[2], 1, 31)
    months = sorted(_parse_field(parts[3], 1, 12))
    dows = _parse_field(parts[4], 0, 7, wrap_sunday=True)

    # BUG 1: starts at `after` truncated to minute instead of strictly after `after`.
    cand = after.replace(second=0, microsecond=0)

    # BUG 2: wrong weekday mapping (uses Python Monday=0..Sunday=6 directly)
    # and fails on sparse multi-year schedules like Feb 29 within a small step cap.
    for _ in range(100_000):
        if (
            cand.month in months
            and cand.day in doms
            and cand.weekday() in dows
            and cand.hour in hours
            and cand.minute in minutes
        ):
            return cand
        cand += timedelta(minutes=1)
    raise ValueError(f"No matching tick found for {expr!r}")
