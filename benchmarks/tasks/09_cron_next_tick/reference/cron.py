"""5-field cron expression parser and next-tick calculator."""

from __future__ import annotations

import calendar
from datetime import datetime, timedelta


def _parse_field(token: str, min_val: int, max_val: int, *, wrap_sunday: bool = False) -> set[int]:
    if not token:
        raise ValueError("Empty cron field")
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


def _cron_dow(dt: datetime) -> int:
    # Python weekday(): Mon=0..Sun=6 -> Cron: Sun=0, Mon=1..Sat=6
    return (dt.weekday() + 1) % 7


def _day_matches(dt: datetime, dom_wild: bool, dow_wild: bool, doms: set[int], dows: set[int]) -> bool:
    dom_ok = dt.day in doms
    dow_ok = _cron_dow(dt) in dows
    if not dom_wild and not dow_wild:
        return dom_ok or dow_ok
    return dom_ok and dow_ok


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
    months = _parse_field(parts[3], 1, 12)
    dows = _parse_field(parts[4], 0, 7, wrap_sunday=True)

    dom_wild = parts[2] == "*"
    dow_wild = parts[4] == "*"

    # Check calendar feasibility across an 8-year span (covers 4-year and century leap cycles).
    cand = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
    max_year = after.year + 8

    while cand.year <= max_year:
        if cand.month not in months:
            next_month = cand.month + 1
            next_year = cand.year + (1 if next_month > 12 else 0)
            if next_month > 12:
                next_month = 1
            cand = cand.replace(year=next_year, month=next_month, day=1, hour=0, minute=0)
            continue

        if not _day_matches(cand, dom_wild, dow_wild, doms, dows):
            cand = (cand + timedelta(days=1)).replace(hour=0, minute=0)
            continue

        if cand.hour not in hours:
            next_hours = [h for h in hours if h > cand.hour]
            if next_hours:
                cand = cand.replace(hour=next_hours[0], minute=minutes[0])
            else:
                cand = (cand + timedelta(days=1)).replace(hour=0, minute=0)
            continue

        if cand.minute not in minutes:
            next_mins = [m for m in minutes if m > cand.minute]
            if next_mins:
                cand = cand.replace(minute=next_mins[0])
            else:
                cand = (cand + timedelta(hours=1)).replace(minute=0)
            continue

        # Validate calendar day exists (loop naturally only traverses valid datetimes).
        _ = calendar.monthrange(cand.year, cand.month)
        return cand

    raise ValueError(f"Schedule {expr!r} never matches a valid calendar date within 8 years")
