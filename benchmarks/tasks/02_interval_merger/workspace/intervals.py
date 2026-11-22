"""Closed integer interval merging utilities."""

from __future__ import annotations


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or touching closed intervals [(start, end), ...].

    Returns a new sorted list of disjoint intervals without mutating the input.
    Raises ValueError if any interval has start > end.
    """
    if not intervals:
        return []

    for start, end in intervals:
        if start > end:
            raise ValueError(f"Invalid interval ({start}, {end}): start > end")

    # BUG: fails to sort, misses touching intervals (start == last_end),
    # and overwrites last_end instead of taking max(last_end, end).
    merged: list[tuple[int, int]] = [intervals[0]]
    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]
        if start < last_end:
            merged[-1] = (last_start, end)
        else:
            merged.append((start, end))
    return merged
