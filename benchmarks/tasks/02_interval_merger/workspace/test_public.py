from __future__ import annotations

import pytest

from intervals import merge_intervals


def test_empty_and_single() -> None:
    assert merge_intervals([]) == []
    assert merge_intervals([(2, 5)]) == [(2, 5)]


def test_unsorted_and_touching_intervals() -> None:
    assert merge_intervals([(5, 8), (1, 3), (3, 5)]) == [(1, 8)]
    assert merge_intervals([(10, 12), (1, 4), (2, 6)]) == [(1, 6), (10, 12)]


def test_invalid_interval_raises() -> None:
    with pytest.raises(ValueError):
        merge_intervals([(5, 2)])
