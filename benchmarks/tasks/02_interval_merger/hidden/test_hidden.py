from __future__ import annotations

import pytest

from intervals import merge_intervals


def test_nested_intervals_preserve_outer_end() -> None:
    assert merge_intervals([(1, 10), (2, 4), (3, 7), (9, 10)]) == [(1, 10)]


def test_negative_and_point_intervals() -> None:
    assert merge_intervals([(-10, -5), (-5, -2), (0, 0), (0, 1)]) == [(-10, -2), (0, 1)]
    assert merge_intervals([(3, 3), (1, 1), (3, 3)]) == [(1, 1), (3, 3)]


def test_does_not_mutate_input_list() -> None:
    original = [(8, 9), (1, 3), (2, 4)]
    snapshot = list(original)
    result = merge_intervals(original)
    assert original == snapshot
    assert result == [(1, 4), (8, 9)]


def test_validation_checks_all_elements() -> None:
    with pytest.raises(ValueError):
        merge_intervals([(1, 2), (4, 3)])
