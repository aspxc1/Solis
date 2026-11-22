from __future__ import annotations

import pytest

from scheduler import CycleError, schedule_tasks


def test_lexicographical_tie_breaking() -> None:
    deps = {
        "deploy": ["build", "test"],
        "build": [],
        "test": [],
        "alpha": [],
    }
    assert schedule_tasks(deps) == ["alpha", "build", "test", "deploy"]


def test_cycle_raises_cycle_error() -> None:
    with pytest.raises(CycleError):
        schedule_tasks({"a": ["b"], "b": ["a"]})
