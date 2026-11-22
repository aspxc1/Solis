from __future__ import annotations

import pytest

from scheduler import CycleError, schedule_tasks


def test_implicit_prerequisite_nodes_and_duplicate_edges() -> None:
    deps = {
        "c": ["a", "a"],
        "b": ["z"],
    }
    # "a" and "z" are only mentioned as prerequisites.
    order = schedule_tasks(deps)
    assert order == ["a", "c", "z", "b"]


def test_newly_unlocked_smaller_node_preempts_larger_ready_node() -> None:
    deps = {
        "m": [],
        "b": ["a"],
        "a": [],
    }
    # Ready initially: a, m -> pick a -> unlocks b -> ready: b, m -> pick b -> pick m.
    assert schedule_tasks(deps) == ["a", "b", "m"]


def test_self_loop_and_partial_graph_cycle() -> None:
    with pytest.raises(CycleError):
        schedule_tasks({"a": ["a"]})

    with pytest.raises(CycleError):
        schedule_tasks({"ok": [], "x": ["y"], "y": ["z"], "z": ["x"]})


def test_empty_graph() -> None:
    assert schedule_tasks({}) == []
