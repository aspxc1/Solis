"""Deterministic lexicographical topological task scheduler."""

from __future__ import annotations

from collections import deque


class CycleError(ValueError):
    """Raised when task dependencies contain a cycle."""


def schedule_tasks(dependencies: dict[str, list[str]]) -> list[str]:
    """Return a deterministic topological order where prerequisites precede dependents.

    When multiple tasks are ready simultaneously, always pick the lexicographically
    smallest task ID next. Raises CycleError if any cycle exists.
    """
    if not dependencies:
        return []

    in_degree: dict[str, int] = {task: 0 for task in dependencies}
    dependents: dict[str, list[str]] = {task: [] for task in dependencies}

    for task, prereqs in dependencies.items():
        for prereq in prereqs:
            # BUG 1: ignores prereqs missing from dependencies keys
            in_degree[task] += 1
            dependents[prereq].append(task)

    # BUG 2: FIFO deque does not break ties lexicographically
    queue = deque(task for task, deg in in_degree.items() if deg == 0)
    order: list[str] = []

    while queue:
        current = queue.popleft()
        order.append(current)
        for nxt in dependents[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    # BUG 3: returns partial ordering instead of raising CycleError
    return order
