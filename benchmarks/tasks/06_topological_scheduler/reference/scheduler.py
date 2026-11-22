"""Deterministic lexicographical topological task scheduler."""

from __future__ import annotations

import heapq


class CycleError(ValueError):
    """Raised when task dependencies contain a cycle."""


def schedule_tasks(dependencies: dict[str, list[str]]) -> list[str]:
    """Return a deterministic topological order where prerequisites precede dependents.

    When multiple tasks are ready simultaneously, always pick the lexicographically
    smallest task ID next. Raises CycleError if any cycle exists.
    """
    if not dependencies:
        return []

    nodes: set[str] = set(dependencies.keys())
    for prereqs in dependencies.values():
        nodes.update(prereqs)

    in_degree: dict[str, int] = {node: 0 for node in nodes}
    dependents: dict[str, list[str]] = {node: [] for node in nodes}

    for task, prereqs in dependencies.items():
        for prereq in set(prereqs):
            in_degree[task] += 1
            dependents[prereq].append(task)

    heap = [node for node, deg in in_degree.items() if deg == 0]
    heapq.heapify(heap)
    order: list[str] = []

    while heap:
        current = heapq.heappop(heap)
        order.append(current)
        for nxt in dependents[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                heapq.heappush(heap, nxt)

    if len(order) != len(nodes):
        raise CycleError("Dependency graph contains at least one cycle")
    return order
