from __future__ import annotations

import pytest

from hash_ring import ConsistentHashRing


def test_empty_ring_and_validation() -> None:
    with pytest.raises(ValueError):
        ConsistentHashRing(0)

    ring = ConsistentHashRing(virtual_nodes=8)
    assert ring.get_node("k") is None
    assert ring.get_nodes("k", 3) == []

    with pytest.raises(KeyError):
        ring.remove_node("missing")
    with pytest.raises(ValueError):
        ring.get_nodes("k", -1)


def test_minimal_key_movement_when_adding_node() -> None:
    ring = ConsistentHashRing(virtual_nodes=64)
    for name in ("node-1", "node-2", "node-3"):
        ring.add_node(name)
    ring.add_node("node-1")  # idempotent

    before = {f"item:{i}": ring.get_node(f"item:{i}") for i in range(400)}
    ring.add_node("node-4")
    after = {f"item:{i}": ring.get_node(f"item:{i}") for i in range(400)}

    moved = sum(1 for k in before if before[k] != after[k])
    # Moving ~1/4 of keys should stay well below half of all keys.
    assert 30 <= moved <= 180
    # Every key that moved must have moved to the newly added node.
    assert all(after[k] == "node-4" for k in before if before[k] != after[k])


def test_replication_caps_at_physical_node_count() -> None:
    ring = ConsistentHashRing(virtual_nodes=20)
    ring.add_node("alpha")
    ring.add_node("beta")
    replicas = ring.get_nodes("doc-99", count=5)
    assert len(replicas) == 2
    assert set(replicas) == {"alpha", "beta"}
