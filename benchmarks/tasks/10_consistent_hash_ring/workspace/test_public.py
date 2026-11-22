from __future__ import annotations

from hash_ring import ConsistentHashRing


def test_wrap_around_and_remove_clears_all_vnodes() -> None:
    ring = ConsistentHashRing(virtual_nodes=16)
    ring.add_node("node-a")
    ring.add_node("node-b")

    # Probe many keys to ensure wrap-around past max ring key never raises IndexError.
    assigned = {ring.get_node(f"key-{i}") for i in range(200)}
    assert assigned == {"node-a", "node-b"}

    ring.remove_node("node-a")
    for i in range(200):
        assert ring.get_node(f"key-{i}") == "node-b"


def test_get_nodes_returns_distinct_physical_nodes() -> None:
    ring = ConsistentHashRing(virtual_nodes=32)
    ring.add_node("n1")
    ring.add_node("n2")
    ring.add_node("n3")
    replicas = ring.get_nodes("user:42", count=3)
    assert len(replicas) == 3
    assert len(set(replicas)) == 3
