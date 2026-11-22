"""Consistent hash ring with virtual nodes."""

from __future__ import annotations

from bisect import bisect_left
import hashlib


def _hash_key(value: str) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


class ConsistentHashRing:
    """Deterministic consistent hash ring mapping arbitrary keys to physical nodes."""

    def __init__(self, virtual_nodes: int = 100) -> None:
        if virtual_nodes <= 0:
            raise ValueError(f"virtual_nodes must be positive, got {virtual_nodes}")
        self.virtual_nodes = virtual_nodes
        self._nodes: set[str] = set()
        self._ring: list[tuple[int, str]] = []
        self._keys: list[int] = []

    def add_node(self, node: str) -> None:
        """Add a physical node with `virtual_nodes` positions (idempotent)."""
        if node in self._nodes:
            return
        self._nodes.add(node)
        for idx in range(self.virtual_nodes):
            point = _hash_key(f"{node}#{idx}")
            self._ring.append((point, node))
        self._ring.sort(key=lambda item: (item[0], item[1]))
        self._keys = [point for point, _ in self._ring]

    def remove_node(self, node: str) -> None:
        """Remove a physical node and all its virtual nodes, or raise KeyError."""
        if node not in self._nodes:
            raise KeyError(node)
        self._nodes.remove(node)
        self._ring = [(point, owner) for point, owner in self._ring if owner != node]
        self._keys = [point for point, _ in self._ring]

    def get_node(self, key: str) -> str | None:
        """Return the primary physical node responsible for `key`, or None if empty."""
        if not self._ring:
            return None
        point = _hash_key(key)
        idx = bisect_left(self._keys, point) % len(self._ring)
        return self._ring[idx][1]

    def get_nodes(self, key: str, count: int) -> list[str]:
        """Return up to `count` distinct physical nodes walking clockwise from `key`."""
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        if not self._ring or count == 0:
            return []
        target_count = min(count, len(self._nodes))
        point = _hash_key(key)
        start = bisect_left(self._keys, point) % len(self._ring)

        result: list[str] = []
        seen: set[str] = set()
        ring_len = len(self._ring)
        for offset in range(ring_len):
            owner = self._ring[(start + offset) % ring_len][1]
            if owner not in seen:
                seen.add(owner)
                result.append(owner)
                if len(result) == target_count:
                    break
        return result
