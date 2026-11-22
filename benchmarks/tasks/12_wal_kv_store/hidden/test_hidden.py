from __future__ import annotations

from pathlib import Path

import pytest

from wal_store import WALCorruptionError, WALKeyValueStore


def test_mid_log_corruption_raises_while_trailing_torn_payload_recovers(tmp_path: Path) -> None:
    log_file = tmp_path / "mid.wal"
    store = WALKeyValueStore(log_file)
    store.put("a", 1)
    store.put("b", 2)
    store.put("c", 3)

    data = bytearray(log_file.read_bytes())
    # Corrupt a byte near the start (first record payload), with valid records following it.
    data[12] ^= 0xFF
    log_file.write_bytes(bytes(data))

    with pytest.raises(WALCorruptionError):
        WALKeyValueStore(log_file)


def test_compact_shrinks_log_and_preserves_live_state_and_falsy_values(tmp_path: Path) -> None:
    log_file = tmp_path / "compact.wal"
    store = WALKeyValueStore(log_file)
    for i in range(40):
        store.put("counter", i)
    store.put("zero", 0)
    store.put("none_val", None)
    store.put("temp", "gone")
    store.delete("temp")

    size_before = log_file.stat().st_size
    store.compact()
    size_after = log_file.stat().st_size
    assert size_after < size_before

    reopened = WALKeyValueStore(log_file)
    assert reopened.get("counter") == 39
    assert reopened.get("zero", default="missing") == 0
    assert reopened.get("none_val", default="missing") is None
    assert reopened.get("temp") is None
    assert reopened.keys() == ["counter", "none_val", "zero"]


def test_delete_tombstone_persists_without_compaction(tmp_path: Path) -> None:
    log_file = tmp_path / "tombstone.wal"
    store = WALKeyValueStore(log_file)
    store.put("k", 1)
    assert store.delete("k") is True

    reopened = WALKeyValueStore(log_file)
    assert reopened.get("k") is None
    assert "k" not in reopened.keys()


def test_torn_trailing_payload_body_recovers_and_allows_subsequent_writes(tmp_path: Path) -> None:
    log_file = tmp_path / "torn_body.wal"
    store = WALKeyValueStore(log_file)
    store.put("before", 1)

    # Append a header claiming 40 payload bytes followed by only 10 bytes at EOF.
    raw = log_file.read_bytes()
    torn_header = (40).to_bytes(4, "big") + (0x12345678).to_bytes(4, "big")
    log_file.write_bytes(raw + torn_header + b"0123456789")

    recovered = WALKeyValueStore(log_file)
    assert recovered.get("before") == 1
    recovered.put("after", 99)

    reopened = WALKeyValueStore(log_file)
    assert reopened.get("before") == 1
    assert reopened.get("after") == 99
