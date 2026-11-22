from __future__ import annotations

from pathlib import Path

from wal_store import WALKeyValueStore


def test_tombstones_survive_recovery(tmp_path: Path) -> None:
    log_file = tmp_path / "data.wal"
    store = WALKeyValueStore(log_file)
    store.put("a", 1)
    store.put("b", 2)
    assert store.delete("a") is True
    assert store.delete("a") is False

    reopened = WALKeyValueStore(log_file)
    assert reopened.get("a") is None
    assert reopened.get("b") == 2
    assert reopened.keys() == ["b"]


def test_torn_trailing_write_recovers_prior_records(tmp_path: Path) -> None:
    log_file = tmp_path / "torn.wal"
    store = WALKeyValueStore(log_file)
    store.put("k1", "v1")
    store.put("k2", "v2")

    # Simulate crash mid-write by appending partial header + payload bytes.
    raw = log_file.read_bytes()
    log_file.write_bytes(raw + b"\x00\x00\x00\x20\xde\xad")

    recovered = WALKeyValueStore(log_file)
    assert recovered.get("k1") == "v1"
    assert recovered.get("k2") == "v2"

    # Subsequent puts must remain readable after torn tail was truncated.
    recovered.put("k3", "v3")
    reopened = WALKeyValueStore(log_file)
    assert reopened.get("k3") == "v3"
