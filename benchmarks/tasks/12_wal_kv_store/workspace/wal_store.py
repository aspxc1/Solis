"""Append-only Write-Ahead Log (WAL) key-value store with crash recovery and compaction."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any
import zlib

_HEADER_STRUCT = struct.Struct(">II")  # (payload_len, crc32)
_MISSING = object()


class WALCorruptionError(ValueError):
    """Raised when a non-trailing WAL record fails checksum or decoding validation."""


class WALKeyValueStore:
    """Durable single-file WAL key-value store."""

    def __init__(self, log_path: Path | str) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, Any] = {}
        self.recover()

    def _encode_frame(self, record: dict[str, Any]) -> bytes:
        payload = json.dumps(record, separators=(",", ":"), sort_keys=True).encode("utf-8")
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        return _HEADER_STRUCT.pack(len(payload), crc) + payload

    def _append_record(self, record: dict[str, Any]) -> None:
        frame = self._encode_frame(record)
        with self.log_path.open("ab") as handle:
            handle.write(frame)
            handle.flush()

    def get(self, key: str, default: Any = None) -> Any:
        """Return value for `key` if present, else `default`."""
        return self._data.get(key, default)

    def put(self, key: str, value: Any) -> None:
        """Persist `key -> value` to the WAL and update in-memory state."""
        self._append_record({"op": "put", "key": key, "value": value})
        self._data[key] = value

    def delete(self, key: str) -> bool:
        """Delete `key` if present, writing a tombstone record to the WAL."""
        if key not in self._data:
            return False
        # BUG 1: deletes from memory without persisting a WAL tombstone record
        del self._data[key]
        return True

    def keys(self) -> list[str]:
        """Return sorted list of currently live keys."""
        return sorted(self._data.keys())

    def recover(self) -> None:
        """Replay WAL frames from disk, recovering from a torn trailing record."""
        self._data = {}
        if not self.log_path.exists():
            return

        raw = self.log_path.read_bytes()
        offset = 0
        while offset < len(raw):
            # BUG 2: crashes with struct.error or ValueError on truncated trailing record
            header_end = offset + _HEADER_STRUCT.size
            payload_len, expected_crc = _HEADER_STRUCT.unpack_from(raw, offset)
            payload_end = header_end + payload_len
            payload = raw[header_end:payload_end]
            actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
            if actual_crc != expected_crc:
                raise WALCorruptionError(f"Checksum mismatch at byte offset {offset}")
            record = json.loads(payload.decode("utf-8"))
            if record["op"] == "put":
                self._data[record["key"]] = record["value"]
            elif record["op"] == "del":
                self._data.pop(record["key"], None)
            offset = payload_end

    def compact(self) -> None:
        """Rewrite the WAL cleanly to retain only currently live key-value pairs."""
        # BUG 3: non-atomic rewrite directly truncating the active log file
        with self.log_path.open("wb") as handle:
            for key in sorted(self._data):
                handle.write(self._encode_frame({"op": "put", "key": key, "value": self._data[key]}))
            handle.flush()
