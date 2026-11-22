"""Append-only Write-Ahead Log (WAL) key-value store with crash recovery and compaction."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import tempfile
from typing import Any
import zlib

_HEADER_STRUCT = struct.Struct(">II")  # (payload_len, crc32)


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
            os.fsync(handle.fileno())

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
        self._append_record({"op": "del", "key": key})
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
        total_len = len(raw)
        valid_end = 0

        while offset < total_len:
            header_end = offset + _HEADER_STRUCT.size
            if header_end > total_len:
                # Torn header at EOF: truncate back to last valid frame.
                self._truncate_tail(valid_end)
                break

            payload_len, expected_crc = _HEADER_STRUCT.unpack_from(raw, offset)
            payload_end = header_end + payload_len
            if payload_end > total_len:
                # Torn payload at EOF: truncate back to last valid frame.
                self._truncate_tail(valid_end)
                break

            payload = raw[header_end:payload_end]
            actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
            if actual_crc != expected_crc:
                raise WALCorruptionError(f"Checksum mismatch at byte offset {offset}")

            try:
                record = json.loads(payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise WALCorruptionError(f"Corrupt WAL payload at byte offset {offset}: {exc}") from exc

            op = record.get("op")
            key = record.get("key")
            if op == "put" and isinstance(key, str):
                self._data[key] = record.get("value")
            elif op == "del" and isinstance(key, str):
                self._data.pop(key, None)
            else:
                raise WALCorruptionError(f"Invalid WAL operation at byte offset {offset}: {record!r}")

            offset = payload_end
            valid_end = offset

    def _truncate_tail(self, size: int) -> None:
        with self.log_path.open("r+b") as handle:
            handle.truncate(size)
            handle.flush()
            os.fsync(handle.fileno())

    def compact(self) -> None:
        """Rewrite the WAL atomically to retain only currently live key-value pairs."""
        fd, tmp_name = tempfile.mkstemp(
            prefix=f"{self.log_path.name}.",
            suffix=".compact.tmp",
            dir=self.log_path.parent,
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                for key in sorted(self._data):
                    handle.write(
                        self._encode_frame({"op": "put", "key": key, "value": self._data[key]})
                    )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self.log_path)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
