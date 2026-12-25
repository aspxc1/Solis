from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

from pydantic import BaseModel

from agent_harness.types import (
    BreakerReason,
    ChatMessage,
    MessageRole,
    RunRecord,
    RunStatus,
    StepRecord,
    ToolCall,
    ToolResult,
)

SCHEMA_VERSION = 1


class TraceStoreError(RuntimeError):
    pass


class SchemaVersionError(TraceStoreError):
    pass


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    image_id TEXT,
    system_prompt TEXT NOT NULL,
    temperature REAL NOT NULL,
    status TEXT NOT NULL,
    breaker_reason TEXT,
    parent_run_id TEXT,
    forked_from_step INTEGER,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    final_diff TEXT NOT NULL DEFAULT '',
    started_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS steps (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    step_index INTEGER NOT NULL,
    tool_calls_json TEXT NOT NULL,
    tool_results_json TEXT NOT NULL,
    pre_snapshot_hash TEXT,
    post_snapshot_hash TEXT,
    diff_patch TEXT NOT NULL DEFAULT '',
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    error_text TEXT,
    PRIMARY KEY (run_id, step_index)
);

CREATE TABLE IF NOT EXISTS messages (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    step_index INTEGER,
    role TEXT NOT NULL,
    content TEXT,
    tool_calls_json TEXT NOT NULL,
    tool_call_id TEXT,
    name TEXT,
    PRIMARY KEY (run_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_messages_run_step ON messages(run_id, step_index, seq);
"""


def _dump_models(items: Sequence[BaseModel]) -> str:
    return json.dumps([item.model_dump(mode="json") for item in items])


def _row_to_run(row: sqlite3.Row) -> RunRecord:
    raw_reason = row["breaker_reason"]
    raw_finished = row["finished_at"]
    return RunRecord(
        run_id=str(row["run_id"]),
        model=str(row["model"]),
        image_id=str(row["image_id"]) if row["image_id"] is not None else None,
        system_prompt=str(row["system_prompt"]),
        temperature=float(row["temperature"]),
        status=RunStatus(str(row["status"])),
        breaker_reason=BreakerReason(str(raw_reason)) if raw_reason is not None else None,
        parent_run_id=(
            str(row["parent_run_id"]) if row["parent_run_id"] is not None else None
        ),
        forked_from_step=(
            int(row["forked_from_step"]) if row["forked_from_step"] is not None else None
        ),
        total_tokens=int(row["total_tokens"]),
        final_diff=str(row["final_diff"]),
        started_at=datetime.fromisoformat(str(row["started_at"])),
        finished_at=(
            datetime.fromisoformat(str(raw_finished)) if raw_finished is not None else None
        ),
    )


def _row_to_message(row: sqlite3.Row) -> ChatMessage:
    raw_calls = json.loads(str(row["tool_calls_json"]))
    return ChatMessage(
        role=MessageRole(str(row["role"])),
        content=str(row["content"]) if row["content"] is not None else None,
        tool_calls=[ToolCall.model_validate(item) for item in raw_calls],
        tool_call_id=(
            str(row["tool_call_id"]) if row["tool_call_id"] is not None else None
        ),
        name=str(row["name"]) if row["name"] is not None else None,
    )


def _row_to_step(row: sqlite3.Row, delta_messages: list[ChatMessage]) -> StepRecord:
    raw_calls = json.loads(str(row["tool_calls_json"]))
    raw_results = json.loads(str(row["tool_results_json"]))
    return StepRecord(
        run_id=str(row["run_id"]),
        step_index=int(row["step_index"]),
        messages=delta_messages,
        tool_calls=[ToolCall.model_validate(item) for item in raw_calls],
        tool_results=[ToolResult.model_validate(item) for item in raw_results],
        pre_snapshot_hash=(
            str(row["pre_snapshot_hash"]) if row["pre_snapshot_hash"] is not None else None
        ),
        post_snapshot_hash=(
            str(row["post_snapshot_hash"]) if row["post_snapshot_hash"] is not None else None
        ),
        diff_patch=str(row["diff_patch"]),
        prompt_tokens=int(row["prompt_tokens"]),
        completion_tokens=int(row["completion_tokens"]),
        latency_ms=float(row["latency_ms"]),
        error_text=str(row["error_text"]) if row["error_text"] is not None else None,
    )


class TraceStore:
    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._connections: list[sqlite3.Connection] = []
        try:
            self._init_schema()
        except Exception:
            self.close()
            raise

    @property
    def db_path(self) -> Path:
        return self._db_path

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _register_connection(self, conn: sqlite3.Connection) -> None:
        self._local.conn = conn
        with self._lock:
            self._connections.append(conn)

    def close(self) -> None:
        with self._lock:
            connections = list(self._connections)
            self._connections.clear()
        self._local.conn = None
        for conn in connections:
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        cached: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if cached is not None:
            return cached

        # Thread-local connections run all queries; check_same_thread=False allows
        # close() to close finished worker connections from the main thread.
        conn = sqlite3.connect(
            self._db_path,
            isolation_level=None,
            timeout=5.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA foreign_keys = ON")
        self._register_connection(conn)
        return conn

    @contextmanager
    def _write_transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise

    def _init_schema(self) -> None:
        conn = self._connect()
        conn.executescript(_SCHEMA_SQL)
        with self._write_transaction() as tx:
            rows = tx.execute("SELECT version FROM schema_version").fetchall()
            if not rows:
                tx.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
                return
            found = int(rows[0]["version"])
            if len(rows) != 1 or found != SCHEMA_VERSION:
                raise SchemaVersionError(
                    f"Unsupported trace store schema version: {found} (expected {SCHEMA_VERSION})"
                )

    @staticmethod
    def _insert_messages(
        conn: sqlite3.Connection,
        run_id: str,
        messages: Sequence[ChatMessage],
        *,
        start_seq: int,
        step_index: int | None,
    ) -> None:
        if not messages:
            return
        rows = [
            (
                run_id,
                start_seq + offset,
                step_index,
                msg.role.value,
                msg.content,
                _dump_models(msg.tool_calls),
                msg.tool_call_id,
                msg.name,
            )
            for offset, msg in enumerate(messages)
        ]
        conn.executemany(
            """
            INSERT INTO messages (
                run_id, seq, step_index, role, content, tool_calls_json, tool_call_id, name
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    def create_run(
        self,
        run: RunRecord,
        initial_messages: Sequence[ChatMessage] = (),
    ) -> None:
        with self._write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, model, image_id, system_prompt, temperature, status,
                    breaker_reason, parent_run_id, forked_from_step, total_tokens,
                    final_diff, started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.model,
                    run.image_id,
                    run.system_prompt,
                    run.temperature,
                    run.status.value,
                    run.breaker_reason.value if run.breaker_reason is not None else None,
                    run.parent_run_id,
                    run.forked_from_step,
                    run.total_tokens,
                    run.final_diff,
                    run.started_at.isoformat(),
                    run.finished_at.isoformat() if run.finished_at is not None else None,
                ),
            )
            self._insert_messages(
                conn,
                run.run_id,
                initial_messages,
                start_seq=0,
                step_index=None,
            )

    def append_step(self, step: StepRecord) -> None:
        with self._write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO steps (
                    run_id, step_index, tool_calls_json, tool_results_json,
                    pre_snapshot_hash, post_snapshot_hash, diff_patch,
                    prompt_tokens, completion_tokens, latency_ms, error_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    step.run_id,
                    step.step_index,
                    _dump_models(step.tool_calls),
                    _dump_models(step.tool_results),
                    step.pre_snapshot_hash,
                    step.post_snapshot_hash,
                    step.diff_patch,
                    step.prompt_tokens,
                    step.completion_tokens,
                    step.latency_ms,
                    step.error_text,
                ),
            )
            if step.messages:
                row = conn.execute(
                    "SELECT COALESCE(MAX(seq), -1) + 1 AS next_seq FROM messages WHERE run_id = ?",
                    (step.run_id,),
                ).fetchone()
                assert row is not None
                self._insert_messages(
                    conn,
                    step.run_id,
                    step.messages,
                    start_seq=int(row["next_seq"]),
                    step_index=step.step_index,
                )
            conn.execute(
                "UPDATE runs SET total_tokens = total_tokens + ? WHERE run_id = ?",
                (step.prompt_tokens + step.completion_tokens, step.run_id),
            )

    def add_run_tokens(self, run_id: str, delta_tokens: int) -> None:
        if delta_tokens <= 0:
            return
        with self._write_transaction() as conn:
            conn.execute(
                "UPDATE runs SET total_tokens = total_tokens + ? WHERE run_id = ?",
                (delta_tokens, run_id),
            )

    def append_messages(
        self,
        run_id: str,
        messages: Sequence[ChatMessage],
        *,
        step_index: int | None = None,
    ) -> None:
        if not messages:
            return
        with self._write_transaction() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(seq), -1) + 1 AS next_seq FROM messages WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            assert row is not None
            self._insert_messages(
                conn,
                run_id,
                messages,
                start_seq=int(row["next_seq"]),
                step_index=step_index,
            )

    def finish_run(
        self,
        run_id: str,
        *,
        status: RunStatus,
        breaker_reason: BreakerReason | None = None,
        finished_at: datetime | None = None,
        final_diff: str | None = None,
    ) -> None:
        resolved_finished_at = finished_at if finished_at is not None else datetime.now(UTC)
        with self._write_transaction() as conn:
            if final_diff is not None:
                cursor = conn.execute(
                    """
                    UPDATE runs
                    SET status = ?, breaker_reason = ?, finished_at = ?, final_diff = ?
                    WHERE run_id = ?
                    """,
                    (
                        status.value,
                        breaker_reason.value if breaker_reason is not None else None,
                        resolved_finished_at.isoformat(),
                        final_diff,
                        run_id,
                    ),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE runs
                    SET status = ?, breaker_reason = ?, finished_at = ?
                    WHERE run_id = ?
                    """,
                    (
                        status.value,
                        breaker_reason.value if breaker_reason is not None else None,
                        resolved_finished_at.isoformat(),
                        run_id,
                    ),
                )
            if cursor.rowcount == 0:
                raise KeyError(run_id)

    def get_run(self, run_id: str) -> RunRecord | None:
        row = self._connect().execute(
            "SELECT * FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        return _row_to_run(row) if row is not None else None

    def list_runs(self, *, limit: int = 50) -> list[RunRecord]:
        rows = self._connect().execute(
            "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [_row_to_run(row) for row in rows]

    def get_steps(self, run_id: str) -> list[StepRecord]:
        conn = self._connect()
        step_rows = conn.execute(
            "SELECT * FROM steps WHERE run_id = ? ORDER BY step_index ASC",
            (run_id,),
        ).fetchall()
        msg_rows = conn.execute(
            """
            SELECT * FROM messages
            WHERE run_id = ? AND step_index IS NOT NULL
            ORDER BY seq ASC
            """,
            (run_id,),
        ).fetchall()
        by_step: dict[int, list[ChatMessage]] = {}
        for row in msg_rows:
            step_idx = int(row["step_index"])
            by_step.setdefault(step_idx, []).append(_row_to_message(row))
        return [_row_to_step(row, by_step.get(int(row["step_index"]), [])) for row in step_rows]

    def get_messages(
        self,
        run_id: str,
        *,
        up_to_step: int | None = None,
    ) -> list[ChatMessage]:
        conn = self._connect()
        if up_to_step is None:
            rows = conn.execute(
                "SELECT * FROM messages WHERE run_id = ? ORDER BY seq ASC",
                (run_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM messages
                WHERE run_id = ? AND (step_index IS NULL OR step_index <= ?)
                ORDER BY seq ASC
                """,
                (run_id, up_to_step),
            ).fetchall()
        return [_row_to_message(row) for row in rows]
