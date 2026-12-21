from __future__ import annotations

import sqlite3
import threading
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agent_harness.llm import ScriptedMockLLMClient
from agent_harness.runtime.agent_loop import AgentLoop, LoopTurn
from agent_harness.runtime.sandbox import InMemoryFakeSandbox
from agent_harness.runtime.trace_store import SCHEMA_VERSION, SchemaVersionError, TraceStore
from agent_harness.types import (
    BreakerReason,
    ChatMessage,
    LLMResponse,
    MessageRole,
    RunRecord,
    RunStatus,
    StepRecord,
    TokenUsage,
    ToolCall,
    ToolResult,
)


def test_trace_store_wal_pragmas_and_schema_version(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "traces.db"
    with TraceStore(db_path) as store:
        conn = store._connect()
        assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
        assert int(conn.execute("PRAGMA foreign_keys").fetchone()[0]) == 1
        assert int(conn.execute("PRAGMA busy_timeout").fetchone()[0]) == 5000
        assert int(conn.execute("PRAGMA synchronous").fetchone()[0]) == 1
        version = conn.execute("SELECT version FROM schema_version").fetchone()[0]
        assert int(version) == SCHEMA_VERSION

    with TraceStore(db_path) as reopened:
        assert reopened.list_runs() == []

    with closing(sqlite3.connect(db_path, isolation_level=None)) as raw_conn:
        raw_conn.execute("UPDATE schema_version SET version = 999")

    with pytest.raises(SchemaVersionError):
        TraceStore(db_path)


def test_trace_store_run_step_message_round_trip(tmp_path: Path) -> None:
    db_path = tmp_path / "traces.db"
    t1 = datetime(2026, 12, 17, 10, 0, 0, tzinfo=UTC)
    t2 = t1 + timedelta(seconds=12)
    t3 = t1 + timedelta(minutes=5)

    initial_msgs = [
        ChatMessage(role=MessageRole.SYSTEM, content="You are an agent."),
        ChatMessage(role=MessageRole.USER, content="Fix bug."),
    ]
    run1 = RunRecord(
        run_id="run-1",
        model="gpt-4o-mini",
        image_id="sha256:" + "a" * 64,
        system_prompt="You are an agent.",
        temperature=0.0,
        started_at=t1,
    )
    run2 = RunRecord(
        run_id="run-2",
        model="gpt-4o-mini",
        system_prompt="You are an agent.",
        started_at=t3,
    )

    tc0 = ToolCall(id="call-0", name="list_files", arguments={"path": "."})
    tr0 = ToolResult(tool_call_id="call-0", tool_name="list_files", output="app.py")
    msg_a0 = ChatMessage(role=MessageRole.ASSISTANT, content=None, tool_calls=[tc0])
    msg_t0 = ChatMessage(
        role=MessageRole.TOOL, content="app.py", tool_call_id="call-0", name="list_files"
    )
    step0 = StepRecord(
        run_id="run-1",
        step_index=0,
        messages=[msg_a0, msg_t0],
        tool_calls=[tc0],
        tool_results=[tr0],
        prompt_tokens=10,
        completion_tokens=5,
        latency_ms=120.0,
    )

    tc1 = ToolCall(id="call-1", name="finish", arguments={"summary": "Done"})
    tr1 = ToolResult(tool_call_id="call-1", tool_name="finish", output="Done")
    msg_a1 = ChatMessage(role=MessageRole.ASSISTANT, content=None, tool_calls=[tc1])
    msg_t1 = ChatMessage(
        role=MessageRole.TOOL, content="Done", tool_call_id="call-1", name="finish"
    )
    step1 = StepRecord(
        run_id="run-1",
        step_index=1,
        messages=[msg_a1, msg_t1],
        tool_calls=[tc1],
        tool_results=[tr1],
        pre_snapshot_hash="a" * 64,
        post_snapshot_hash="b" * 64,
        diff_patch="--- a/app.py\n+++ b/app.py\n",
        prompt_tokens=20,
        completion_tokens=8,
        latency_ms=95.5,
    )

    with TraceStore(db_path) as store:
        store.create_run(run1, initial_messages=initial_msgs)
        store.append_step(step0)
        store.append_step(step1)
        store.finish_run(
            run1.run_id,
            status=RunStatus.COMPLETED,
            finished_at=t2,
            final_diff="--- a/app.py\n+++ b/app.py\n",
        )
        store.create_run(run2)
        store.finish_run(
            run2.run_id,
            status=RunStatus.BREAKER_TRIPPED,
            breaker_reason=BreakerReason.MAX_STEPS,
            finished_at=t3,
        )
        loaded2 = store.get_run("run-2")
        assert loaded2 is not None
        assert loaded2.status == RunStatus.BREAKER_TRIPPED
        assert loaded2.breaker_reason == BreakerReason.MAX_STEPS
        assert loaded2.final_diff == ""

        assert store.get_run("missing") is None
        with pytest.raises(KeyError):
            store.finish_run("missing", status=RunStatus.FAILED)

        loaded = store.get_run("run-1")
        assert loaded is not None
        assert loaded.status == RunStatus.COMPLETED
        assert loaded.breaker_reason is None
        assert loaded.total_tokens == 43
        assert loaded.final_diff == "--- a/app.py\n+++ b/app.py\n"
        assert loaded.finished_at == t2

        listed_all = store.list_runs()
        assert [r.run_id for r in listed_all] == ["run-2", "run-1"]
        listed_one = store.list_runs(limit=1)
        assert [r.run_id for r in listed_one] == ["run-2"]

        steps = store.get_steps("run-1")
        assert steps == [step0, step1]

        assert store.get_messages("run-1") == [
            *initial_msgs,
            msg_a0,
            msg_t0,
            msg_a1,
            msg_t1,
        ]
        assert store.get_messages("run-1", up_to_step=0) == [
            *initial_msgs,
            msg_a0,
            msg_t0,
        ]


def test_trace_store_enforces_constraints_and_rolls_back(tmp_path: Path) -> None:
    db_path = tmp_path / "traces.db"
    run = RunRecord(
        run_id="run-1",
        model="mock",
        system_prompt="sys",
        started_at=datetime(2026, 12, 17, 10, 0, 0, tzinfo=UTC),
    )
    msg0 = ChatMessage(role=MessageRole.ASSISTANT, content="hi")
    step0 = StepRecord(
        run_id="run-1",
        step_index=0,
        messages=[msg0],
        prompt_tokens=10,
        completion_tokens=5,
    )
    dup_step0 = StepRecord(
        run_id="run-1",
        step_index=0,
        messages=[ChatMessage(role=MessageRole.ASSISTANT, content="dup")],
        prompt_tokens=99,
        completion_tokens=99,
    )
    orphan_step = StepRecord(
        run_id="no-such-run",
        step_index=0,
        messages=[msg0],
    )

    with TraceStore(db_path) as store:
        store.create_run(run)
        store.append_step(step0)

        with pytest.raises(sqlite3.IntegrityError):
            store.append_step(dup_step0)

        assert store.get_messages("run-1") == [msg0]
        loaded_run = store.get_run("run-1")
        assert loaded_run is not None
        assert loaded_run.total_tokens == 15

        with pytest.raises(sqlite3.IntegrityError):
            store.append_step(orphan_step)


def test_trace_store_concurrent_thread_writes_and_reads(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrent.db"
    now = datetime(2026, 12, 17, 10, 0, 0, tzinfo=UTC)
    with TraceStore(db_path) as store:
        for run_id in ("run-a", "run-b"):
            store.create_run(
                RunRecord(
                    run_id=run_id,
                    model="mock",
                    system_prompt="sys",
                    started_at=now,
                )
            )

        stop_reading = threading.Event()
        errors: list[BaseException] = []

        def _writer(run_id: str) -> None:
            try:
                for step_idx in range(5):
                    store.append_step(
                        StepRecord(
                            run_id=run_id,
                            step_index=step_idx,
                            messages=[
                                ChatMessage(
                                    role=MessageRole.ASSISTANT,
                                    content=f"{run_id}-{step_idx}",
                                )
                            ],
                            prompt_tokens=4,
                            completion_tokens=2,
                        )
                    )
            except BaseException as exc:
                errors.append(exc)

        def _reader() -> None:
            try:
                while not stop_reading.is_set():
                    store.list_runs()
                    store.get_steps("run-a")
                    store.get_messages("run-b")
            except BaseException as exc:
                errors.append(exc)

        reader = threading.Thread(target=_reader)
        writer_a = threading.Thread(target=_writer, args=("run-a",))
        writer_b = threading.Thread(target=_writer, args=("run-b",))
        reader.start()
        writer_a.start()
        writer_b.start()
        writer_a.join()
        writer_b.join()
        stop_reading.set()
        reader.join()

        assert errors == []
        for run_id in ("run-a", "run-b"):
            steps = store.get_steps(run_id)
            assert [s.step_index for s in steps] == [0, 1, 2, 3, 4]
            loaded = store.get_run(run_id)
            assert loaded is not None
            assert loaded.total_tokens == 30


def test_agent_loop_on_turn_persists_live_into_trace_store(tmp_path: Path) -> None:
    db_path = tmp_path / "live.db"
    run_id = "live-run"
    system_prompt = "sys"
    user_prompt = "inspect and finish"
    llm = ScriptedMockLLMClient(
        responses=[
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="list_files", arguments={"path": "."})],
                usage=TokenUsage(prompt_tokens=15, completion_tokens=5),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c2", name="finish", arguments={"summary": "All good"})],
                usage=TokenUsage(prompt_tokens=25, completion_tokens=7),
            ),
        ]
    )

    with TraceStore(db_path) as store, InMemoryFakeSandbox(initial_files={"a.py": b"x=1\n"}) as sb:
        store.create_run(
            RunRecord(
                run_id=run_id,
                model="mock-model",
                system_prompt=system_prompt,
                started_at=datetime(2026, 12, 17, 10, 0, 0, tzinfo=UTC),
            ),
            initial_messages=[
                ChatMessage(role=MessageRole.SYSTEM, content=system_prompt),
                ChatMessage(role=MessageRole.USER, content=user_prompt),
            ],
        )

        def _persist_turn(turn: LoopTurn) -> None:
            usage = turn.response.usage
            store.append_step(
                StepRecord(
                    run_id=run_id,
                    step_index=turn.step_index,
                    messages=list(turn.delta_messages),
                    tool_calls=list(turn.tool_calls),
                    tool_results=list(turn.tool_results),
                    prompt_tokens=usage.prompt_tokens if usage is not None else 0,
                    completion_tokens=usage.completion_tokens if usage is not None else 0,
                    latency_ms=turn.response.latency_ms,
                )
            )

        result = AgentLoop(llm=llm, sandbox=sb, on_turn=_persist_turn).run(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        store.finish_run(
            run_id,
            status=result.status,
            breaker_reason=result.breaker_reason,
        )

        assert result.status == RunStatus.COMPLETED
        assert len(store.get_steps(run_id)) == 2
        assert store.get_messages(run_id) == result.messages
        saved_run = store.get_run(run_id)
        assert saved_run is not None
        assert saved_run.status == RunStatus.COMPLETED
        assert saved_run.breaker_reason is None
        assert saved_run.total_tokens == 52
