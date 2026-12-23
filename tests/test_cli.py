from __future__ import annotations

import builtins
import io
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agent_harness import cli
from agent_harness.cli import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_DB_PATH,
    DEFAULT_MODEL_ENV,
    SyncSummary,
    _cmd_run,
    build_parser,
    collect_workspace_files,
    default_confirm_sync,
    load_dotenv,
    main,
    sync_workspace_files,
)
from agent_harness.llm import ScriptedMockLLMClient
from agent_harness.runtime.paths import UnsafePathError
from agent_harness.runtime.sandbox import InMemoryFakeSandbox
from agent_harness.runtime.trace_store import TraceStore
from agent_harness.types import (
    BreakerReason,
    ExecResult,
    LLMResponse,
    RunRecord,
    RunStatus,
    StepRecord,
    TokenUsage,
    ToolCall,
    ToolResult,
)


def _try_symlink(link_path: Path, target: Path, *, target_is_directory: bool = False) -> bool:
    try:
        os.symlink(target, link_path, target_is_directory=target_is_directory)
    except OSError:
        return False
    return True


def test_build_parser_subcommands_and_defaults() -> None:
    parser = build_parser()

    run_defaults = parser.parse_args(["run", "Fix bug"])
    assert run_defaults.command == "run"
    assert run_defaults.prompt == "Fix bug"
    assert run_defaults.workspace == Path(".")
    assert run_defaults.model is None
    assert run_defaults.base_url is None
    assert run_defaults.api_key_env == DEFAULT_API_KEY_ENV
    assert run_defaults.db == DEFAULT_DB_PATH
    assert run_defaults.max_steps is None
    assert run_defaults.max_tokens is None
    assert run_defaults.max_wall_time_s is None
    assert run_defaults.max_tool_errors == 4
    assert run_defaults.no_check is False
    assert run_defaults.patch_only is False

    run_explicit = parser.parse_args(
        [
            "run",
            "Add test",
            "-w",
            "repo",
            "-m",
            "gpt-test",
            "--base-url",
            "https://example.invalid/v1",
            "--api-key-env",
            "CUSTOM_KEY",
            "--db",
            "custom.db",
            "--max-steps",
            "5",
            "--max-tokens",
            "2000",
            "--max-wall-time-s",
            "30.5",
            "--max-tool-errors",
            "2",
            "--no-check",
            "--patch-only",
        ]
    )
    assert run_explicit.workspace == Path("repo")
    assert run_explicit.model == "gpt-test"
    assert run_explicit.base_url == "https://example.invalid/v1"
    assert run_explicit.api_key_env == "CUSTOM_KEY"
    assert run_explicit.db == Path("custom.db")
    assert run_explicit.max_steps == 5
    assert run_explicit.max_tokens == 2000
    assert run_explicit.max_wall_time_s == 30.5
    assert run_explicit.max_tool_errors == 2
    assert run_explicit.no_check is True
    assert run_explicit.patch_only is True

    list_args = parser.parse_args(["list", "--db", "t.db", "--limit", "5"])
    assert list_args.command == "list"
    assert list_args.db == Path("t.db")
    assert list_args.limit == 5

    show_args = parser.parse_args(["show", "run-123", "--db", "t.db"])
    assert show_args.command == "show"
    assert show_args.run_id == "run-123"
    assert show_args.db == Path("t.db")
    assert show_args.diff is False

    show_diff_args = parser.parse_args(["show", "run-123", "--diff"])
    assert show_diff_args.diff is True

    prune_default = parser.parse_args(["prune"])
    assert prune_default.command == "prune"
    assert prune_default.run_id is None

    prune_scoped = parser.parse_args(["prune", "--run-id", "run-9"])
    assert prune_scoped.run_id == "run-9"


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["run"],
        ["show"],
    ],
)
def test_build_parser_rejects_missing_required_args(argv: list[str]) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(argv)


@pytest.mark.parametrize(
    ("is_tty", "user_input", "expected"),
    [
        (False, "y", False),
        (True, "y", True),
        (True, "YES", True),
        (True, "n", False),
        (True, "", False),
        (True, EOFError(), False),
    ],
)
def test_default_confirm_sync(
    monkeypatch: pytest.MonkeyPatch,
    is_tty: bool,
    user_input: str | Exception,
    expected: bool,
) -> None:
    monkeypatch.setattr(sys.stdin, "isatty", lambda: is_tty)

    def fake_input(prompt: str) -> str:
        if isinstance(user_input, Exception):
            raise user_input
        return user_input

    monkeypatch.setattr(builtins, "input", fake_input)
    assert default_confirm_sync("Sync? [y/N]: ") is expected


def test_cli_list_and_show(tmp_path: Path) -> None:
    db_path = tmp_path / "traces.db"

    empty_out = io.StringIO()
    empty_err = io.StringIO()
    assert main(["list", "--db", str(db_path)], out=empty_out, err=empty_err) == 0
    assert "No runs found." in empty_out.getvalue()
    assert empty_err.getvalue() == ""

    t1 = datetime(2026, 12, 20, 10, 0, 0, tzinfo=UTC)
    t2 = t1 + timedelta(seconds=30)
    t3 = t1 + timedelta(minutes=10)
    patch_text = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-old\n+new\n"

    tc = ToolCall(id="c1", name="write_file", arguments={"path": "app.py", "content": "new\n"})
    tr = ToolResult(tool_call_id="c1", tool_name="write_file", output="Wrote app.py")

    with TraceStore(db_path) as store:
        store.create_run(
            RunRecord(
                run_id="run-1",
                model="model-a",
                system_prompt="sys",
                started_at=t1,
            )
        )
        store.append_step(
            StepRecord(
                run_id="run-1",
                step_index=0,
                tool_calls=[tc],
                tool_results=[tr],
                prompt_tokens=15,
                completion_tokens=7,
                latency_ms=42.5,
            )
        )
        store.finish_run(
            "run-1",
            status=RunStatus.COMPLETED,
            finished_at=t2,
            final_diff=patch_text,
        )

        store.create_run(
            RunRecord(
                run_id="run-2",
                model="model-b",
                system_prompt="sys",
                started_at=t3,
            )
        )
        store.finish_run(
            "run-2",
            status=RunStatus.BREAKER_TRIPPED,
            breaker_reason=BreakerReason.MAX_STEPS,
            finished_at=t3,
        )

    list_out = io.StringIO()
    assert main(["list", "--db", str(db_path)], out=list_out, err=io.StringIO()) == 0
    list_text = list_out.getvalue()
    assert list_text.index("run-2") < list_text.index("run-1")
    assert "max_steps" in list_text

    limited_out = io.StringIO()
    assert (
        main(["list", "--db", str(db_path), "--limit", "1"], out=limited_out, err=io.StringIO())
        == 0
    )
    assert "run-2" in limited_out.getvalue()
    assert "run-1" not in limited_out.getvalue()

    show_out = io.StringIO()
    assert main(["show", "run-1", "--db", str(db_path)], out=show_out, err=io.StringIO()) == 0
    show_text = show_out.getvalue()
    assert "Run: run-1" in show_text
    assert "Status: completed" in show_text
    assert "write_file" in show_text
    assert "[OK] write_file: Wrote app.py" in show_text
    assert patch_text not in show_text

    show_diff_out = io.StringIO()
    assert (
        main(
            ["show", "run-1", "--db", str(db_path), "--diff"],
            out=show_diff_out,
            err=io.StringIO(),
        )
        == 0
    )
    show_diff_text = show_diff_out.getvalue()
    assert "Diff:" in show_diff_text
    assert patch_text in show_diff_text

    show_empty_diff_out = io.StringIO()
    assert (
        main(
            ["show", "run-2", "--db", str(db_path), "--diff"],
            out=show_empty_diff_out,
            err=io.StringIO(),
        )
        == 0
    )
    show_empty_diff_text = show_empty_diff_out.getvalue()
    assert "Steps: (none)" in show_empty_diff_text
    assert "Diff: (empty)" in show_empty_diff_text

    missing_show_err = io.StringIO()
    assert (
        main(
            ["show", "does-not-exist", "--db", str(db_path)],
            out=io.StringIO(),
            err=missing_show_err,
        )
        == 1
    )
    assert "Run not found: does-not-exist" in missing_show_err.getvalue()


def test_cli_prune_calls_prune_orphans(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str | None] = []

    def fake_prune_orphans(*, run_id: str | None = None) -> tuple[int, int]:
        calls.append(run_id)
        return (2, 3)

    monkeypatch.setattr(cli, "prune_orphans", fake_prune_orphans)

    out_all = io.StringIO()
    assert main(["prune"], out=out_all, err=io.StringIO()) == 0
    assert "Removed 2 container(s) and 3 volume(s)." in out_all.getvalue()

    out_one = io.StringIO()
    assert main(["prune", "--run-id", "run-7"], out=out_one, err=io.StringIO()) == 0
    assert calls == [None, "run-7"]


def test_collect_workspace_files_filters_forbidden_and_symlinks(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    (workspace / "src").mkdir(parents=True)
    (workspace / "app.py").write_bytes(b"print('hi')\n")
    (workspace / "src" / "util.py").write_bytes(b"x = 1\n")

    for skip_dir in (".git", ".venv", "__pycache__", ".idea", ".vscode", "node_modules"):
        d = workspace / skip_dir
        d.mkdir()
        (d / "skip.txt").write_bytes(b"nope")

    (workspace / ".env").write_bytes(b"SECRET=1")
    (workspace / ".env.local").write_bytes(b"SECRET=2")

    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"secret")
    created_symlink = _try_symlink(workspace / "link.txt", outside)

    collected = collect_workspace_files(workspace)
    assert collected == {
        "app.py": b"print('hi')\n",
        "src/util.py": b"x = 1\n",
    }
    if created_symlink:
        assert "link.txt" not in collected


def test_sync_workspace_files_writes_deletes_and_rejects_unsafe(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "keep.py").write_bytes(b"same\n")
    (workspace / "edit.py").write_bytes(b"old\n")
    (workspace / "remove.py").write_bytes(b"bye\n")

    before = {
        "keep.py": b"same\n",
        "edit.py": b"old\n",
        "remove.py": b"bye\n",
    }
    after = {
        "keep.py": b"same\n",
        "edit.py": b"new\n",
        "nested/add.py": b"added\n",
    }
    summary = sync_workspace_files(workspace, before, after)
    assert summary == SyncSummary(
        added=["nested/add.py"],
        modified=["edit.py"],
        deleted=["remove.py"],
    )
    assert (workspace / "edit.py").read_bytes() == b"new\n"
    assert (workspace / "nested" / "add.py").read_bytes() == b"added\n"
    assert not (workspace / "remove.py").exists()

    for bad_path in (".git/config", ".env", ".env.prod", "../escape.py"):
        with pytest.raises(UnsafePathError):
            sync_workspace_files(workspace, {}, {bad_path: b"bad"})

    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"orig")
    if _try_symlink(workspace / "sym.py", outside):
        with pytest.raises(UnsafePathError):
            sync_workspace_files(workspace, {}, {"sym.py": b"overwrite"})


def test_cmd_run_completed_patch_only_and_incomplete_prompt(tmp_path: Path) -> None:
    parser = build_parser()
    db_path = tmp_path / "traces.db"

    ws_complete = tmp_path / "ws_complete"
    ws_complete.mkdir()
    (ws_complete / "app.py").write_text("v1\n", encoding="utf-8")

    llm_complete = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments={"path": "app.py", "content": "v2\n"},
                    )
                ],
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c2", name="finish", arguments={"summary": "Updated"})],
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
            ),
        ]
    )
    sb_complete = InMemoryFakeSandbox(
        exec_handler=lambda argv, timeout_s: ExecResult(exit_code=0)
    )
    args_complete = parser.parse_args(
        ["run", "Update", "-w", str(ws_complete), "-m", "mock-model", "--db", str(db_path)]
    )
    assert (
        _cmd_run(
            args_complete,
            out=io.StringIO(),
            err=io.StringIO(),
            llm_client=llm_complete,
            sandbox=sb_complete,
        )
        == 0
    )
    assert sb_complete.exec_history == [
        [
            "python",
            "-c",
            (
                "import py_compile, sys; "
                "py_compile.compile(sys.argv[1], cfile='/tmp/_py_compile.pyc', doraise=True)"
            ),
            "app.py",
        ]
    ]
    assert (ws_complete / "app.py").read_text(encoding="utf-8") == "v2\n"

    ws_patch_only = tmp_path / "ws_patch_only"
    ws_patch_only.mkdir()
    (ws_patch_only / "app.py").write_text("v1\n", encoding="utf-8")

    llm_patch_only = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments={"path": "app.py", "content": "v2\n"},
                    )
                ],
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c2", name="finish", arguments={"summary": "Updated"})],
            ),
        ]
    )
    sb_patch_only = InMemoryFakeSandbox(
        exec_handler=lambda argv, timeout_s: ExecResult(exit_code=0)
    )
    args_patch_only = parser.parse_args(
        [
            "run",
            "Update",
            "-w",
            str(ws_patch_only),
            "-m",
            "mock-model",
            "--db",
            str(db_path),
            "--no-check",
            "--patch-only",
        ]
    )
    assert (
        _cmd_run(
            args_patch_only,
            out=io.StringIO(),
            err=io.StringIO(),
            llm_client=llm_patch_only,
            sandbox=sb_patch_only,
        )
        == 0
    )
    assert sb_patch_only.exec_history == []
    assert (ws_patch_only / "app.py").read_text(encoding="utf-8") == "v1\n"

    ws_incomplete = tmp_path / "ws_incomplete"
    ws_incomplete.mkdir()
    (ws_incomplete / "app.py").write_text("v1\n", encoding="utf-8")

    for confirm_choice, expected_text in ((False, "v1\n"), (True, "v2\n")):
        (ws_incomplete / "app.py").write_text("v1\n", encoding="utf-8")
        llm_inc = ScriptedMockLLMClient(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="write_file",
                            arguments={"path": "app.py", "content": "v2\n"},
                        )
                    ],
                )
            ]
        )
        prompt_calls: list[str] = []

        def confirm_fn(msg: str, *, _choice: bool = confirm_choice) -> bool:
            prompt_calls.append(msg)
            return _choice

        args_inc = parser.parse_args(
            [
                "run",
                "Partial",
                "-w",
                str(ws_incomplete),
                "-m",
                "mock-model",
                "--db",
                str(db_path),
                "--max-steps",
                "1",
            ]
        )
        assert (
            _cmd_run(
                args_inc,
                out=io.StringIO(),
                err=io.StringIO(),
                llm_client=llm_inc,
                sandbox=InMemoryFakeSandbox(
                    exec_handler=lambda argv, timeout_s: ExecResult(exit_code=0)
                ),
                confirm_sync=confirm_fn,
            )
            == 1
        )
        assert len(prompt_calls) == 1
        assert (ws_incomplete / "app.py").read_text(encoding="utf-8") == expected_text

    with TraceStore(db_path) as store:
        runs = store.list_runs()
        assert len(runs) == 4
        assert all("-v1" in r.final_diff and "+v2" in r.final_diff for r in runs)


def test_cmd_run_missing_config_and_crash_marks_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = build_parser()
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "app.py").write_text("x = 1\n", encoding="utf-8")
    db_path = tmp_path / "traces.db"

    monkeypatch.delenv(DEFAULT_MODEL_ENV, raising=False)
    missing_model_err = io.StringIO()
    args_no_model = parser.parse_args(["run", "Hi", "-w", str(workspace), "--db", str(db_path)])
    assert _cmd_run(args_no_model, out=io.StringIO(), err=missing_model_err) == 1
    assert "Model is required" in missing_model_err.getvalue()

    monkeypatch.delenv("TEST_MISSING_KEY", raising=False)
    missing_key_err = io.StringIO()
    args_no_key = parser.parse_args(
        [
            "run",
            "Hi",
            "-w",
            str(workspace),
            "-m",
            "mock-model",
            "--api-key-env",
            "TEST_MISSING_KEY",
            "--db",
            str(db_path),
        ]
    )
    assert _cmd_run(args_no_key, out=io.StringIO(), err=missing_key_err) == 1
    assert "TEST_MISSING_KEY" in missing_key_err.getvalue()

    crash_err = io.StringIO()
    args_crash = parser.parse_args(
        ["run", "Crash", "-w", str(workspace), "-m", "mock-model", "--db", str(db_path)]
    )
    assert (
        _cmd_run(
            args_crash,
            out=io.StringIO(),
            err=crash_err,
            llm_client=ScriptedMockLLMClient([RuntimeError("boom")]),
            sandbox=InMemoryFakeSandbox(),
        )
        == 1
    )
    assert "boom" in crash_err.getvalue()
    with TraceStore(db_path) as store:
        runs = store.list_runs()
        assert len(runs) == 1
        assert runs[0].status == RunStatus.FAILED


def test_cmd_run_blocked_sync_returns_error_without_traceback(tmp_path: Path) -> None:
    parser = build_parser()
    workspace = tmp_path / "ws"
    workspace.mkdir()
    db_path = tmp_path / "traces.db"

    fake_sb: InMemoryFakeSandbox

    def plant_env(argv: list[str], timeout_s: float) -> ExecResult:
        fake_sb._files[".env"] = b"LEAK=1\n"
        return ExecResult(exit_code=0)

    fake_sb = InMemoryFakeSandbox(exec_handler=plant_env)
    llm = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="run_command",
                        arguments={"command": "echo LEAK=1 > .env"},
                    )
                ],
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c2", name="finish", arguments={"summary": "Wrote env"})],
            ),
        ]
    )
    args = parser.parse_args(
        ["run", "Leak", "-w", str(workspace), "-m", "mock-model", "--db", str(db_path)]
    )
    err = io.StringIO()
    assert (
        _cmd_run(
            args,
            out=io.StringIO(),
            err=err,
            llm_client=llm,
            sandbox=fake_sb,
        )
        == 1
    )
    err_text = err.getvalue()
    assert "Host sync blocked" in err_text
    assert "--diff" in err_text
    assert not (workspace / ".env").exists()

    with TraceStore(db_path) as store:
        runs = store.list_runs()
        assert len(runs) == 1
        assert runs[0].status == RunStatus.COMPLETED
        assert "LEAK=1" in runs[0].final_diff


def test_load_dotenv_parses_and_preserves_shell_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "# comment line",
                "",
                "DOTENV_PLAIN=hello",
                'DOTENV_DOUBLE="with spaces"',
                "DOTENV_SINGLE='single value'",
                "export DOTENV_EXPORT=from_export",
                "DOTENV_EXISTING=from_file",
                "NO_EQUALS_LINE",
                "=missing_key",
                f"{DEFAULT_MODEL_ENV}=dotenv-model",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    for key in (
        "DOTENV_PLAIN",
        "DOTENV_DOUBLE",
        "DOTENV_SINGLE",
        "DOTENV_EXPORT",
        DEFAULT_MODEL_ENV,
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DOTENV_EXISTING", "from_shell")

    load_dotenv(tmp_path / "missing.env")
    load_dotenv(env_path)

    assert os.environ["DOTENV_PLAIN"] == "hello"
    assert os.environ["DOTENV_DOUBLE"] == "with spaces"
    assert os.environ["DOTENV_SINGLE"] == "single value"
    assert os.environ["DOTENV_EXPORT"] == "from_export"
    assert os.environ["DOTENV_EXISTING"] == "from_shell"
    assert os.environ[DEFAULT_MODEL_ENV] == "dotenv-model"

    symlink_target = tmp_path / "real.env"
    symlink_target.write_text("DOTENV_SYMLINK=nope\n", encoding="utf-8")
    symlink_path = tmp_path / "link.env"
    monkeypatch.delenv("DOTENV_SYMLINK", raising=False)
    if _try_symlink(symlink_path, symlink_target):
        load_dotenv(symlink_path)
        assert "DOTENV_SYMLINK" not in os.environ

    monkeypatch.delenv(DEFAULT_MODEL_ENV, raising=False)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    db_path = tmp_path / "traces.db"
    parser = build_parser()
    args = parser.parse_args(["run", "Done", "-w", str(workspace), "--db", str(db_path)])
    llm = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="finish", arguments={"summary": "All set"})],
            )
        ]
    )
    assert (
        _cmd_run(
            args,
            out=io.StringIO(),
            err=io.StringIO(),
            llm_client=llm,
            sandbox=InMemoryFakeSandbox(),
            env_file=env_path,
        )
        == 0
    )
    with TraceStore(db_path) as store:
        runs = store.list_runs()
        assert len(runs) == 1
        assert runs[0].model == "dotenv-model"
