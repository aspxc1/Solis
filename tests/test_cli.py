from __future__ import annotations

import io
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from fakes import InMemoryFakeSandbox
from solis import cli
from solis.cli import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_DB_PATH,
    DEFAULT_MODEL_ENV,
    SyncSummary,
    _cmd_run,
    build_parser,
    collect_workspace_files,
    load_dotenv,
    main,
    sync_workspace_files,
)
from solis.llm import ScriptedMockLLMClient
from solis.runtime.paths import UnsafePathError
from solis.runtime.trace_store import TraceStore
from solis.runtime.web_search import WebSearchResult
from solis.types import (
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

    run_defaults = parser.parse_args(["run"])
    assert run_defaults.command == "run"
    assert run_defaults.workspace is None
    assert parser.parse_args(["run", "-w"]).workspace == Path(".")
    assert parser.parse_args(["run", "-w", "-m", "m1"]).workspace == Path(".")
    assert run_defaults.model is None
    assert run_defaults.base_url is None
    assert run_defaults.api_key_env == DEFAULT_API_KEY_ENV
    assert run_defaults.db == DEFAULT_DB_PATH
    assert run_defaults.max_steps is None
    assert run_defaults.max_tokens is None
    assert run_defaults.max_wall_time_s is None
    assert run_defaults.max_tool_errors == 4
    assert run_defaults.compact_at_tokens is None
    assert run_defaults.no_check is False
    assert run_defaults.no_instructions is False
    assert run_defaults.ask_search is False
    assert run_defaults.verbose is False

    run_explicit = parser.parse_args(
        [
            "run",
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
            "--compact-at-tokens",
            "40000",
            "--no-check",
            "--ask-search",
            "-v",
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
    assert run_explicit.compact_at_tokens == 40000
    assert run_explicit.no_check is True
    assert run_explicit.ask_search is True
    assert run_explicit.verbose is True

    list_args = parser.parse_args(["list", "--db", "t.db", "--limit", "5"])
    assert list_args.command == "list"
    assert list_args.db == Path("t.db")
    assert list_args.limit == 5

    show_args = parser.parse_args(["show", "run-123", "--db", "t.db"])
    assert show_args.command == "show"
    assert show_args.run_id == "run-123"
    assert show_args.db == Path("t.db")

    prune_default = parser.parse_args(["prune"])
    assert prune_default.command == "prune"
    assert prune_default.run_id is None

    prune_scoped = parser.parse_args(["prune", "--run-id", "run-9"])
    assert prune_scoped.run_id == "run-9"


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["show"],
    ],
)
def test_build_parser_rejects_missing_required_args(argv: list[str]) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(argv)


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


def test_collect_workspace_files_respects_gitignore(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    (repo / ".gitignore").write_text("dist/\n*.log\n", encoding="utf-8")
    (repo / "tracked.py").write_text("x = 1\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "tracked.py", ".env"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    (repo / "new.py").write_text("y = 2\n", encoding="utf-8")
    (repo / "dist").mkdir()
    (repo / "dist" / "bundle.js").write_text("big\n", encoding="utf-8")
    (repo / "ignored.log").write_text("log\n", encoding="utf-8")

    collected = collect_workspace_files(repo)
    assert sorted(collected.keys()) == [".gitignore", "new.py", "tracked.py"]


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


def test_cmd_run_live_sync_progress_and_breaker(tmp_path: Path) -> None:
    parser = build_parser()
    db_path = tmp_path / "traces.db"

    ws_complete = tmp_path / "ws_complete"
    ws_complete.mkdir()
    (ws_complete / "app.py").write_text("v1\n", encoding="utf-8")

    saw_synced_before_finish: list[bool] = []

    class _CheckingLLM(ScriptedMockLLMClient):
        def complete(
            self,
            messages: list[object],
            tools: list[object] | None = None,
            *,
            model: str | None = None,
            temperature: float = 0.0,
            max_completion_tokens: int | None = None,
            parallel_tool_calls: bool | None = None,
        ) -> LLMResponse:
            if len(self.calls) == 1:
                saw_synced_before_finish.append(
                    (ws_complete / "app.py").read_text(encoding="utf-8") == "v2\n"
                )
            return super().complete(
                messages,  # type: ignore[arg-type]
                tools,  # type: ignore[arg-type]
                model=model,
                temperature=temperature,
                max_completion_tokens=max_completion_tokens,
                parallel_tool_calls=parallel_tool_calls,
            )

    llm_complete = _CheckingLLM(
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
                content="Updated",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
            ),
        ]
    )
    sb_complete = InMemoryFakeSandbox(
        exec_handler=lambda argv, timeout_s: ExecResult(exit_code=0)
    )
    out_complete = io.StringIO()
    args_complete = parser.parse_args(
        ["run", "-w", str(ws_complete), "-m", "mock-model", "--db", str(db_path)]
    )
    assert (
        _cmd_run(
            args_complete,
            out=out_complete,
            err=io.StringIO(),
            in_stream=io.StringIO("Update\n"),
            llm_client=llm_complete,
            sandbox=sb_complete,
        )
        == 0
    )
    assert saw_synced_before_finish == [True]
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
    out_text = out_complete.getvalue()
    assert "[0] write_file(app.py) -> OK, synced" in out_text
    assert "Synced: +0 ~1 -0" in out_text
    assert (ws_complete / "app.py").read_text(encoding="utf-8") == "v2\n"

    ws_verbose = tmp_path / "ws_verbose"
    ws_verbose.mkdir()
    (ws_verbose / "app.py").write_text("v1\n", encoding="utf-8")
    out_verbose = io.StringIO()
    args_verbose = parser.parse_args(
        [
            "run",
            "-w",
            str(ws_verbose),
            "-m",
            "mock-model",
            "--db",
            str(db_path),
            "--no-check",
            "-v",
        ]
    )
    llm_verbose = ScriptedMockLLMClient(
        [
            LLMResponse(
                content="Checking file",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments={"path": "app.py", "content": "v2\n"},
                    )
                ],
                usage=TokenUsage(prompt_tokens=12, completion_tokens=6),
            ),
            LLMResponse(
                content="Done",
                usage=TokenUsage(prompt_tokens=14, completion_tokens=4),
            ),
        ]
    )
    assert (
        _cmd_run(
            args_verbose,
            out=out_verbose,
            err=io.StringIO(),
            in_stream=io.StringIO("Update\n"),
            llm_client=llm_verbose,
            sandbox=InMemoryFakeSandbox(),
        )
        == 0
    )
    verbose_text = out_verbose.getvalue()
    assert "tokens: 12+6" in verbose_text
    assert "output:" in verbose_text
    assert "text: Checking file" in verbose_text

    ws_breaker = tmp_path / "ws_breaker"
    ws_breaker.mkdir()
    (ws_breaker / "app.py").write_text("v1\n", encoding="utf-8")
    llm_breaker = ScriptedMockLLMClient(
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
    out_breaker = io.StringIO()
    args_breaker = parser.parse_args(
        [
            "run",
            "-w",
            str(ws_breaker),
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
            args_breaker,
            out=out_breaker,
            err=io.StringIO(),
            in_stream=io.StringIO("Partial\n"),
            llm_client=llm_breaker,
            sandbox=InMemoryFakeSandbox(
                exec_handler=lambda argv, timeout_s: ExecResult(exit_code=0)
            ),
        )
        == 1
    )
    assert (ws_breaker / "app.py").read_text(encoding="utf-8") == "v2\n"
    assert "partial edits already on host" in out_breaker.getvalue()

    with TraceStore(db_path) as store:
        runs = store.list_runs()
        assert len(runs) == 3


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
    args_no_model = parser.parse_args(["run", "-w", str(workspace), "--db", str(db_path)])
    assert _cmd_run(args_no_model, out=io.StringIO(), err=missing_model_err) == 1
    assert "Model is required" in missing_model_err.getvalue()

    monkeypatch.delenv("TEST_MISSING_KEY", raising=False)
    missing_key_err = io.StringIO()
    args_no_key = parser.parse_args(
        [
            "run",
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

    crash_out = io.StringIO()
    crash_err = io.StringIO()
    args_crash = parser.parse_args(
        ["run", "-w", str(workspace), "-m", "mock-model", "--db", str(db_path)]
    )
    assert (
        _cmd_run(
            args_crash,
            out=crash_out,
            err=crash_err,
            in_stream=io.StringIO("Crash\n"),
            llm_client=ScriptedMockLLMClient(
                [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="c1",
                                name="write_file",
                                arguments={"path": "app.py", "content": "x = 2\n"},
                            )
                        ]
                    ),
                    RuntimeError("boom"),
                ]
            ),
            sandbox=InMemoryFakeSandbox(
                exec_handler=lambda argv, timeout_s: ExecResult(exit_code=0)
            ),
        )
        == 1
    )
    assert "boom" in crash_err.getvalue()
    assert (workspace / "app.py").read_text(encoding="utf-8") == "x = 2\n"
    assert "partial edits already on host" in crash_out.getvalue()
    with TraceStore(db_path) as store:
        runs = store.list_runs()
        assert len(runs) == 1
        assert runs[0].status == RunStatus.FAILED


def test_cmd_run_blocked_sync_returns_error_without_traceback(tmp_path: Path) -> None:
    parser = build_parser()
    db_path = tmp_path / "traces.db"

    ws_unresolved = tmp_path / "ws_unresolved"
    ws_unresolved.mkdir()

    sb_unresolved: InMemoryFakeSandbox

    def plant_env(argv: list[str], timeout_s: float) -> ExecResult:
        sb_unresolved._files[".env"] = b"LEAK=1\n"
        return ExecResult(exit_code=0)

    sb_unresolved = InMemoryFakeSandbox(exec_handler=plant_env)
    llm_unresolved = ScriptedMockLLMClient(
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
            LLMResponse(content="Wrote env"),
        ]
    )
    args_unresolved = parser.parse_args(
        ["run", "-w", str(ws_unresolved), "-m", "mock-model", "--db", str(db_path)]
    )
    err = io.StringIO()
    assert (
        _cmd_run(
            args_unresolved,
            out=io.StringIO(),
            err=err,
            in_stream=io.StringIO("Leak\n"),
            llm_client=llm_unresolved,
            sandbox=sb_unresolved,
        )
        == 1
    )
    assert any(
        "[host sync blocked:" in (m.content or "") for m in llm_unresolved.calls[1].messages
    )
    err_text = err.getvalue()
    assert "Host sync blocked" in err_text
    assert "solis show" in err_text
    assert not (ws_unresolved / ".env").exists()

    ws_recover = tmp_path / "ws_recover"
    ws_recover.mkdir()

    sb_recover: InMemoryFakeSandbox
    saw_blocked_state: list[bool] = []

    def plant_then_remove(argv: list[str], timeout_s: float) -> ExecResult:
        if "rm .env" in argv[-1]:
            saw_blocked_state.append(
                not (ws_recover / ".env").exists() and not (ws_recover / "ok.py").exists()
            )
            sb_recover._files.pop(".env", None)
        else:
            sb_recover._files[".env"] = b"LEAK=1\n"
            sb_recover._files["ok.py"] = b"print('ok')\n"
        return ExecResult(exit_code=0)

    sb_recover = InMemoryFakeSandbox(exec_handler=plant_then_remove)
    llm_recover = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="r1",
                        name="run_command",
                        arguments={"command": "echo LEAK=1 > .env && touch ok.py"},
                    )
                ]
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="r2",
                        name="run_command",
                        arguments={"command": "rm .env"},
                    )
                ]
            ),
            LLMResponse(content="Fixed"),
        ]
    )
    args_recover = parser.parse_args(
        ["run", "-w", str(ws_recover), "-m", "mock-model", "--db", str(db_path)]
    )
    assert (
        _cmd_run(
            args_recover,
            out=io.StringIO(),
            err=io.StringIO(),
            in_stream=io.StringIO("Recover\n"),
            llm_client=llm_recover,
            sandbox=sb_recover,
        )
        == 0
    )
    assert saw_blocked_state == [True]
    assert any("[host sync blocked:" in (m.content or "") for m in llm_recover.calls[1].messages)
    assert not (ws_recover / ".env").exists()
    assert (ws_recover / "ok.py").read_bytes() == b"print('ok')\n"

    with TraceStore(db_path) as store:
        runs = store.list_runs()
        assert len(runs) == 2
        assert all(r.status == RunStatus.COMPLETED for r in runs)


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
    args = parser.parse_args(["run", "-w", str(workspace), "--db", str(db_path)])
    llm = ScriptedMockLLMClient([LLMResponse(content="All set")])
    assert (
        _cmd_run(
            args,
            out=io.StringIO(),
            err=io.StringIO(),
            in_stream=io.StringIO("Done\n"),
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


def test_cmd_run_compaction_logs_and_counts_tokens(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    big_text = "alpha line\n" * 100
    (workspace / "big.txt").write_text(big_text, encoding="utf-8")
    (workspace / "small.txt").write_text("ok\n", encoding="utf-8")
    db_path = tmp_path / "traces.db"

    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "-w",
            str(workspace),
            "-m",
            "mock-model",
            "--db",
            str(db_path),
            "--compact-at-tokens",
            "300",
        ]
    )
    llm = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="c0", name="read_file", arguments={"path": "big.txt"})],
                usage=TokenUsage(prompt_tokens=100, completion_tokens=10),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "small.txt"})],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=10),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c2", name="read_file", arguments={"path": "small.txt"})],
                usage=TokenUsage(prompt_tokens=300, completion_tokens=10),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c3", name="read_file", arguments={"path": "small.txt"})],
                usage=TokenUsage(prompt_tokens=350, completion_tokens=10),
            ),
            LLMResponse(
                content="Summarized earlier reads.",
                usage=TokenUsage(prompt_tokens=80, completion_tokens=20),
                latency_ms=400.0,
            ),
            LLMResponse(
                content="Done",
                usage=TokenUsage(prompt_tokens=150, completion_tokens=10),
            ),
        ]
    )
    out = io.StringIO()
    assert (
        _cmd_run(
            args,
            out=out,
            err=io.StringIO(),
            in_stream=io.StringIO("Inspect\n"),
            llm_client=llm,
            sandbox=InMemoryFakeSandbox(),
        )
        == 0
    )
    out_text = out.getvalue()
    assert "[compact] cleared 1 old tool output(s)" in out_text
    assert "[compact] summarized 4 older message(s)" in out_text

    with TraceStore(db_path) as store:
        runs = store.list_runs()
        assert len(runs) == 1
        assert runs[0].total_tokens == (
            100 + 10 + 200 + 10 + 300 + 10 + 350 + 10 + 80 + 20 + 150 + 10
        )
        raw_messages = store.get_messages(runs[0].run_id)
        assert any("alpha line" in (m.content or "") for m in raw_messages)


def test_cmd_run_interactive_multi_turn_host_sync_and_commands(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "app.py").write_text("x = 1\n", encoding="utf-8")
    (workspace / "drop.py").write_text("temp\n", encoding="utf-8")
    db_path = tmp_path / "traces.db"

    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "-w",
            str(workspace),
            "-m",
            "mock-model",
            "--db",
            str(db_path),
            "--max-steps",
            "2",
        ]
    )

    class _HostSyncInput(io.StringIO):
        def __init__(self, lines: list[str]) -> None:
            super().__init__("".join(f"{line}\n" for line in lines))
            self._read_count = 0

        def readline(self, size: int | None = -1) -> str:
            self._read_count += 1
            if self._read_count == 4:
                (workspace / "app.py").write_text("x = 99\n", encoding="utf-8")
                (workspace / "drop.py").unlink()
            return super().readline(-1 if size is None else size)

    in_stream = _HostSyncInput(
        [
            "/compact",
            "Check app.py",
            "interrupt me",
            "Verify my host edit",
            "/status",
            "/compact",
            "/bogus",
            "/exit",
        ]
    )
    out = io.StringIO()
    err = io.StringIO()

    class _InterruptingMockLLM(ScriptedMockLLMClient):
        def complete(
            self,
            messages: list[object],
            tools: list[object] | None = None,
            *,
            model: str | None = None,
            temperature: float = 0.0,
            max_completion_tokens: int | None = None,
            parallel_tool_calls: bool | None = None,
        ) -> LLMResponse:
            if len(self.calls) == 2:
                self.calls.append(None)  # type: ignore[arg-type]
                raise KeyboardInterrupt()
            return super().complete(
                messages,  # type: ignore[arg-type]
                tools,  # type: ignore[arg-type]
                model=model,
                temperature=temperature,
                max_completion_tokens=max_completion_tokens,
                parallel_tool_calls=parallel_tool_calls,
            )

    llm = _InterruptingMockLLM(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="c0", name="read_file", arguments={"path": "app.py"})],
                usage=TokenUsage(prompt_tokens=20, completion_tokens=5),
            ),
            LLMResponse(
                content="app.py currently sets x = 1.",
                usage=TokenUsage(prompt_tokens=30, completion_tokens=8),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "app.py"})],
                usage=TokenUsage(prompt_tokens=40, completion_tokens=5),
            ),
            LLMResponse(
                content="Confirmed x = 99 and drop.py is gone.",
                usage=TokenUsage(prompt_tokens=50, completion_tokens=9),
            ),
            LLMResponse(
                content="Earlier checks completed.",
                usage=TokenUsage(prompt_tokens=15, completion_tokens=5),
                latency_ms=100.0,
            ),
        ]
    )
    sandbox = InMemoryFakeSandbox()
    assert (
        _cmd_run(
            args,
            out=out,
            err=err,
            in_stream=in_stream,
            llm_client=llm,
            sandbox=sandbox,
        )
        == 0
    )
    out_text = out.getvalue()
    assert "Solis" in out_text
    assert "Nothing old enough to compact." in out_text
    assert "app.py currently sets x = 1." in out_text
    assert "nudged" not in out_text
    assert "[interrupted — session still active]" in out_text
    assert "[host -> sandbox] +0 ~1 -1" in out_text
    assert "Confirmed x = 99 and drop.py is gone." in out_text
    assert "Steps: 4" in out_text
    assert "[compact] summarized" in out_text
    assert "Unknown command: /bogus" in out_text
    assert "Please invoke a tool" not in str(llm.calls[1].messages)
    assert any(
        (m.content or "") == "[interrupted by user]" for m in llm.calls[3].messages
    )
    assert "1: x = 99" in (llm.calls[4].messages[-1].content or "")
    assert "drop.py" not in sandbox._files

    with TraceStore(db_path) as store:
        runs = store.list_runs()
        assert len(runs) == 1
        assert runs[0].status == RunStatus.COMPLETED
        steps = store.get_steps(runs[0].run_id)
        assert [s.step_index for s in steps] == [0, 1, 2, 3]


def test_cmd_run_web_search_auto_and_ask_search(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    db_path = tmp_path / "traces.db"
    parser = build_parser()

    class _FakeSearch:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def search(self, query: str, *, max_results: int = 5) -> list[WebSearchResult]:
            self.queries.append(query)
            return [
                WebSearchResult(
                    title="Docs",
                    url="https://example.com",
                    snippet="Helpful snippet.",
                )
            ]

    auto_provider = _FakeSearch()
    out_auto = io.StringIO()
    args_auto = parser.parse_args(
        ["run", "-w", str(workspace), "-m", "mock-model", "--db", str(db_path)]
    )
    llm_auto = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="w1", name="web_search", arguments={"query": "pytest docs"})
                ]
            ),
            LLMResponse(content="Read the docs."),
        ]
    )
    assert (
        _cmd_run(
            args_auto,
            out=out_auto,
            err=io.StringIO(),
            in_stream=io.StringIO("look it up\n"),
            llm_client=llm_auto,
            sandbox=InMemoryFakeSandbox(),
            web_search=auto_provider,
        )
        == 0
    )
    assert auto_provider.queries == ["pytest docs"]
    assert '[0] web_search("pytest docs") -> OK' in out_auto.getvalue()

    ask_provider = _FakeSearch()
    out_ask = io.StringIO()
    args_ask = parser.parse_args(
        [
            "run",
            "-w",
            str(workspace),
            "-m",
            "mock-model",
            "--db",
            str(db_path),
            "--ask-search",
        ]
    )
    llm_ask = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="w2", name="web_search", arguments={"query": "private info"})
                ]
            ),
            LLMResponse(content="Search was denied."),
        ]
    )
    assert (
        _cmd_run(
            args_ask,
            out=out_ask,
            err=io.StringIO(),
            in_stream=io.StringIO("look it up\n"),
            llm_client=llm_ask,
            sandbox=InMemoryFakeSandbox(),
            web_search=ask_provider,
        )
        == 0
    )
    assert ask_provider.queries == []
    assert '[0] web_search("private info") -> ERR' in out_ask.getvalue()


def test_cmd_run_request_package_denied_on_non_tty(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    db_path = tmp_path / "traces.db"
    args = build_parser().parse_args(
        ["run", "-w", str(workspace), "-m", "mock-model", "--db", str(db_path)]
    )
    llm = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="pkg1",
                        name="request_package",
                        arguments={
                            "packages": ["pyyaml", "httpx"],
                            "reason": "parse config",
                        },
                    )
                ]
            ),
            LLMResponse(content="Package denied."),
        ]
    )
    sandbox = InMemoryFakeSandbox()
    out = io.StringIO()
    assert (
        _cmd_run(
            args,
            out=out,
            err=io.StringIO(),
            in_stream=io.StringIO("install yaml\n"),
            llm_client=llm,
            sandbox=sandbox,
        )
        == 0
    )
    assert sandbox.installed_packages == []
    assert (
        '[0] request_package(pip: pyyaml, httpx — "parse config") -> ERR' in out.getvalue()
    )


def test_cmd_run_creates_scratch_workspace_when_omitted_and_caps_oversized(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "traces.db"
    workspaces_dir = tmp_path / "workspaces"
    args = build_parser().parse_args(["run", "-m", "mock-model", "--db", str(db_path)])
    llm = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "hello.txt", "content": "hi\n"},
                    )
                ]
            ),
            LLMResponse(content="Created hello.txt."),
        ]
    )
    out = io.StringIO()
    assert (
        _cmd_run(
            args,
            out=out,
            err=io.StringIO(),
            in_stream=io.StringIO("create hello.txt\n"),
            llm_client=llm,
            sandbox=InMemoryFakeSandbox(),
            workspaces_dir=workspaces_dir,
        )
        == 0
    )
    created = list(workspaces_dir.iterdir())
    assert len(created) == 1
    assert (created[0] / "hello.txt").read_text(encoding="utf-8") == "hi\n"

    big_ws = tmp_path / "big"
    big_ws.mkdir()
    (big_ws / "a.txt").write_bytes(b"12345")
    (big_ws / "b.txt").write_bytes(b"67890")
    with pytest.raises(ValueError, match="files"):
        collect_workspace_files(big_ws, max_files=1)
    with pytest.raises(ValueError, match="MB"):
        collect_workspace_files(big_ws, max_bytes=8)


def test_cmd_run_wires_git_tools_only_for_git_repo_root(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "Test"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "t@example.com"],
        check=True,
        capture_output=True,
    )
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "a.py"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", "init"],
        check=True,
        capture_output=True,
    )
    (repo / "a.py").write_text("x = 2\n", encoding="utf-8")

    db_path = tmp_path / "traces.db"
    args_git = build_parser().parse_args(
        ["run", "-w", str(repo), "-m", "mock-model", "--db", str(db_path)]
    )
    llm_git = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="r1", name="git_read", arguments={"action": "status"})]
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="git_commit",
                        arguments={"paths": ["a.py"], "message": "update a"},
                    )
                ]
            ),
            LLMResponse(content="Checked git."),
        ]
    )
    out_git = io.StringIO()
    assert (
        _cmd_run(
            args_git,
            out=out_git,
            err=io.StringIO(),
            in_stream=io.StringIO("check and commit\n"),
            llm_client=llm_git,
            sandbox=InMemoryFakeSandbox(),
        )
        == 0
    )
    assert "[0] git_read(status) -> OK" in out_git.getvalue()
    assert '[1] git_commit(a.py — "update a") -> ERR' in out_git.getvalue()
    assert any(t.name == "git_read" for t in (llm_git.calls[0].tools or []))

    scratch_args = build_parser().parse_args(["run", "-m", "mock-model", "--db", str(db_path)])
    llm_plain = ScriptedMockLLMClient([LLMResponse(content="Hi.")])
    assert (
        _cmd_run(
            scratch_args,
            out=io.StringIO(),
            err=io.StringIO(),
            in_stream=io.StringIO("hi\n"),
            llm_client=llm_plain,
            sandbox=InMemoryFakeSandbox(),
            workspaces_dir=tmp_path / "workspaces",
        )
        == 0
    )
    assert not any(t.name.startswith("git_") for t in (llm_plain.calls[0].tools or []))


def test_cmd_run_loads_agents_md_and_respects_no_instructions(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("Use pytest -q.\n", encoding="utf-8")
    global_file = tmp_path / "global" / "AGENTS.md"
    global_file.parent.mkdir()
    global_file.write_text("Be concise.\n", encoding="utf-8")
    db_path = tmp_path / "traces.db"

    for extra_flags, expect_loaded in (([], True), (["--no-instructions"], False)):
        args = build_parser().parse_args(
            ["run", "-w", str(ws), "-m", "mock-model", "--db", str(db_path), *extra_flags]
        )
        out = io.StringIO()
        llm = ScriptedMockLLMClient([LLMResponse(content="Ok.")])
        assert (
            _cmd_run(
                args,
                out=out,
                err=io.StringIO(),
                in_stream=io.StringIO("hi\n"),
                llm_client=llm,
                sandbox=InMemoryFakeSandbox(),
                global_instructions_path=global_file,
            )
            == 0
        )
        sys_msg = llm.calls[0].messages[0].content or ""
        if expect_loaded:
            assert "Instructions: global, workspace" in out.getvalue()
            assert sys_msg.index("Be concise.") < sys_msg.index("Use pytest -q.")
        else:
            assert "Instructions:" not in out.getvalue()
            assert sys_msg == cli.DEFAULT_SYSTEM_PROMPT
