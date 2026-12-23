from __future__ import annotations

import pytest

from agent_harness.llm import ContextOverflowError, ScriptedMockLLMClient
from agent_harness.runtime.agent_loop import (
    AgentLoop,
    AgentLoopConfig,
    EditFileArgs,
    LoopTurn,
    SearchFilesArgs,
    _handle_edit_file,
    _handle_search_files,
    build_default_registry,
    make_post_edit_check_hook,
)
from agent_harness.runtime.paths import UnsafePathError
from agent_harness.runtime.sandbox import InMemoryFakeSandbox
from agent_harness.types import (
    BreakerReason,
    ExecResult,
    LLMResponse,
    MessageRole,
    RunStatus,
    TokenUsage,
    ToolCall,
    ToolResult,
)


def test_default_registry_definitions_and_duplicate_rejection() -> None:
    registry = build_default_registry()
    defs = registry.definitions()
    assert [d.name for d in defs] == [
        "read_file",
        "write_file",
        "edit_file",
        "list_files",
        "search_files",
        "run_command",
        "finish",
    ]
    assert all(isinstance(d.parameters, dict) and bool(d.parameters) for d in defs)

    first_def = defs[0]
    args_model = registry._tools[first_def.name].args_model
    with pytest.raises(ValueError):
        registry.register(
            name="read_file",
            description="duplicate",
            args_model=args_model,
            handler=lambda args, sb: "",
        )


@pytest.mark.parametrize(
    ("tool_name", "arguments", "expected_error_type"),
    [
        ("nope", {}, "unknown_tool"),
        ("read_file", {"path": "a.py", "start_line": 0}, "validation_error"),
        ("read_file", {"path": "a.py", "extra": 1}, "validation_error"),
        ("read_file", {"path": "../escape.py"}, "unsafe_path"),
        ("read_file", {"path": "missing.py"}, "FileNotFoundError"),
    ],
)
def test_tool_registry_error_handling(
    tool_name: str,
    arguments: dict[str, object],
    expected_error_type: str,
) -> None:
    registry = build_default_registry()
    with InMemoryFakeSandbox(initial_files={"a.py": b"x = 1\n"}) as sb:
        res = registry.execute(ToolCall(id="c1", name=tool_name, arguments=arguments), sb)
        assert res.tool_call_id == "c1"
        assert res.tool_name == tool_name
        assert res.is_error is True
        assert res.error_type == expected_error_type


def test_run_command_nonzero_exit_is_not_tool_error() -> None:
    registry = build_default_registry()
    exec_res = ExecResult(
        exit_code=1,
        stdout="1 failed\n",
        stderr="err\n",
        stdout_truncated=True,
        stderr_truncated=True,
    )
    with InMemoryFakeSandbox(exec_results=[exec_res]) as sb:
        res = registry.execute(
            ToolCall(id="c1", name="run_command", arguments={"command": "pytest"}),
            sb,
        )
        assert sb.exec_history == [["/bin/sh", "-c", "pytest"]]
        assert res.is_error is False
        assert "1" in res.output
        assert "1 failed" in res.output
        assert "stdout truncated" in res.output.lower()
        assert "stderr truncated" in res.output.lower()


def test_agent_loop_happy_path_and_token_accounting() -> None:
    llm = ScriptedMockLLMClient(
        responses=[
            LLMResponse(
                tool_calls=[ToolCall(id="t1", name="read_file", arguments={"path": "app.py"})],
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, cached_prompt_tokens=2),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(id="t2", name="run_command", arguments={"command": "pytest"})
                ],
                usage=TokenUsage(prompt_tokens=20, completion_tokens=6, cached_prompt_tokens=4),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t3",
                        name="write_file",
                        arguments={"path": "app.py", "content": "def add(a, b): return a + b\n"},
                    )
                ],
                usage=TokenUsage(prompt_tokens=30, completion_tokens=7, cached_prompt_tokens=6),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(id="t4", name="run_command", arguments={"command": "pytest"})
                ],
                usage=TokenUsage(prompt_tokens=40, completion_tokens=8, cached_prompt_tokens=8),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(id="t5", name="finish", arguments={"summary": "Fixed bug"})
                ],
                usage=TokenUsage(prompt_tokens=50, completion_tokens=9, cached_prompt_tokens=10),
            ),
        ]
    )
    sb = InMemoryFakeSandbox(
        initial_files={"app.py": b"def add(a, b): return a - b\n"},
        exec_results=[
            ExecResult(exit_code=1, stdout="FAILED\n"),
            ExecResult(exit_code=0, stdout="1 passed\n"),
        ],
    )
    with sb:
        result = AgentLoop(llm=llm, sandbox=sb).run(
            system_prompt="sys",
            user_prompt="Fix add()",
        )
        assert result.status == RunStatus.COMPLETED
        assert result.breaker_reason is None
        assert result.final_summary == "Fixed bug"
        assert len(result.turns) == 5
        assert sb.export_files()["app.py"] == b"def add(a, b): return a + b\n"
        assert all(call.parallel_tool_calls is False for call in llm.calls)
        assert result.total_prompt_tokens == 150
        assert result.total_completion_tokens == 35
        assert result.total_cached_prompt_tokens == 30


def test_agent_loop_nudges_on_text_only_until_finish() -> None:
    llm = ScriptedMockLLMClient(
        responses=[
            LLMResponse(content="I am done"),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="finish",
                        arguments={"summary": "Actually finished"},
                    )
                ]
            ),
        ]
    )
    with InMemoryFakeSandbox() as sb:
        result = AgentLoop(llm=llm, sandbox=sb).run(system_prompt="sys", user_prompt="go")

    assert result.status == RunStatus.COMPLETED
    assert result.final_summary == "Actually finished"
    assert len(result.turns) == 2
    assert any(
        msg.role == MessageRole.USER and msg.content is not None and "finish" in msg.content.lower()
        for msg in result.messages[2:]
    )


def test_agent_loop_single_tool_per_turn_marks_extra_calls_not_executed() -> None:
    llm = ScriptedMockLLMClient(
        responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c1", name="list_files", arguments={"path": "."}),
                    ToolCall(id="c2", name="read_file", arguments={"path": "a.py"}),
                ]
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c3", name="finish", arguments={"summary": "Done"})]
            ),
        ]
    )
    with InMemoryFakeSandbox(initial_files={"a.py": b"x = 1\n"}) as sb:
        result = AgentLoop(llm=llm, sandbox=sb).run(system_prompt="sys", user_prompt="go")

    assert result.status == RunStatus.COMPLETED
    turn1_results = result.turns[0].tool_results
    assert len(turn1_results) == 2
    assert turn1_results[0].tool_call_id == "c1"
    assert turn1_results[0].is_error is False
    assert turn1_results[1].tool_call_id == "c2"
    assert turn1_results[1].is_error is True
    assert turn1_results[1].error_type == "skipped_parallel_call"
    assert "not executed" in turn1_results[1].output.lower()

    tool_ids = {m.tool_call_id for m in result.messages if m.role == MessageRole.TOOL}
    assert {"c1", "c2", "c3"}.issubset(tool_ids)


def test_agent_loop_handles_malformed_tool_json_and_output_truncation() -> None:
    long_content = ("line of text\n" * 40).encode("utf-8")
    llm = ScriptedMockLLMClient(
        responses=[
            LLMResponse(raw_tool_call_errors=["Malformed JSON"], finish_reason="length"),
            LLMResponse(
                tool_calls=[ToolCall(id="t1", name="read_file", arguments={"path": "big.txt"})]
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="t2", name="finish", arguments={"summary": "Recovered"})]
            ),
        ]
    )
    cfg = AgentLoopConfig(max_tool_output_chars=80)
    with InMemoryFakeSandbox(initial_files={"big.txt": long_content}) as sb:
        result = AgentLoop(llm=llm, sandbox=sb, config=cfg).run(
            system_prompt="sys",
            user_prompt="read big.txt",
        )

    assert result.status == RunStatus.COMPLETED
    assert any(
        msg.role == MessageRole.USER
        and msg.content is not None
        and "malformed" in msg.content.lower()
        for msg in result.messages[2:]
    )
    t1_msg = next(m for m in result.messages if m.tool_call_id == "t1")
    assert t1_msg.content is not None
    assert "truncated" in t1_msg.content.lower()
    assert len(t1_msg.content) <= 220


def test_agent_loop_post_tool_hook_and_max_steps_breaker() -> None:
    def hook(call: ToolCall, result: ToolResult, sandbox: object) -> ToolResult:
        if call.name == "write_file" and not result.is_error:
            return result.model_copy(update={"output": f"{result.output}\n[diag] ok"})
        return result

    llm_hook = ScriptedMockLLMClient(
        responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="write_file",
                        arguments={"path": "a.py", "content": "x = 2\n"},
                    )
                ]
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="t2", name="finish", arguments={"summary": "ok"})]
            ),
        ]
    )
    with InMemoryFakeSandbox() as sb:
        hook_res = AgentLoop(llm=llm_hook, sandbox=sb, post_tool_hook=hook).run(
            system_prompt="sys",
            user_prompt="write a.py",
        )
    assert hook_res.status == RunStatus.COMPLETED
    second_call_msgs = llm_hook.calls[1].messages
    assert any(
        m.tool_call_id == "t1" and "[diag] ok" in (m.content or "")
        for m in second_call_msgs
    )

    llm_loop = ScriptedMockLLMClient(
        responses=[
            LLMResponse(tool_calls=[ToolCall(id="s1", name="list_files", arguments={"path": "."})]),
            LLMResponse(tool_calls=[ToolCall(id="s2", name="list_files", arguments={"path": "."})]),
        ]
    )
    with InMemoryFakeSandbox() as sb:
        breaker_res = AgentLoop(
            llm=llm_loop,
            sandbox=sb,
            config=AgentLoopConfig(max_steps=2),
        ).run(system_prompt="sys", user_prompt="loop")
    assert breaker_res.status == RunStatus.BREAKER_TRIPPED
    assert breaker_res.breaker_reason == BreakerReason.MAX_STEPS
    assert len(breaker_res.turns) == 2


def test_agent_loop_context_overflow_trips_breaker() -> None:
    llm = ScriptedMockLLMClient(
        responses=[ContextOverflowError("maximum context length exceeded")]
    )
    with InMemoryFakeSandbox() as sb:
        res = AgentLoop(llm=llm, sandbox=sb).run(system_prompt="sys", user_prompt="go")

    assert res.status == RunStatus.BREAKER_TRIPPED
    assert res.breaker_reason == BreakerReason.CONTEXT_OVERFLOW
    assert res.turns == []
    assert res.final_summary is None


@pytest.mark.parametrize(
    ("call", "initial_result", "exec_results", "expected_cmds", "expected_substr"),
    [
        (
            ToolCall(id="c1", name="write_file", arguments={"path": "app.py", "content": "x = ("}),
            ToolResult(tool_call_id="c1", tool_name="write_file", output="Wrote 5 bytes to app.py"),
            [ExecResult(exit_code=1, stderr="SyntaxError: invalid syntax")],
            [["python", "-m", "py_compile", "app.py"]],
            "SyntaxError: invalid syntax",
        ),
        (
            ToolCall(
                id="c2",
                name="write_file",
                arguments={"path": "index.js", "content": "const x = 1;"},
            ),
            ToolResult(
                tool_call_id="c2", tool_name="write_file", output="Wrote 12 bytes to index.js"
            ),
            [ExecResult(exit_code=0)],
            [["node", "--check", "index.js"]],
            None,
        ),
        (
            ToolCall(
                id="c3",
                name="write_file",
                arguments={"path": "README.md", "content": "# hi"},
            ),
            ToolResult(
                tool_call_id="c3", tool_name="write_file", output="Wrote 4 bytes to README.md"
            ),
            [],
            [],
            None,
        ),
        (
            ToolCall(
                id="c4",
                name="write_file",
                arguments={"path": "app.ts", "content": "const x: number = 'bad';"},
            ),
            ToolResult(
                tool_call_id="c4", tool_name="write_file", output="Wrote 24 bytes to app.ts"
            ),
            [ExecResult(exit_code=2, stdout="error TS2322")],
            [["tsc", "--noEmit"]],
            "error TS2322",
        ),
        (
            ToolCall(id="c5", name="read_file", arguments={"path": "app.py"}),
            ToolResult(tool_call_id="c5", tool_name="read_file", output="1: x = 1"),
            [],
            [],
            None,
        ),
        (
            ToolCall(
                id="c6",
                name="write_file",
                arguments={"path": "../bad.py", "content": "x = 1"},
            ),
            ToolResult(
                tool_call_id="c6",
                tool_name="write_file",
                output="unsafe",
                is_error=True,
                error_type="unsafe_path",
            ),
            [],
            [],
            None,
        ),
    ],
)
def test_make_post_edit_check_hook(
    call: ToolCall,
    initial_result: ToolResult,
    exec_results: list[ExecResult],
    expected_cmds: list[list[str]],
    expected_substr: str | None,
) -> None:
    hook = make_post_edit_check_hook(
        {
            ".py": ["python", "-m", "py_compile", "{path}"],
            ".js": ["node", "--check", "{path}"],
            "ts": ["tsc", "--noEmit"],
        }
    )
    with InMemoryFakeSandbox(exec_results=exec_results) as sb:
        updated = hook(call, initial_result, sb)
        assert sb.exec_history == expected_cmds

    assert updated.is_error is initial_result.is_error
    if expected_substr is None:
        assert updated.output == initial_result.output
    else:
        assert updated.output.startswith(initial_result.output)
        assert "post-edit check failed" in updated.output.lower()
        assert expected_substr in updated.output


def test_agent_loop_on_turn_callback_receives_delta_messages() -> None:
    llm = ScriptedMockLLMClient(
        responses=[
            LLMResponse(content="Thinking out loud"),
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="list_files", arguments={"path": "."})]
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c2", name="finish", arguments={"summary": "Done"})]
            ),
        ]
    )
    recorded: list[LoopTurn] = []
    with InMemoryFakeSandbox(initial_files={"a.py": b"x = 1\n"}) as sb:
        result = AgentLoop(llm=llm, sandbox=sb, on_turn=recorded.append).run(
            system_prompt="sys",
            user_prompt="go",
        )

    assert result.status == RunStatus.COMPLETED
    assert len(recorded) == 3
    assert [t.step_index for t in recorded] == [0, 1, 2]
    assert [m.role for m in recorded[0].delta_messages] == [
        MessageRole.ASSISTANT,
        MessageRole.USER,
    ]
    assert [m.role for m in recorded[1].delta_messages] == [
        MessageRole.ASSISTANT,
        MessageRole.TOOL,
    ]
    assert [m.role for m in recorded[2].delta_messages] == [
        MessageRole.ASSISTANT,
        MessageRole.TOOL,
    ]
    reconstructed = list(result.messages[:2])
    for turn in recorded:
        reconstructed.extend(turn.delta_messages)
    assert reconstructed == result.messages


def test_write_file_rejects_protected_paths() -> None:
    registry = build_default_registry()
    with InMemoryFakeSandbox() as sb:
        for protected_path in (".env", ".git/config"):
            result = registry.execute(
                ToolCall(
                    id="w1",
                    name="write_file",
                    arguments={"path": protected_path, "content": "nope"},
                ),
                sb,
            )
            assert result.is_error is True
            assert result.error_type == "unsafe_path"


def test_handle_edit_file_replaces_inserts_deletes_and_validates() -> None:
    with InMemoryFakeSandbox(
        initial_files={
            "app.py": b"import os\n\nx = 1\ny = 1\n",
            "win.py": b"a = 1\r\nb = 2\r\n",
        }
    ) as sb:
        _handle_edit_file(
            EditFileArgs(path="app.py", old_str="import os\n", new_str="import os\nimport re\n"),
            sb,
        )
        assert b"import os\nimport re\n" in sb.read_bytes("app.py")

        _handle_edit_file(
            EditFileArgs(path="app.py", old_str="y = 1\n", new_str=""),
            sb,
        )
        assert b"y = 1" not in sb.read_bytes("app.py")

        sb.write_file("dup.py", "a = 1\nb = 1\n")
        with pytest.raises(ValueError):
            _handle_edit_file(EditFileArgs(path="dup.py", old_str="= 1", new_str="= 2"), sb)

        _handle_edit_file(
            EditFileArgs(path="dup.py", old_str="= 1", new_str="= 2", replace_all=True),
            sb,
        )
        assert sb.read_bytes("dup.py") == b"a = 2\nb = 2\n"

        with pytest.raises(ValueError):
            _handle_edit_file(EditFileArgs(path="app.py", old_str="x = 1", new_str="x = 1"), sb)

        with pytest.raises(ValueError, match="(?i)line"):
            _handle_edit_file(EditFileArgs(path="app.py", old_str="3: x = 1", new_str="x = 2"), sb)

        with pytest.raises(FileNotFoundError):
            _handle_edit_file(EditFileArgs(path="missing.py", old_str="a", new_str="b"), sb)

        for bad_path in (".env", ".git/config"):
            with pytest.raises(UnsafePathError):
                _handle_edit_file(EditFileArgs(path=bad_path, old_str="a", new_str="b"), sb)

        _handle_edit_file(
            EditFileArgs(path="win.py", old_str="a = 1\nb = 2", new_str="a = 1\nb = 3"),
            sb,
        )
        assert sb.read_bytes("win.py") == b"a = 1\r\nb = 3\r\n"


def test_post_edit_check_hook_fires_on_successful_edit_file() -> None:
    registry = build_default_registry()
    hook = make_post_edit_check_hook({".py": ["python", "-m", "py_compile", "{path}"]})

    with InMemoryFakeSandbox(
        initial_files={"app.py": b"x = 1\n"},
        exec_results=[ExecResult(exit_code=1, stderr="SyntaxError: invalid syntax")],
    ) as sb:
        fail_call = ToolCall(
            id="e0",
            name="edit_file",
            arguments={"path": "app.py", "old_str": "not-present", "new_str": "x = 2"},
        )
        fail_res = hook(fail_call, registry.execute(fail_call, sb), sb)
        assert fail_res.is_error is True
        assert sb.exec_history == []

        ok_call = ToolCall(
            id="e1",
            name="edit_file",
            arguments={"path": "app.py", "old_str": "x = 1", "new_str": "x = ("},
        )
        ok_res = hook(ok_call, registry.execute(ok_call, sb), sb)
        assert ok_res.is_error is False
        assert "post-edit check failed" in ok_res.output
        assert sb.exec_history == [["python", "-m", "py_compile", "app.py"]]


def test_handle_search_files_formats_matches_empty_and_truncation() -> None:
    class _StubSearchSandbox(InMemoryFakeSandbox):
        def __init__(self, result: tuple[list[str], bool]) -> None:
            super().__init__()
            self._result = result

        def search_files(
            self,
            pattern: str,
            *,
            path: str = ".",
            glob: str | None = None,
            max_results: int = 50,
        ) -> tuple[list[str], bool]:
            return self._result

    assert (
        _handle_search_files(
            SearchFilesArgs(pattern="missing"),
            _StubSearchSandbox(([], False)),
        )
        == "(no matches)"
    )
    assert (
        _handle_search_files(
            SearchFilesArgs(pattern="foo"),
            _StubSearchSandbox((["a.py:1:foo = 1", "b.py:2:foo = 2"], False)),
        )
        == "a.py:1:foo = 1\nb.py:2:foo = 2"
    )
    truncated_out = _handle_search_files(
        SearchFilesArgs(pattern="foo"),
        _StubSearchSandbox((["a.py:1:foo = 1"], True)),
    )
    assert truncated_out.startswith("a.py:1:foo = 1\n")
    assert "truncated" in truncated_out.lower()
