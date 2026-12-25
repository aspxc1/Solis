from __future__ import annotations

import io
from pathlib import Path

from solis.runtime.agent_loop import LoopTurn
from solis.runtime.compaction import CompactionEvent
from solis.types import LLMResponse, TokenUsage, ToolCall, ToolResult
from solis.ui import SessionUI


def test_session_ui_rich_banner_full_and_narrow() -> None:
    full_out = io.StringIO()
    full_ui = SessionUI(full_out, force_rich=True, width=80)
    full_ui.render_banner(
        run_id="abc123",
        model="gpt-4o-mini",
        workspace=Path("/tmp/demo"),
        checks_enabled=True,
        search_mode="on",
        compact_at_tokens=40000,
    )
    full_text = full_out.getvalue()
    assert "▄█████▄" in full_text
    assert "███████╗" in full_text
    assert "gpt-4o-mini" in full_text
    assert "run abc123" in full_text
    assert "checks on" in full_text
    assert "search on" in full_text
    assert "compact 40000" in full_text
    assert "/compact" in full_text

    narrow_out = io.StringIO()
    narrow_ui = SessionUI(narrow_out, force_rich=True, width=50)
    narrow_ui.render_banner(
        run_id="abc123",
        model="gpt-4o-mini",
        workspace=Path("/tmp/demo"),
        checks_enabled=False,
        search_mode="off",
        compact_at_tokens=None,
    )
    narrow_text = narrow_out.getvalue()
    assert "SOLIS" in narrow_text
    assert "███████╗" not in narrow_text
    assert "checks off" in narrow_text
    assert "search off" in narrow_text


def test_session_ui_plain_fallback_has_no_ansi() -> None:
    out = io.StringIO()
    ui = SessionUI(out, force_rich=False)
    ui.render_banner(
        run_id="r1",
        model="m1",
        workspace=Path("/tmp/ws"),
        checks_enabled=True,
        search_mode="off",
        compact_at_tokens=None,
    )
    ui.render_prompt()
    ui.render_host_sync(1, 2, 3)
    ui.render_compaction(
        CompactionEvent(
            stage="tool_clear",
            before_step_index=2,
            affected_messages=3,
            chars_saved=1200,
        )
    )
    turn = LoopTurn(
        step_index=0,
        response=LLMResponse(
            tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})],
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
            latency_ms=400.0,
        ),
        tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})],
        tool_results=[ToolResult(tool_call_id="c1", tool_name="read_file", output="ok")],
    )
    ui.render_turn(
        turn,
        verbose=False,
        sync_notes={"c1": "synced"},
        format_target=lambda call: str(call.arguments.get("path", "")),
        format_preview=lambda text: text,
    )
    ui.render_notice("[stopped: max_steps]", tone="error")

    text = out.getvalue()
    assert "\x1b" not in text
    assert "Solis\n" in text
    assert "\n> " in text
    assert "[host -> sandbox] +1 ~2 -3\n" in text
    assert "[compact] cleared 3 old tool output(s) (-1200 chars)\n" in text
    assert "[0] read_file(a.py) -> OK, synced (0.4s)\n" in text
    assert "[stopped: max_steps]\n" in text


def test_session_ui_rich_turn_escapes_brackets_safely() -> None:
    out = io.StringIO()
    ui = SessionUI(out, force_rich=True, width=100)
    call = ToolCall(id="c1", name="search_files", arguments={"pattern": "[red]literal[/red]"})
    res = ToolResult(
        tool_call_id="c1",
        tool_name="search_files",
        output="match [red]literal[/red]",
    )
    turn = LoopTurn(
        step_index=1,
        response=LLMResponse(tool_calls=[call], content="checking [bold]tag[/bold]"),
        tool_calls=[call],
        tool_results=[res],
    )
    ui.render_turn(
        turn,
        verbose=True,
        sync_notes={},
        format_target=lambda c: str(c.arguments.get("pattern", "")),
        format_preview=lambda text: text,
    )
    rendered = out.getvalue()
    assert "[red]literal[/red]" in rendered
    assert "[bold]tag[/bold]" in rendered


def test_session_ui_render_assistant_markdown_and_plain() -> None:
    rich_out = io.StringIO()
    SessionUI(rich_out, force_rich=True, width=80).render_assistant("**hello** `code`")
    rich_text = rich_out.getvalue()
    assert "hello" in rich_text
    assert "code" in rich_text
    assert "**" not in rich_text

    plain_out = io.StringIO()
    SessionUI(plain_out, force_rich=False).render_assistant("**hello** `code`")
    plain_text = plain_out.getvalue()
    assert plain_text == "**hello** `code`\n"
    assert "\x1b" not in plain_text
