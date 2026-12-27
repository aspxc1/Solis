from __future__ import annotations

import ctypes
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, TextIO

from rich import box
from rich.console import Console, Group
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from solis.runtime.agent_loop import LoopTurn
from solis.runtime.compaction import CompactionEvent
from solis.types import TokenUsage, ToolCall, ToolResult

SOLAR_ACCENT = "#F0B429"
SOLAR_GRADIENT: tuple[str, ...] = (
    "#FFD166",
    "#F9BC60",
    "#F4A261",
    "#EE8959",
    "#E76F51",
    "#C85A3A",
)
_HORIZON_COLORS: dict[int, str] = {
    4: "#C88A4B",
    5: "#9E6B3B",
}
_HORIZON_START_ROW = 4
_STD_OUTPUT_HANDLE = -11
_ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004


def _enable_windows_vt_mode() -> None:
    if sys.platform != "win32":
        return
    try:
        # Windows-only attribute; getattr keeps Linux mypy checks clean.
        windll: Any = getattr(ctypes, "windll", None)
        if windll is None:
            return
        kernel32 = windll.kernel32
        handle = kernel32.GetStdHandle(_STD_OUTPUT_HANDLE)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | _ENABLE_VIRTUAL_TERMINAL_PROCESSING)
    except Exception:
        return
_SUN_LINES: tuple[str, ...] = (
    "          │        ",
    "      ╲  ▄█▄  ╱    ",
    "    ─  ▄█████▄  ─  ",
    "   ─── ███████ ─── ",
    "  ═════════════════",
    "    ─── ═════ ───  ",
)
_WORDMARK_LINES: tuple[str, ...] = (
    "███████╗ ██████╗ ██╗     ██╗███████╗",
    "██╔════╝██╔═══██╗██║     ██║██╔════╝",
    "███████╗██║   ██║██║     ██║███████╗",
    "╚════██║██║   ██║██║     ██║╚════██║",
    "███████║╚██████╔╝███████╗██║███████║",
    "╚══════╝ ╚═════╝ ╚══════╝╚═╝╚══════╝",
)
_FULL_BANNER_MIN_WIDTH = 68
_PREVIEW_MAX_CHARS = 160


def _clip_single_line(text: str, max_chars: int = 60) -> str:
    single_line = " ".join(text.split())
    if len(single_line) <= max_chars:
        return single_line
    return f"{single_line[:max_chars]}..."


def format_preview(text: str) -> str:
    return _clip_single_line(text, _PREVIEW_MAX_CHARS)


def format_tool_target(call: ToolCall) -> str:
    if call.name in {"read_file", "write_file", "edit_file", "list_files"}:
        return str(call.arguments.get("path", "."))
    if call.name == "search_files":
        pattern = repr(call.arguments.get("pattern", ""))
        raw_path = call.arguments.get("path")
        if raw_path and raw_path != ".":
            return f"{pattern}, path={raw_path}"
        return pattern
    if call.name in {"run_command", "web_search"}:
        key = "command" if call.name == "run_command" else "query"
        return json.dumps(_clip_single_line(str(call.arguments.get(key, ""))))
    if call.name == "request_package":
        manager = str(call.arguments.get("manager", "pip"))
        raw_pkgs = call.arguments.get("packages")
        pkgs = (
            ", ".join(str(p) for p in raw_pkgs)
            if isinstance(raw_pkgs, list)
            else str(raw_pkgs or "")
        )
        label = f"{manager}: {pkgs}"
        reason = call.arguments.get("reason")
        if isinstance(reason, str) and reason.strip():
            label = f'{label} — "{" ".join(reason.split())}"'
        return label
    if call.name == "git_read":
        action = str(call.arguments.get("action", "status"))
        extra: list[str] = []
        if call.arguments.get("staged"):
            extra.append("staged")
        if call.arguments.get("ref"):
            extra.append(str(call.arguments["ref"]))
        if call.arguments.get("path"):
            extra.append(str(call.arguments["path"]))
        return f"{action} {' '.join(extra)}".strip()
    if call.name == "git_commit":
        raw_paths = call.arguments.get("paths")
        paths_text = (
            ", ".join(str(p) for p in raw_paths)
            if isinstance(raw_paths, list)
            else str(raw_paths or "")
        )
        message = _clip_single_line(str(call.arguments.get("message", "")))
        return f'{paths_text} — "{message}"'
    if call.name == "git_branch":
        return f"{call.arguments.get('action', '')} {call.arguments.get('name', '')}".strip()
    if call.name == "git_push":
        branch = call.arguments.get("branch")
        return f"origin/{branch}" if branch else "origin"
    return format_preview(json.dumps(call.arguments, sort_keys=True))


def shorten_workspace_path(workspace: Path) -> str:
    try:
        rel = workspace.resolve().relative_to(Path.home().resolve())
        return f"~/{rel.as_posix()}" if str(rel) != "." else "~"
    except (OSError, ValueError):
        return str(workspace)


class SessionUI:
    def __init__(
        self,
        out: TextIO,
        *,
        force_rich: bool | None = None,
        width: int | None = None,
    ) -> None:
        self._out = out
        self._width = width
        if force_rich is not None:
            self.is_rich = force_rich
        else:
            self.is_rich = bool(out.isatty()) and not os.environ.get("NO_COLOR")
        if self.is_rich and out is sys.stdout:
            _enable_windows_vt_mode()
        self._console: Console | None = (
            Console(
                file=out,
                force_terminal=True if force_rich else None,
                legacy_windows=False if force_rich else None,
                highlight=False,
                width=width,
            )
            if self.is_rich
            else None
        )

    def _supports_gradient(self) -> bool:
        return self._console is not None and self._console.color_system in {"truecolor", "256"}

    def _accent_style(self) -> str:
        if self._supports_gradient():
            return SOLAR_ACCENT
        return "bright_yellow"

    def render_banner(
        self,
        *,
        run_id: str,
        model: str,
        workspace: Path,
        checks_enabled: bool,
        search_mode: str,
        compact_at_tokens: int | None,
        git_enabled: bool = False,
        instructions_sources: Sequence[str] = (),
    ) -> None:
        if self._console is None:
            self._out.write("Solis\n")
            self._out.write(
                f"Run: {run_id} | Model: {model} | Workspace: {workspace.resolve()}\n"
            )
            if instructions_sources:
                self._out.write(f"Instructions: {', '.join(instructions_sources)}\n")
            self._out.write("Commands: /compact, /status, /exit\n")
            self._out.flush()
            return

        effective_width = (
            self._width if self._width is not None else self._console.width
        )
        if effective_width >= _FULL_BANNER_MIN_WIDTH:
            use_gradient = self._supports_gradient()
            header = Text(no_wrap=True)
            for idx, (sun_line, word_line) in enumerate(
                zip(_SUN_LINES, _WORDMARK_LINES, strict=True)
            ):
                if use_gradient:
                    sun_style = _HORIZON_COLORS.get(idx, SOLAR_GRADIENT[idx])
                    word_style = SOLAR_GRADIENT[idx]
                else:
                    sun_style = "dim" if idx >= _HORIZON_START_ROW else "bright_yellow"
                    word_style = "bold bright_yellow"
                header.append(sun_line, style=sun_style)
                header.append("  ")
                header.append(word_line, style=word_style)
                if idx < len(_SUN_LINES) - 1:
                    header.append("\n")
        else:
            header = Text("SOLIS", style=f"bold {self._accent_style()}")

        runtime_parts = [
            "sandbox",
            f"checks {'on' if checks_enabled else 'off'}",
            f"search {search_mode}",
        ]
        if git_enabled:
            runtime_parts.append("git on")
        if instructions_sources:
            runtime_parts.append(f"rules {'+'.join(instructions_sources)}")
        if compact_at_tokens is not None:
            runtime_parts.append(f"compact {compact_at_tokens}")
        runtime_text = " · ".join(runtime_parts)

        meta = Table.grid(padding=(0, 2))
        meta.add_column(style="dim", no_wrap=True)
        meta.add_column()
        meta.add_column(style="dim", justify="right", no_wrap=True)
        meta.add_row("model", Text(model, style="bold"), f"run {run_id}")
        meta.add_row("workspace", Text(shorten_workspace_path(workspace)), "")
        meta.add_row("runtime", Text(runtime_text), "")

        panel = Panel(
            Group(header, Rule(style="dim"), meta),
            box=box.ROUNDED,
            border_style="dim",
            expand=False,
            padding=(0, 2),
        )
        self._console.print(panel)
        self._console.print(
            Text("  /compact  /status  /exit  ·  Ctrl+C cancels turn", style="dim")
        )
        self._out.flush()

    def render_prompt(self) -> None:
        if self._console is None:
            self._out.write("\n> ")
            self._out.flush()
            return
        self._console.print(Text("\nsolis › ", style=f"bold {self._accent_style()}"), end="")
        self._out.flush()

    def _render_verbose_details(
        self,
        *,
        usage: TokenUsage | None,
        content: str | None,
        result: ToolResult | None,
        preview_fn: Callable[[str], str],
    ) -> None:
        lines: list[str] = []
        if usage is not None:
            lines.append(f"    tokens: {usage.prompt_tokens}+{usage.completion_tokens}")
        if content:
            lines.append(f"    text: {preview_fn(content)}")
        if result is not None:
            lines.append(f"    output: {preview_fn(result.output)}")
        for line in lines:
            if self._console is None:
                self._out.write(f"{line}\n")
            else:
                self._console.print(Text(line, style="dim"))

    def render_turn(
        self,
        turn: LoopTurn,
        *,
        verbose: bool,
        sync_notes: dict[str, str],
        format_target: Callable[[ToolCall], str] = format_tool_target,
        format_preview: Callable[[str], str] = format_preview,
    ) -> None:
        elapsed = f"{turn.response.latency_ms / 1000.0:.1f}s"
        usage = turn.response.usage

        if not turn.tool_calls:
            if not turn.response.raw_tool_call_errors:
                return
            if self._console is None:
                self._out.write(
                    f"[{turn.step_index}] ERR: malformed tool call ({elapsed})\n"
                )
            else:
                line = Text()
                line.append(f"[{turn.step_index}] ", style="dim")
                line.append("ERR", style="bold red")
                line.append(f": malformed tool call ({elapsed})", style="dim")
                self._console.print(line)
            if verbose:
                self._render_verbose_details(
                    usage=usage,
                    content=turn.response.content,
                    result=None,
                    preview_fn=format_preview,
                )
            self._out.flush()
            return

        call = turn.tool_calls[0]
        res = turn.tool_results[0] if turn.tool_results else None
        target = format_target(call)
        is_err = res is not None and res.is_error
        note = sync_notes.get(call.id)

        if self._console is None:
            label = f"{call.name}({target})" if target else call.name
            outcome = "ERR" if is_err else "OK"
            suffix = f", {note}" if note else ""
            self._out.write(
                f"[{turn.step_index}] {label} -> {outcome}{suffix} ({elapsed})\n"
            )
        else:
            line = Text()
            line.append(f"[{turn.step_index}] ", style="dim")
            line.append(call.name, style="bold")
            if target:
                line.append(f"({target})", style="dim")
            line.append(" -> ", style="dim")
            line.append("ERR" if is_err else "OK", style="bold red" if is_err else "bold green")
            if note:
                line.append(f", {note}", style="cyan")
            line.append(f" ({elapsed})", style="dim")
            self._console.print(line)
        if verbose:
            self._render_verbose_details(
                usage=usage,
                content=turn.response.content,
                result=res,
                preview_fn=format_preview,
            )
        self._out.flush()

    def render_compaction(self, event: CompactionEvent) -> None:
        if event.stage == "tool_clear":
            detail = (
                f"cleared {event.affected_messages} old tool output(s) "
                f"(-{event.chars_saved} chars)"
            )
        else:
            elapsed = f"{event.latency_ms / 1000.0:.1f}s"
            detail = (
                f"summarized {event.affected_messages} older message(s) "
                f"(-{event.chars_saved} chars, {elapsed})"
            )
        if self._console is None:
            self._out.write(f"[compact] {detail}\n")
            self._out.flush()
            return
        line = Text()
        line.append("[compact] ", style=f"bold {self._accent_style()}")
        line.append(detail, style="dim")
        self._console.print(line)
        self._out.flush()

    def render_host_sync(self, added: int, modified: int, deleted: int) -> None:
        detail = f"+{added} ~{modified} -{deleted}"
        if self._console is None:
            self._out.write(f"[host -> sandbox] {detail}\n")
            self._out.flush()
            return
        line = Text()
        line.append("[host -> sandbox] ", style="cyan")
        line.append(detail, style="dim")
        self._console.print(line)
        self._out.flush()

    def render_notice(
        self,
        message: str,
        *,
        tone: Literal["info", "warn", "error"] = "info",
    ) -> None:
        if self._console is None:
            self._out.write(f"{message}\n")
            self._out.flush()
            return
        if tone == "warn":
            style = self._accent_style()
        elif tone == "error":
            style = "bold red"
        else:
            style = "dim"
        self._console.print(Text(message, style=style))
        self._out.flush()

    def render_assistant(self, text: str) -> None:
        if self._console is None:
            self._out.write(f"{text}\n")
            self._out.flush()
            return
        self._console.print(Markdown(text))
        self._out.flush()
