from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from agent_harness.llm import ContextOverflowError, LLMClient
from agent_harness.types import ChatMessage, LLMResponse, MessageRole

CLEARED_TOOL_OUTPUT = "[tool output cleared — re-read or re-run if needed]"
COMPACTION_SUMMARY_PREFIX = "[Compacted history summary]"
DEFAULT_CLEAR_MIN_CHARS = 500
DEFAULT_SUMMARY_TOOL_CHARS = 1_000
DEFAULT_SUMMARY_TOTAL_CHARS = 24_000

_COMPACTION_SYSTEM_PROMPT = (
    "You summarize earlier steps of a coding agent session into concise working notes. "
    "Preserve goal progress, files read or modified, exact errors or test outcomes, "
    "key decisions, and remaining work. Omit verbose logs and fluff."
)


@dataclass(frozen=True)
class CompactionEvent:
    stage: Literal["tool_clear", "summary"]
    before_step_index: int
    affected_messages: int
    chars_saved: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


def find_turn_starts(messages: Sequence[ChatMessage]) -> list[int]:
    starts: list[int] = []
    for idx in range(2, len(messages)):
        if messages[idx].role == MessageRole.ASSISTANT:
            starts.append(idx)
    return starts


def clear_old_tool_outputs(
    messages: Sequence[ChatMessage],
    *,
    keep_recent_turns: int = 2,
    min_chars: int = DEFAULT_CLEAR_MIN_CHARS,
) -> tuple[list[ChatMessage], int, int]:
    if keep_recent_turns < 0:
        raise ValueError(f"keep_recent_turns must be >= 0, got {keep_recent_turns}")
    starts = find_turn_starts(messages)
    if len(starts) <= keep_recent_turns:
        return list(messages), 0, 0

    older_end = starts[-keep_recent_turns] if keep_recent_turns > 0 else len(messages)
    new_messages = list(messages)
    cleared_count = 0
    chars_saved = 0

    for idx in range(2, older_end):
        msg = new_messages[idx]
        if msg.role != MessageRole.TOOL:
            continue
        content = msg.content or ""
        if content == CLEARED_TOOL_OUTPUT or len(content) < min_chars:
            continue
        new_messages[idx] = msg.model_copy(update={"content": CLEARED_TOOL_OUTPUT})
        cleared_count += 1
        chars_saved += max(0, len(content) - len(CLEARED_TOOL_OUTPUT))

    return new_messages, cleared_count, chars_saved


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... [truncated]"


def format_transcript_for_summary(
    older_messages: Sequence[ChatMessage],
    *,
    max_tool_chars: int = DEFAULT_SUMMARY_TOOL_CHARS,
    max_total_chars: int = DEFAULT_SUMMARY_TOTAL_CHARS,
) -> str:
    lines: list[str] = []
    summary_limit = max(max_tool_chars * 4, 4_000)

    for msg in older_messages:
        if msg.role == MessageRole.ASSISTANT:
            if msg.content:
                lines.append(f"assistant: {_clip(msg.content, max_tool_chars)}")
            for tc in msg.tool_calls:
                args_str = _clip(json.dumps(tc.arguments, sort_keys=True), max_tool_chars)
                lines.append(f"assistant call: {tc.name}({args_str})")
        elif msg.role == MessageRole.TOOL:
            tool_name = msg.name or "unknown"
            lines.append(f"tool {tool_name}: {_clip(msg.content or '', max_tool_chars)}")
        elif msg.role == MessageRole.USER:
            content = msg.content or ""
            is_prior_summary = content.startswith(COMPACTION_SUMMARY_PREFIX)
            limit = summary_limit if is_prior_summary else max_tool_chars
            lines.append(f"user: {_clip(content, limit)}")
        elif msg.role == MessageRole.SYSTEM:
            lines.append(f"system: {_clip(msg.content or '', max_tool_chars)}")

    transcript = "\n".join(lines)
    if len(transcript) <= max_total_chars:
        return transcript
    half = max_total_chars // 2
    marker = "\n...[transcript truncated]...\n"
    return f"{transcript[:half]}{marker}{transcript[-(max_total_chars - half):]}"


def _message_char_size(msg: ChatMessage) -> int:
    total = len(msg.content or "")
    for tc in msg.tool_calls:
        total += len(tc.name) + len(json.dumps(tc.arguments, sort_keys=True))
    return total


def summarize_older_turns(
    messages: Sequence[ChatMessage],
    llm: LLMClient,
    *,
    keep_recent_turns: int = 2,
    model: str | None = None,
    max_tool_chars: int = DEFAULT_SUMMARY_TOOL_CHARS,
    max_total_chars: int = DEFAULT_SUMMARY_TOTAL_CHARS,
) -> tuple[list[ChatMessage], LLMResponse, int, int] | None:
    if keep_recent_turns < 0:
        raise ValueError(f"keep_recent_turns must be >= 0, got {keep_recent_turns}")
    starts = find_turn_starts(messages)
    if len(starts) <= keep_recent_turns:
        return None

    recent_start = starts[-keep_recent_turns] if keep_recent_turns > 0 else len(messages)
    older_messages = messages[2:recent_start]
    if not older_messages:
        return None

    transcript = format_transcript_for_summary(
        older_messages,
        max_tool_chars=max_tool_chars,
        max_total_chars=max_total_chars,
    )
    summary_prompt = [
        ChatMessage(role=MessageRole.SYSTEM, content=_COMPACTION_SYSTEM_PROMPT),
        ChatMessage(
            role=MessageRole.USER,
            content=f"Summarize the following earlier agent work:\n\n{transcript}",
        ),
    ]
    try:
        response = llm.complete(
            messages=summary_prompt,
            tools=None,
            model=model,
            temperature=0.0,
        )
    except ContextOverflowError:
        return None

    summary = (response.content or "").strip()
    if not summary:
        return None

    summary_msg = ChatMessage(
        role=MessageRole.USER,
        content=f"{COMPACTION_SUMMARY_PREFIX}\n{summary}",
    )
    new_messages = [messages[0], messages[1], summary_msg, *messages[recent_start:]]
    before_chars = sum(_message_char_size(msg) for msg in older_messages)
    chars_saved = max(0, before_chars - len(summary_msg.content or ""))
    return new_messages, response, len(older_messages), chars_saved
