from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

INSTRUCTIONS_FILENAME = "AGENTS.md"
DEFAULT_GLOBAL_INSTRUCTIONS_PATH = Path.home() / ".solis" / INSTRUCTIONS_FILENAME
MAX_INSTRUCTIONS_CHARS = 16_000


def load_project_instructions(
    workspace: Path,
    *,
    global_path: Path | None = None,
    max_chars: int = MAX_INSTRUCTIONS_CHARS,
) -> list[tuple[str, str]]:
    resolved_global = global_path if global_path is not None else DEFAULT_GLOBAL_INSTRUCTIONS_PATH
    candidates = [("global", resolved_global), ("workspace", workspace / INSTRUCTIONS_FILENAME)]
    loaded: list[tuple[str, str]] = []
    seen: set[Path] = set()

    for source, path in candidates:
        if path.is_symlink() or (source == "global" and path.parent.is_symlink()):
            continue
        if not path.exists() or not path.is_file():
            continue
        try:
            canonical = path.resolve()
            if canonical in seen:
                continue
            text = path.read_bytes().decode("utf-8", errors="replace").strip()
        except OSError:
            continue
        if not text:
            continue
        seen.add(canonical)
        if len(text) > max_chars:
            text = f"{text[:max_chars]}\n[instructions truncated at {max_chars} chars]"
        loaded.append((source, text))

    return loaded


def build_system_prompt(base_prompt: str, loaded: Sequence[tuple[str, str]]) -> str:
    if not loaded:
        return base_prompt
    sections = [base_prompt]
    for source, content in loaded:
        sections.append(
            f'<project_instructions source="{source}">\n{content}\n</project_instructions>'
        )
    return "\n\n".join(sections)
