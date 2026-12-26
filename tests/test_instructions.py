from __future__ import annotations

import os
from pathlib import Path

from solis.runtime.instructions import build_system_prompt, load_project_instructions


def test_load_project_instructions_and_build_system_prompt(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    missing = tmp_path / "missing" / "AGENTS.md"

    assert load_project_instructions(ws, global_path=missing) == []
    assert build_system_prompt("base", []) == "base"

    global_file = tmp_path / "global" / "AGENTS.md"
    global_file.parent.mkdir()
    global_file.write_text("Global rule.\n", encoding="utf-8")
    ws_file = ws / "AGENTS.md"
    ws_file.write_text("Workspace rule. " + ("x" * 100), encoding="utf-8")

    loaded = load_project_instructions(ws, global_path=global_file, max_chars=40)
    assert [src for src, _ in loaded] == ["global", "workspace"]
    assert loaded[0][1] == "Global rule."
    assert "truncated at 40 chars" in loaded[1][1]

    prompt = build_system_prompt("base", loaded)
    assert '<project_instructions source="global">\nGlobal rule.\n</project_instructions>' in prompt
    assert prompt.index('source="global"') < prompt.index('source="workspace"')

    assert [src for src, _ in load_project_instructions(ws, global_path=ws_file)] == ["global"]

    ws_file.write_text("   \n", encoding="utf-8")
    assert load_project_instructions(ws, global_path=missing) == []

    outside = tmp_path / "secret.md"
    outside.write_text("evil\n", encoding="utf-8")
    ws_file.unlink()
    try:
        os.symlink(outside, ws_file)
    except OSError:
        return
    assert load_project_instructions(ws, global_path=missing) == []
