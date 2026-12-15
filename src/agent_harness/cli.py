from __future__ import annotations

import argparse
import difflib
from collections.abc import Sequence


def build_unified_diff(before: dict[str, bytes], after: dict[str, bytes]) -> str:
    diff_chunks: list[str] = []
    for path in sorted(set(before) | set(after)):
        old_bytes = before.get(path)
        new_bytes = after.get(path)
        if old_bytes == new_bytes:
            continue
        old_lines = (
            old_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
            if old_bytes is not None
            else []
        )
        new_lines = (
            new_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
            if new_bytes is not None
            else []
        )
        diff_chunks.extend(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
            )
        )
    return "".join(diff_chunks)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-harness")
    parser.parse_args(list(argv) if argv is not None else None)
    parser.print_help()
    return 0
