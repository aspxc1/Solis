from __future__ import annotations

from pathlib import PurePosixPath

MAX_WORKSPACE_FILES = 10_000
MAX_WORKSPACE_BYTES = 250 * 1024 * 1024
PROTECTED_WORKSPACE_DIRS: frozenset[str] = frozenset({".git", ".vscode", ".idea"})


class UnsafePathError(ValueError):
    pass


def normalize_workspace_path(raw_path: str, *, allow_root: bool = False) -> str:
    if not raw_path.strip():
        raise UnsafePathError("Path is empty")
    if any(ch in raw_path for ch in ("\x00", "\n", "\r", "\\")):
        raise UnsafePathError("Path contains forbidden characters")

    path = PurePosixPath(raw_path)
    if path.is_absolute():
        raise UnsafePathError("Path is absolute")

    for part in path.parts:
        if part == ".." or part.startswith("-"):
            raise UnsafePathError("Path contains forbidden characters")

    if not path.parts:
        if allow_root:
            return "."
        raise UnsafePathError("Path resolves to root")

    return str(path)


def is_env_filename(name: str) -> bool:
    return name == ".env" or name.startswith(".env.")


def validate_writable_workspace_path(raw_path: str) -> str:
    norm = normalize_workspace_path(raw_path)
    for part in PurePosixPath(norm).parts:
        if part in PROTECTED_WORKSPACE_DIRS or is_env_filename(part):
            raise UnsafePathError(f"Refusing to modify protected path: {raw_path!r}")
    return norm
