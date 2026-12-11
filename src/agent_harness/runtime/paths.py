"""Pure workspace path and in-memory tar archive safety validators."""

from dataclasses import dataclass


class UnsafePathError(ValueError):
    """Raised when a workspace path violates normalization or containment rules."""


class UnsafeArchiveError(ValueError):
    """Raised when a tar archive violates structural, path, type, or size bounds."""


@dataclass(frozen=True)
class ArchiveLimits:
    """Resource bounds enforced while inspecting untrusted tar archives."""

    max_members: int = 1_000
    max_total_bytes: int = 50 * 1024 * 1024
    max_file_bytes: int = 10 * 1024 * 1024


@dataclass(frozen=True)
class ValidatedTarEntry:
    """Metadata for a single validated regular file or directory inside a tar archive."""

    path: str
    is_dir: bool
    size: int
    mode: int


def normalize_workspace_path(raw_path: str, *, allow_root: bool = False) -> str:
    """Validate and normalize a workspace-relative POSIX path.

    Useful stdlib module: ``pathlib.PurePosixPath``.

    Contract:
    - Reject empty or whitespace-only strings.
    - Reject NUL bytes (``"\\x00"``), newlines/CR (``"\\n"``, ``"\\r"``), backslashes
      (``"\\\\"``), and absolute paths (leading ``"/"``).
    - Parse with ``PurePosixPath`` and strictly reject any ``".."`` segment, even
      in-bounds forms such as ``"src/../code.py"`` (Decision D-008).
    - Reject any path segment starting with ``"-"`` (prevents CLI flag injection
      such as ``"-rf"`` or ``"src/--help"``).
    - Allow legitimate dotfiles like ``".gitignore"`` or ``"src/..hidden"`` (only
      exact ``".."`` is parent traversal; only leading ``"-"`` is rejected).
    - If the normalized path resolves to workspace root (``"."``, ``"./"``, ``"./."``):
      return ``"."`` when ``allow_root=True``, otherwise raise ``UnsafePathError``.
    - Return the canonical POSIX relative path without leading ``"./"``, trailing
      ``"/"``, or duplicate ``"//"``.
    """
    # TODO(you): implement workspace path normalization and validation.
    raise NotImplementedError("TODO: implement normalize_workspace_path")


def validate_tar_archive(
    archive_bytes: bytes,
    *,
    strip_prefix: str | None = None,
    limits: ArchiveLimits | None = None,
) -> list[ValidatedTarEntry]:
    """Validate an untrusted tar (or tar.gz) archive purely in memory.

    Useful stdlib modules: ``io.BytesIO``, ``tarfile``.

    Contract:
    - Default ``limits`` to ``ArchiveLimits()``.
    - Open ``archive_bytes`` purely in memory via
      ``tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:*")``; catch
      ``(tarfile.TarError, EOFError, OSError)`` and raise ``UnsafeArchiveError``.
      Never extract anything to disk.
    - Enforce total archive member count ``<= limits.max_members``.
    - Accept regular files (``member.isreg()``) and directories (``member.isdir()``)
      ONLY; reject symlinks, hardlinks, FIFOs, devices, etc. with ``UnsafeArchiveError``.
    - Validate and normalize each ``member.name`` using
      ``normalize_workspace_path(..., allow_root=True)`` (translating ``UnsafePathError``
      into ``UnsafeArchiveError``).
    - When ``strip_prefix`` is set (normalized cleanly, e.g. ``"workspace"``): skip the
      bare prefix directory entry itself (reject if a non-directory has that exact
      name); require all other entries to start with ``f"{prefix}/"`` and strip that
      prefix; reject entries outside the prefix.
    - When ``strip_prefix is None``: skip bare root directory entry ``"."`` (reject
      if not a directory).
    - Reject duplicate normalized workspace-relative paths (Decision D-008) with
      ``UnsafeArchiveError``.
    - Reject negative ``member.size``; for regular files enforce
      ``member.size <= limits.max_file_bytes`` and cumulative
      ``total_bytes <= limits.max_total_bytes`` (directories contribute ``0``).
    - Return ``list[ValidatedTarEntry]`` with ``mode = member.mode & 0o777``.
    """
    # TODO(you): implement in-memory tar archive validation.
    raise NotImplementedError("TODO: implement validate_tar_archive")
