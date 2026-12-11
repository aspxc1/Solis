"""Pure workspace path and in-memory tar archive safety validators."""

import io
import tarfile
from dataclasses import dataclass
from pathlib import PurePosixPath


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

    if not raw_path.strip():
        raise UnsafePathError("Path is empty")
    if any(ch in raw_path for ch in ("\x00","\n","\r","\\")):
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


def validate_tar_archive(
    archive_bytes: bytes,
    *,
    strip_prefix: str | None = None,
    limits: ArchiveLimits | None = None,
) -> list[ValidatedTarEntry]:
    """Validate an untrusted tar (or tar.gz) archive in memory and return its entries."""
    effective_limits = limits if limits is not None else ArchiveLimits()

    normalized_prefix: str | None = None
    if strip_prefix is not None:
        try:
            normalized_prefix = normalize_workspace_path(strip_prefix)
        except UnsafePathError as exc:
            raise UnsafeArchiveError(f"Unsafe strip_prefix: {strip_prefix!r}") from exc

    try:
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:*") as tf:
            members = tf.getmembers()
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise UnsafeArchiveError(f"Invalid or corrupt tar archive: {exc}") from exc

    if len(members) > effective_limits.max_members:
        raise UnsafeArchiveError(
            f"Archive has {len(members)} members, exceeding limit {effective_limits.max_members}"
        )

    entries: list[ValidatedTarEntry] = []
    seen: set[str] = set()
    total_bytes = 0

    for member in members:
        if not (member.isreg() or member.isdir()):
            raise UnsafeArchiveError(
                f"Unsupported tar member type for {member.name!r}; "
                "only regular files and directories are allowed"
            )

        try:
            norm_path = normalize_workspace_path(member.name, allow_root=True)
        except UnsafePathError as exc:
            raise UnsafeArchiveError(f"Unsafe tar member path {member.name!r}: {exc}") from exc

        if normalized_prefix is not None:
            if norm_path == normalized_prefix:
                if not member.isdir():
                    raise UnsafeArchiveError(
                        f"Expected prefix entry {normalized_prefix!r} to be a directory"
                    )
                continue
            prefix_slash = f"{normalized_prefix}/"
            if not norm_path.startswith(prefix_slash):
                raise UnsafeArchiveError(
                    f"Tar entry {member.name!r} is outside prefix {normalized_prefix!r}"
                )
            rel_path = norm_path.removeprefix(prefix_slash)
        else:
            if norm_path == ".":
                if not member.isdir():
                    raise UnsafeArchiveError("Root tar entry '.' must be a directory")
                continue
            rel_path = norm_path

        if rel_path in seen:
            raise UnsafeArchiveError(f"Duplicate tar entry path: {rel_path!r}")
        seen.add(rel_path)

        if member.size < 0:
            raise UnsafeArchiveError(f"Negative member size for {rel_path!r}: {member.size}")

        if member.isreg():
            if member.size > effective_limits.max_file_bytes:
                raise UnsafeArchiveError(
                    f"File {rel_path!r} ({member.size} bytes) exceeds limit "
                    f"{effective_limits.max_file_bytes}"
                )
            total_bytes += member.size
            if total_bytes > effective_limits.max_total_bytes:
                raise UnsafeArchiveError(
                    f"Archive expanded size ({total_bytes} bytes) exceeds limit "
                    f"{effective_limits.max_total_bytes}"
                )
            size = member.size
        else:
            size = 0

        entries.append(
            ValidatedTarEntry(
                path=rel_path,
                is_dir=member.isdir(),
                size=size,
                mode=member.mode & 0o777,
            )
        )

    return entries
