import io
import tarfile
from collections.abc import Sequence

import pytest

from agent_harness.runtime.paths import (
    ArchiveLimits,
    UnsafeArchiveError,
    UnsafePathError,
    ValidatedTarEntry,
    normalize_workspace_path,
    validate_tar_archive,
    validate_writable_workspace_path,
)


def _build_tar(
    entries: Sequence[tuple[str, bytes, int, bytes | None, int | None]],
    *,
    compress: bool = False,
) -> bytes:
    buf = io.BytesIO()
    mode = "w:gz" if compress else "w"
    with tarfile.open(fileobj=buf, mode=mode) as tf:
        for name, tar_type, perm, data, size_override in entries:
            info = tarfile.TarInfo(name=name)
            info.type = tar_type
            info.mode = perm
            if tar_type in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                info.linkname = (data or b"/etc/passwd").decode("utf-8")
                info.size = 0
                tf.addfile(info)
            elif tar_type == tarfile.REGTYPE:
                payload = data or b""
                info.size = size_override if size_override is not None else len(payload)
                tf.addfile(info, io.BytesIO(payload))
            else:
                info.size = 0
                tf.addfile(info)
    return buf.getvalue()


@pytest.mark.parametrize(
    ("raw_path", "expected"),
    [
        ("app.py", "app.py"),
        ("./src/b.py", "src/b.py"),
        ("src/utils/helper.py", "src/utils/helper.py"),
        ("./a//b/./c.py", "a/b/c.py"),
        ("src/pkg/", "src/pkg"),
        (".gitignore", ".gitignore"),
        ("src/..hidden", "src/..hidden"),
    ],
)
def test_normalize_valid_paths(raw_path: str, expected: str) -> None:
    assert normalize_workspace_path(raw_path) == expected


@pytest.mark.parametrize("raw_root", [".", "./", "./."])
def test_normalize_root_path_behavior(raw_root: str) -> None:
    with pytest.raises(UnsafePathError):
        normalize_workspace_path(raw_root)
    assert normalize_workspace_path(raw_root, allow_root=True) == "."


@pytest.mark.parametrize(
    "bad_path",
    [
        "..",
        "../etc/passwd",
        "src/../code.py",
        "a/b/../../c",
        "a/..",
    ],
)
def test_reject_parent_traversal(bad_path: str) -> None:
    with pytest.raises(UnsafePathError):
        normalize_workspace_path(bad_path)


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "/etc/passwd",
        "/",
        "src\\app.py",
        "app.py\x00.txt",
        "src/\napp.py",
        "src/\rapp.py",
    ],
)
def test_reject_absolute_backslash_control_and_empty(bad_path: str) -> None:
    with pytest.raises(UnsafePathError):
        normalize_workspace_path(bad_path)


@pytest.mark.parametrize(
    "bad_path",
    [
        "-rf",
        "./-rf",
        "src/-flag/app.py",
        "src/--help",
    ],
)
def test_reject_leading_dash_segments(bad_path: str) -> None:
    with pytest.raises(UnsafePathError):
        normalize_workspace_path(bad_path)


@pytest.mark.parametrize("compress", [False, True])
def test_validate_valid_tar_and_gzip_tar(compress: bool) -> None:
    archive = _build_tar(
        [
            ("src", tarfile.DIRTYPE, 0o755, None, None),
            ("src/app.py", tarfile.REGTYPE, 0o644, b"print('hi')\n", None),
            ("run.sh", tarfile.REGTYPE, 0o755, b"#!/bin/sh", None),
        ],
        compress=compress,
    )
    entries = validate_tar_archive(archive)
    assert entries == [
        ValidatedTarEntry(path="src", is_dir=True, size=0, mode=0o755),
        ValidatedTarEntry(path="src/app.py", is_dir=False, size=12, mode=0o644),
        ValidatedTarEntry(path="run.sh", is_dir=False, size=9, mode=0o755),
    ]


def test_validate_empty_valid_tar_returns_empty_list() -> None:
    archive = _build_tar([])
    assert validate_tar_archive(archive) == []


def test_validate_strip_prefix_skips_root_and_strips_children() -> None:
    archive = _build_tar(
        [
            ("workspace/", tarfile.DIRTYPE, 0o755, None, None),
            ("workspace/src/", tarfile.DIRTYPE, 0o755, None, None),
            ("workspace/src/app.py", tarfile.REGTYPE, 0o644, b"x = 1\n", None),
        ]
    )
    entries = validate_tar_archive(archive, strip_prefix="workspace")
    assert entries == [
        ValidatedTarEntry(path="src", is_dir=True, size=0, mode=0o755),
        ValidatedTarEntry(path="src/app.py", is_dir=False, size=6, mode=0o644),
    ]


def test_validate_strip_prefix_rejects_outside_entry() -> None:
    archive = _build_tar(
        [
            ("workspace/", tarfile.DIRTYPE, 0o755, None, None),
            ("other/app.py", tarfile.REGTYPE, 0o644, b"x = 1\n", None),
        ]
    )
    with pytest.raises(UnsafeArchiveError):
        validate_tar_archive(archive, strip_prefix="workspace")


@pytest.mark.parametrize("bad_bytes", [b"", b"not a tar archive"])
def test_validate_rejects_corrupt_and_empty_bytes(bad_bytes: bytes) -> None:
    with pytest.raises(UnsafeArchiveError):
        validate_tar_archive(bad_bytes)


@pytest.mark.parametrize(
    ("tar_type", "link_target"),
    [
        (tarfile.SYMTYPE, b"/etc/passwd"),
        (tarfile.LNKTYPE, b"src/app.py"),
        (tarfile.FIFOTYPE, None),
    ],
)
def test_validate_rejects_non_regular_members(
    tar_type: bytes, link_target: bytes | None
) -> None:
    archive = _build_tar([("evil", tar_type, 0o777, link_target, None)])
    with pytest.raises(UnsafeArchiveError):
        validate_tar_archive(archive)


@pytest.mark.parametrize(
    "bad_name",
    [
        "../escape.py",
        "/etc/passwd",
        "src/../escape.py",
        "-rf",
        "src\\bad.py",
    ],
)
def test_validate_rejects_tar_slip_and_unsafe_names(bad_name: str) -> None:
    archive = _build_tar([(bad_name, tarfile.REGTYPE, 0o644, b"bad", None)])
    with pytest.raises(UnsafeArchiveError):
        validate_tar_archive(archive)


def test_validate_rejects_duplicate_normalized_paths() -> None:
    archive = _build_tar(
        [
            ("app.py", tarfile.REGTYPE, 0o644, b"print('clean')\n", None),
            ("./app.py", tarfile.REGTYPE, 0o644, b"print('evil')\n", None),
        ]
    )
    with pytest.raises(UnsafeArchiveError):
        validate_tar_archive(archive)


def test_validate_enforces_member_count_limit() -> None:
    archive = _build_tar(
        [
            ("a.py", tarfile.REGTYPE, 0o644, b"a", None),
            ("b.py", tarfile.REGTYPE, 0o644, b"b", None),
            ("c.py", tarfile.REGTYPE, 0o644, b"c", None),
            ("d.py", tarfile.REGTYPE, 0o644, b"d", None),
        ]
    )
    with pytest.raises(UnsafeArchiveError):
        validate_tar_archive(archive, limits=ArchiveLimits(max_members=3))


def test_validate_enforces_single_file_size_limit() -> None:
    archive = _build_tar([("big.bin", tarfile.REGTYPE, 0o644, b"x" * 100, None)])
    with pytest.raises(UnsafeArchiveError):
        validate_tar_archive(archive, limits=ArchiveLimits(max_file_bytes=50))


def test_validate_enforces_total_expanded_size_limit() -> None:
    archive = _build_tar(
        [
            ("f1.bin", tarfile.REGTYPE, 0o644, b"x" * 40, None),
            ("f2.bin", tarfile.REGTYPE, 0o644, b"x" * 40, None),
            ("f3.bin", tarfile.REGTYPE, 0o644, b"x" * 40, None),
        ]
    )
    with pytest.raises(UnsafeArchiveError):
        validate_tar_archive(
            archive,
            limits=ArchiveLimits(max_file_bytes=50, max_total_bytes=100),
        )


def test_validate_rejects_gzip_decompression_bomb() -> None:
    bomb = _build_tar(
        [("bomb.bin", tarfile.REGTYPE, 0o644, b"\x00" * (2 * 1024 * 1024), None)],
        compress=True,
    )
    assert len(bomb) < 10_000
    with pytest.raises(UnsafeArchiveError):
        validate_tar_archive(
            bomb,
            limits=ArchiveLimits(max_file_bytes=200_000, max_total_bytes=200_000),
        )


@pytest.mark.parametrize(
    ("raw_path", "expected"),
    [
        ("app.py", "app.py"),
        ("src/util.py", "src/util.py"),
        (".git/config", None),
        ("sub/.git/HEAD", None),
        (".vscode/tasks.json", None),
        (".idea/misc.xml", None),
        (".env", None),
        (".env.local", None),
        ("nested/.env.prod", None),
        ("../escape.py", None),
    ],
)
def test_validate_writable_workspace_path(raw_path: str, expected: str | None) -> None:
    if expected is None:
        with pytest.raises(UnsafePathError):
            validate_writable_workspace_path(raw_path)
    else:
        assert validate_writable_workspace_path(raw_path) == expected
