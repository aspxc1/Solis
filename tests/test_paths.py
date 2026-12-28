import pytest

from solis.runtime.paths import (
    UnsafePathError,
    normalize_workspace_path,
    validate_writable_workspace_path,
)


@pytest.mark.parametrize(
    ("raw_path", "expected"),
    [
        ("app.py", "app.py"),
        ("./a//b/./c.py", "a/b/c.py"),
        ("src/pkg/", "src/pkg"),
        ("src/..hidden", "src/..hidden"),
    ],
)
def test_normalize_valid_paths(raw_path: str, expected: str) -> None:
    assert normalize_workspace_path(raw_path) == expected


@pytest.mark.parametrize("raw_root", [".", "./."])
def test_normalize_root_path_behavior(raw_root: str) -> None:
    with pytest.raises(UnsafePathError):
        normalize_workspace_path(raw_root)
    assert normalize_workspace_path(raw_root, allow_root=True) == "."


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "..",
        "../etc/passwd",
        "src/../code.py",
        "/etc/passwd",
        "src\\app.py",
        "app.py\x00.txt",
        "src/\napp.py",
        "-rf",
        "src/-flag/app.py",
    ],
)
def test_normalize_rejects_unsafe_paths(bad_path: str) -> None:
    with pytest.raises(UnsafePathError):
        normalize_workspace_path(bad_path)


@pytest.mark.parametrize(
    ("raw_path", "expected"),
    [
        ("src/util.py", "src/util.py"),
        (".git/config", None),
        ("sub/.git/HEAD", None),
        (".vscode/tasks.json", None),
        (".env.local", None),
        ("../escape.py", None),
    ],
)
def test_validate_writable_workspace_path(raw_path: str, expected: str | None) -> None:
    if expected is None:
        with pytest.raises(UnsafePathError):
            validate_writable_workspace_path(raw_path)
    else:
        assert validate_writable_workspace_path(raw_path) == expected
