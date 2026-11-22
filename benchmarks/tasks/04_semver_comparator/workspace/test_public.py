from __future__ import annotations

import pytest

from semver import compare_semver, parse_semver


def test_prerelease_sorts_before_release() -> None:
    assert compare_semver("1.0.0-alpha", "1.0.0") == -1
    assert parse_semver("1.0.0-alpha") < parse_semver("1.0.0")


def test_numeric_prerelease_identifiers() -> None:
    assert compare_semver("1.0.0-alpha.2", "1.0.0-alpha.10") == -1


def test_invalid_semver_rejected() -> None:
    with pytest.raises(ValueError):
        parse_semver("v1.0.0")
    with pytest.raises(ValueError):
        parse_semver("1.0")
