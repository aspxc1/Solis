from __future__ import annotations

import pytest

from semver import compare_semver, parse_semver


def test_semver_spec_full_precedence_chain() -> None:
    chain = [
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
        "1.0.1",
        "1.2.0",
        "2.0.0",
    ]
    parsed = [parse_semver(v) for v in reversed(chain)]
    assert [f"{v.major}.{v.minor}.{v.patch}" + ("-" + ".".join(v.prerelease) if v.prerelease else "") for v in sorted(parsed)] == chain


def test_numeric_vs_alphanumeric_and_build_metadata() -> None:
    assert compare_semver("1.0.0-1", "1.0.0-alpha") == -1
    assert compare_semver("1.0.0-alpha", "1.0.0-1") == 1
    assert compare_semver("1.0.0+build.1", "1.0.0+build.99") == 0
    assert compare_semver("1.0.0-alpha+001", "1.0.0-alpha+exp.sha") == 0
    assert parse_semver("1.0.0+build.1") <= parse_semver("1.0.0+build.99")


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "01.0.0",
        "1.02.0",
        "1.0.0-01",
        "1.0.0-",
        "1.0.0+",
        "1.0.0-alpha..1",
        " 1.0.0",
    ],
)
def test_strict_invalid_forms(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_semver(bad)
