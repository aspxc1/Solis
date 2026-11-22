"""Semantic Versioning (SemVer 2.0.0) parser and precedence comparator."""

from __future__ import annotations

import re
from dataclasses import dataclass

_SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)


@dataclass(frozen=True, slots=True)
class SemVer:
    """Parsed SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def _precedence_key(self) -> tuple[object, ...]:
        # BUG: prerelease tuple sorts after empty tuple () and compares numbers as strings,
        # and mistakenly includes build metadata in precedence.
        return (self.major, self.minor, self.patch, self.prerelease, self.build)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._precedence_key() < other._precedence_key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return compare_semver(self, other) <= 0

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return compare_semver(self, other) > 0

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return compare_semver(self, other) >= 0


def parse_semver(version: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string or raise ValueError."""
    match = _SEMVER_RE.fullmatch(version)
    if match is None:
        raise ValueError(f"Invalid SemVer 2.0.0 version: {version!r}")

    major_s, minor_s, patch_s, pre_s, build_s = match.groups()
    prerelease = tuple(pre_s.split(".")) if pre_s is not None else ()
    # BUG: fails to reject leading zeroes in numeric prerelease identifiers like '1.0.0-01'
    build = tuple(build_s.split(".")) if build_s is not None else ()
    return SemVer(
        major=int(major_s),
        minor=int(minor_s),
        patch=int(patch_s),
        prerelease=prerelease,
        build=build,
    )


def compare_semver(a: str | SemVer, b: str | SemVer) -> int:
    """Compare two SemVer versions by precedence, returning -1, 0, or 1."""
    va = parse_semver(a) if isinstance(a, str) else a
    vb = parse_semver(b) if isinstance(b, str) else b
    ka = va._precedence_key()
    kb = vb._precedence_key()
    if ka < kb:
        return -1
    if ka > kb:
        return 1
    return 0
