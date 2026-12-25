from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Literal

from packaging.requirements import InvalidRequirement, Requirement

PackageManager = Literal["pip", "apt"]

MAX_PACKAGES_PER_REQUEST = 10
MAX_SPEC_CHARS = 200

_APT_SPEC_RE = re.compile(r"^[a-z0-9][a-z0-9+.-]{1,127}$")


def validate_package_spec(spec: str, *, manager: PackageManager = "pip") -> str:
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("Package spec must not be empty")
    if len(cleaned) > MAX_SPEC_CHARS:
        raise ValueError(f"Package spec too long (max {MAX_SPEC_CHARS} chars): {cleaned!r}")

    if manager == "pip":
        try:
            req = Requirement(cleaned)
        except InvalidRequirement as exc:
            raise ValueError(f"Invalid pip package specifier: {cleaned!r}") from exc
        if req.url is not None:
            raise ValueError(f"Direct URL packages are not allowed: {cleaned!r}")
        if req.marker is not None:
            raise ValueError(f"Environment markers are not allowed: {cleaned!r}")
        return str(req)
    if manager == "apt":
        if _APT_SPEC_RE.fullmatch(cleaned) is None:
            raise ValueError(f"Invalid apt package name: {cleaned!r}")
        return cleaned
    raise ValueError(f"Unsupported package manager: {manager!r}")


def validate_package_specs(
    packages: Sequence[str],
    *,
    manager: PackageManager = "pip",
) -> list[str]:
    if not packages:
        raise ValueError("At least one package must be requested")
    if len(packages) > MAX_PACKAGES_PER_REQUEST:
        raise ValueError(
            f"Too many packages in one request (max {MAX_PACKAGES_PER_REQUEST})"
        )

    validated: list[str] = []
    seen: set[str] = set()
    for raw in packages:
        if not isinstance(raw, str):
            raise ValueError(f"Package spec must be a string, got {type(raw).__name__}")
        spec = validate_package_spec(raw, manager=manager)
        if spec not in seen:
            seen.add(spec)
            validated.append(spec)
    return validated


def render_package_dockerfile(
    base_image: str,
    packages: Sequence[str],
    *,
    manager: PackageManager = "pip",
) -> str:
    if not base_image or any(ch.isspace() for ch in base_image):
        raise ValueError(f"Invalid base image reference: {base_image!r}")

    validated = validate_package_specs(packages, manager=manager)
    if manager == "pip":
        install_cmd = json.dumps(["pip", "install", "--no-cache-dir", "--", *validated])
        run_line = f"RUN {install_cmd}"
    else:
        pkg_args = " ".join(validated)
        run_line = (
            "RUN DEBIAN_FRONTEND=noninteractive apt-get update "
            f"&& apt-get install -y --no-install-recommends -- {pkg_args} "
            "&& rm -rf /var/lib/apt/lists/*"
        )

    return "\n".join(
        [
            f"FROM {base_image}",
            "USER 0:0",
            run_line,
            "USER 1000:1000",
            "",
        ]
    )
