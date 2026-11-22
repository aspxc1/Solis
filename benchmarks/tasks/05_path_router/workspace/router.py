"""HTTP path router supporting static, :param, and trailing *wildcard segments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class RouteMatch:
    """Matched route handler and extracted path parameters."""

    handler: Any
    params: dict[str, str]


@dataclass(frozen=True, slots=True)
class _Route:
    method: str
    segments: tuple[str, ...]
    handler: Any


class PathRouter:
    """Method + path router with static > :param > *wildcard precedence."""

    def __init__(self) -> None:
        self._routes: list[_Route] = []

    @staticmethod
    def _split_path(path: str) -> tuple[str, ...]:
        if not path.startswith("/"):
            raise ValueError(f"Path must start with '/', got {path!r}")
        # BUG: does not strip trailing slashes on non-root paths
        if path == "/":
            return ()
        return tuple(path[1:].split("/"))

    def add_route(self, method: str, path: str, handler: Any) -> None:
        """Register a handler for an HTTP method and route pattern."""
        segments = self._split_path(path)
        for idx, seg in enumerate(segments):
            if seg.startswith("*") and idx != len(segments) - 1:
                raise ValueError(f"Wildcard segment {seg!r} must be the final segment")
        self._routes.append(_Route(method=method.upper(), segments=segments, handler=handler))

    def resolve(self, method: str, path: str) -> RouteMatch | None:
        """Find the highest-priority matching route for method and path."""
        target = self._split_path(path)
        norm_method = method.upper()

        # BUG: returns first route in registration order instead of ranking static > param > wildcard
        for route in self._routes:
            if route.method != norm_method:
                continue
            params = self._match_segments(route.segments, target)
            if params is not None:
                return RouteMatch(handler=route.handler, params=params)
        return None

    @staticmethod
    def _match_segments(pattern: tuple[str, ...], target: tuple[str, ...]) -> dict[str, str] | None:
        params: dict[str, str] = {}
        for idx, seg in enumerate(pattern):
            if seg.startswith("*"):
                if idx >= len(target):
                    return None
                params[seg[1:]] = "/".join(target[idx:])
                return params
            if idx >= len(target):
                return None
            if seg.startswith(":"):
                params[seg[1:]] = target[idx]
            elif seg != target[idx]:
                return None
        if len(pattern) != len(target):
            return None
        return params
