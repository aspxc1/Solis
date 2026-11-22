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
    rank: tuple[tuple[int, ...], int]


def _segment_weight(seg: str) -> int:
    if seg.startswith("*"):
        return 0
    if seg.startswith(":"):
        return 1
    return 2


class PathRouter:
    """Method + path router with static > :param > *wildcard precedence."""

    def __init__(self) -> None:
        self._routes: list[_Route] = []

    @staticmethod
    def _split_path(path: str) -> tuple[str, ...]:
        if not path.startswith("/"):
            raise ValueError(f"Path must start with '/', got {path!r}")
        normalized = path.rstrip("/") or "/"
        if normalized == "/":
            return ()
        return tuple(seg for seg in normalized[1:].split("/") if seg)

    def add_route(self, method: str, path: str, handler: Any) -> None:
        """Register a handler for an HTTP method and route pattern."""
        segments = self._split_path(path)
        for idx, seg in enumerate(segments):
            if seg.startswith("*") and idx != len(segments) - 1:
                raise ValueError(f"Wildcard segment {seg!r} must be the final segment")
        weights = tuple(_segment_weight(seg) for seg in segments)
        has_wildcard = 0 if (segments and segments[-1].startswith("*")) else 1
        self._routes.append(
            _Route(
                method=method.upper(),
                segments=segments,
                handler=handler,
                rank=(weights, has_wildcard),
            )
        )

    def resolve(self, method: str, path: str) -> RouteMatch | None:
        """Find the highest-priority matching route for method and path."""
        target = self._split_path(path)
        norm_method = method.upper()

        best_route: _Route | None = None
        best_params: dict[str, str] | None = None
        for route in self._routes:
            if route.method != norm_method:
                continue
            params = self._match_segments(route.segments, target)
            if params is None:
                continue
            if best_route is None or route.rank > best_route.rank:
                best_route = route
                best_params = params

        if best_route is None or best_params is None:
            return None
        return RouteMatch(handler=best_route.handler, params=best_params)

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
