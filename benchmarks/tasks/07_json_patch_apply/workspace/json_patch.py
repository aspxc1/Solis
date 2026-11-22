"""RFC-6902 JSON Patch applier with RFC-6901 JSON Pointer navigation."""

from __future__ import annotations

from typing import Any


class PatchError(ValueError):
    """Raised when a JSON Patch document is malformed or cannot be applied."""


def _parse_pointer(pointer: str) -> list[str]:
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PatchError(f"JSON Pointer must start with '/', got {pointer!r}")
    # BUG 1: unescapes ~0 before ~1, turning '~01' into '/' instead of '~1'.
    return [seg.replace("~0", "~").replace("~1", "/") for seg in pointer[1:].split("/")]


def _parse_index(token: str, length: int, *, allow_end: bool = False) -> int:
    if token == "-" and allow_end:
        return length
    if not token.isdigit() or (len(token) > 1 and token.startswith("0")):
        raise PatchError(f"Invalid array index {token!r}")
    idx = int(token)
    upper = length if allow_end else length - 1
    if idx < 0 or idx > upper:
        raise PatchError(f"Array index {idx} out of bounds for length {length}")
    return idx


def _get_parent(root: Any, tokens: list[str]) -> tuple[Any, str]:
    curr = root
    for token in tokens[:-1]:
        if isinstance(curr, dict):
            if token not in curr:
                raise PatchError(f"Missing key {token!r}")
            curr = curr[token]
        elif isinstance(curr, list):
            idx = _parse_index(token, len(curr))
            curr = curr[idx]
        else:
            raise PatchError(f"Cannot traverse into non-container {type(curr).__name__}")
    return curr, tokens[-1]


def _get_value(root: Any, pointer: str) -> Any:
    curr = root
    for token in _parse_pointer(pointer):
        if isinstance(curr, dict):
            if token not in curr:
                raise PatchError(f"Missing key {token!r}")
            curr = curr[token]
        elif isinstance(curr, list):
            curr = curr[_parse_index(token, len(curr))]
        else:
            raise PatchError(f"Cannot traverse into non-container {type(curr).__name__}")
    return curr


def apply_json_patch(doc: Any, ops: list[dict[str, Any]]) -> Any:
    """Apply an RFC-6902 patch list to `doc` without mutating the input on failure."""
    # BUG 2: mutates `doc` in place instead of working on a deep copy.
    root = doc
    for op_obj in ops:
        op = op_obj.get("op")
        path = op_obj.get("path")
        if not isinstance(path, str):
            raise PatchError("Operation missing string 'path'")
        tokens = _parse_pointer(path)

        if op == "add":
            val = op_obj["value"]
            if not tokens:
                root = val
                continue
            parent, key = _get_parent(root, tokens)
            if isinstance(parent, dict):
                parent[key] = val
            elif isinstance(parent, list):
                parent.insert(_parse_index(key, len(parent), allow_end=True), val)
            else:
                raise PatchError("Cannot add to non-container")
        elif op == "remove":
            if not tokens:
                raise PatchError("Cannot remove document root")
            parent, key = _get_parent(root, tokens)
            if isinstance(parent, dict):
                if key not in parent:
                    raise PatchError(f"Missing key {key!r}")
                del parent[key]
            elif isinstance(parent, list):
                del parent[_parse_index(key, len(parent))]
            else:
                raise PatchError("Cannot remove from non-container")
        elif op == "replace":
            val = op_obj["value"]
            if not tokens:
                root = val
                continue
            parent, key = _get_parent(root, tokens)
            if isinstance(parent, dict):
                if key not in parent:
                    raise PatchError(f"Missing key {key!r}")
                parent[key] = val
            elif isinstance(parent, list):
                parent[_parse_index(key, len(parent))] = val
            else:
                raise PatchError("Cannot replace in non-container")
        elif op == "test":
            if _get_value(root, path) != op_obj.get("value"):
                raise PatchError(f"Test failed at {path!r}")
        else:
            raise PatchError(f"Unsupported op: {op!r}")
    return root
