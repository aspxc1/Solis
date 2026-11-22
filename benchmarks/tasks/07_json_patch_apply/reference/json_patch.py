"""RFC-6902 JSON Patch applier with RFC-6901 JSON Pointer navigation."""

from __future__ import annotations

import copy
from typing import Any


class PatchError(ValueError):
    """Raised when a JSON Patch document is malformed or cannot be applied."""


def _parse_pointer(pointer: str) -> list[str]:
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PatchError(f"JSON Pointer must start with '/', got {pointer!r}")
    return [seg.replace("~1", "/").replace("~0", "~") for seg in pointer[1:].split("/")]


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
            curr = curr[_parse_index(token, len(curr))]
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


def _json_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            return a == b
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return bool(a == b)


def _apply_add(root: Any, pointer: str, value: Any) -> Any:
    tokens = _parse_pointer(pointer)
    if not tokens:
        return copy.deepcopy(value)
    parent, key = _get_parent(root, tokens)
    if isinstance(parent, dict):
        parent[key] = copy.deepcopy(value)
    elif isinstance(parent, list):
        parent.insert(_parse_index(key, len(parent), allow_end=True), copy.deepcopy(value))
    else:
        raise PatchError("Cannot add to non-container")
    return root


def _apply_remove(root: Any, pointer: str) -> tuple[Any, Any]:
    tokens = _parse_pointer(pointer)
    if not tokens:
        raise PatchError("Cannot remove document root")
    parent, key = _get_parent(root, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise PatchError(f"Missing key {key!r}")
        return root, parent.pop(key)
    if isinstance(parent, list):
        return root, parent.pop(_parse_index(key, len(parent)))
    raise PatchError("Cannot remove from non-container")


def apply_json_patch(doc: Any, ops: list[dict[str, Any]]) -> Any:
    """Apply an RFC-6902 patch list to `doc` without mutating the input on failure."""
    root = copy.deepcopy(doc)
    for op_obj in ops:
        op = op_obj.get("op")
        path = op_obj.get("path")
        if not isinstance(path, str):
            raise PatchError("Operation missing string 'path'")

        if op == "add":
            if "value" not in op_obj:
                raise PatchError("Operation 'add' missing 'value'")
            root = _apply_add(root, path, op_obj["value"])
        elif op == "remove":
            root, _ = _apply_remove(root, path)
        elif op == "replace":
            if "value" not in op_obj:
                raise PatchError("Operation 'replace' missing 'value'")
            tokens = _parse_pointer(path)
            if not tokens:
                root = copy.deepcopy(op_obj["value"])
                continue
            parent, key = _get_parent(root, tokens)
            if isinstance(parent, dict):
                if key not in parent:
                    raise PatchError(f"Missing key {key!r}")
                parent[key] = copy.deepcopy(op_obj["value"])
            elif isinstance(parent, list):
                parent[_parse_index(key, len(parent))] = copy.deepcopy(op_obj["value"])
            else:
                raise PatchError("Cannot replace in non-container")
        elif op == "move":
            src = op_obj.get("from")
            if not isinstance(src, str):
                raise PatchError("Operation 'move' missing string 'from'")
            src_tokens = _parse_pointer(src)
            dst_tokens = _parse_pointer(path)
            if len(dst_tokens) > len(src_tokens) and dst_tokens[: len(src_tokens)] == src_tokens:
                raise PatchError("Cannot move a location into a proper child of itself")
            if src == path:
                _get_value(root, src)
                continue
            root, moved_val = _apply_remove(root, src)
            root = _apply_add(root, path, moved_val)
        elif op == "copy":
            src = op_obj.get("from")
            if not isinstance(src, str):
                raise PatchError("Operation 'copy' missing string 'from'")
            copied = _get_value(root, src)
            root = _apply_add(root, path, copied)
        elif op == "test":
            if "value" not in op_obj:
                raise PatchError("Operation 'test' missing 'value'")
            if not _json_equal(_get_value(root, path), op_obj["value"]):
                raise PatchError(f"Test failed at {path!r}")
        else:
            raise PatchError(f"Unsupported op: {op!r}")
    return root
