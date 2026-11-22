from __future__ import annotations

import pytest

from json_patch import PatchError, apply_json_patch


def test_atomic_rollback_on_failure() -> None:
    original = {"a": 1, "items": [10, 20]}
    ops = [
        {"op": "replace", "path": "/a", "value": 99},
        {"op": "test", "path": "/items/0", "value": 999},
    ]
    with pytest.raises(PatchError):
        apply_json_patch(original, ops)
    assert original == {"a": 1, "items": [10, 20]}


def test_pointer_tilde_unescaping_order() -> None:
    doc = {"~1": "tilde-one", "a/b": "slash"}
    out = apply_json_patch(
        doc,
        [
            {"op": "replace", "path": "/~01", "value": "updated"},
            {"op": "remove", "path": "/a~1b"},
        ],
    )
    assert out == {"~1": "updated"}
    assert doc == {"~1": "tilde-one", "a/b": "slash"}
