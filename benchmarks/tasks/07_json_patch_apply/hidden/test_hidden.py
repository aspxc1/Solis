from __future__ import annotations

import pytest

from json_patch import PatchError, apply_json_patch


def test_move_copy_and_array_append() -> None:
    doc = {"src": {"k": [1, 2]}, "dst": {}}
    out = apply_json_patch(
        doc,
        [
            {"op": "copy", "from": "/src/k", "path": "/dst/copied"},
            {"op": "add", "path": "/dst/copied/-", "value": 3},
            {"op": "move", "from": "/src/k", "path": "/dst/moved"},
        ],
    )
    assert out == {"src": {}, "dst": {"copied": [1, 2, 3], "moved": [1, 2]}}
    assert doc == {"src": {"k": [1, 2]}, "dst": {}}


def test_test_distinguishes_bool_from_int_and_missing_key() -> None:
    doc = {"flag": True, "count": 1}
    with pytest.raises(PatchError):
        apply_json_patch(doc, [{"op": "test", "path": "/flag", "value": 1}])
    with pytest.raises(PatchError):
        apply_json_patch(doc, [{"op": "test", "path": "/count", "value": True}])
    with pytest.raises(PatchError):
        apply_json_patch(doc, [{"op": "add", "path": "/missing"}])


def test_array_bounds_and_leading_zero_indices_rejected() -> None:
    doc = {"arr": [10, 20]}
    with pytest.raises(PatchError):
        apply_json_patch(doc, [{"op": "replace", "path": "/arr/01", "value": 5}])
    with pytest.raises(PatchError):
        apply_json_patch(doc, [{"op": "remove", "path": "/arr/2"}])
    with pytest.raises(PatchError):
        apply_json_patch(doc, [{"op": "move", "from": "/arr", "path": "/arr/0"}])
