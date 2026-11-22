from __future__ import annotations

import pytest

from router import PathRouter


def test_static_beats_param_beats_wildcard() -> None:
    router = PathRouter()
    router.add_route("GET", "/items/*rest", "wildcard")
    router.add_route("GET", "/items/:item_id", "param")
    router.add_route("GET", "/items/featured", "static")

    assert router.resolve("GET", "/items/featured").handler == "static"  # type: ignore[union-attr]
    param_match = router.resolve("GET", "/items/123")
    assert param_match is not None and param_match.handler == "param"
    assert param_match.params == {"item_id": "123"}

    wild_match = router.resolve("GET", "/items/a/b/c")
    assert wild_match is not None and wild_match.handler == "wildcard"
    assert wild_match.params == {"rest": "a/b/c"}


def test_shared_prefix_backtracking_priority() -> None:
    router = PathRouter()
    router.add_route("POST", "/api/:version/users", "param_users")
    router.add_route("POST", "/api/v2/users", "v2_users")
    router.add_route("POST", "/api/v2/:resource", "v2_resource")

    m1 = router.resolve("POST", "/api/v2/users")
    assert m1 is not None and m1.handler == "v2_users"

    m2 = router.resolve("POST", "/api/v2/orders")
    assert m2 is not None and m2.handler == "v2_resource"
    assert m2.params == {"resource": "orders"}

    m3 = router.resolve("POST", "/api/v1/users")
    assert m3 is not None and m3.handler == "param_users"
    assert m3.params == {"version": "v1"}


def test_root_method_isolation_and_validation() -> None:
    router = PathRouter()
    router.add_route("GET", "/", "root")
    assert router.resolve("GET", "/").handler == "root"  # type: ignore[union-attr]
    assert router.resolve("POST", "/") is None

    with pytest.raises(ValueError):
        router.add_route("GET", "/a/*b/c", "bad")
    with pytest.raises(ValueError):
        router.add_route("GET", "no-leading-slash", "bad")
