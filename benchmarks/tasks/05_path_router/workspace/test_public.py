from __future__ import annotations

from router import PathRouter


def test_static_beats_wildcard_regardless_of_registration_order() -> None:
    router = PathRouter()
    router.add_route("GET", "/files/*filepath", "serve_file")
    router.add_route("GET", "/files/health", "healthcheck")

    match = router.resolve("GET", "/files/health")
    assert match is not None
    assert match.handler == "healthcheck"
    assert match.params == {}

    other = router.resolve("GET", "/files/assets/app.js")
    assert other is not None
    assert other.handler == "serve_file"
    assert other.params == {"filepath": "assets/app.js"}


def test_trailing_slash_normalization() -> None:
    router = PathRouter()
    router.add_route("GET", "/users/:id/", "get_user")

    match = router.resolve("get", "/users/42")
    assert match is not None
    assert match.handler == "get_user"
    assert match.params == {"id": "42"}
