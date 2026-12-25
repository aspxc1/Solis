from __future__ import annotations

import json

import httpx
import pytest

from agent_harness.llm import ScriptedMockLLMClient
from agent_harness.runtime.agent_loop import AgentLoop, build_default_registry
from agent_harness.runtime.policy import PolicyDecision, ToolPolicy
from agent_harness.runtime.sandbox import InMemoryFakeSandbox
from agent_harness.runtime.web_search import (
    DEFAULT_MAX_QUERY_CHARS,
    TavilySearchProvider,
    WebSearchError,
    WebSearchResult,
    format_search_results,
)
from agent_harness.types import LLMResponse, RunStatus, ToolCall


class _FakeSearchProvider:
    def __init__(self, results: list[WebSearchResult]) -> None:
        self._results = results
        self.queries: list[tuple[str, int]] = []

    def search(self, query: str, *, max_results: int = 5) -> list[WebSearchResult]:
        self.queries.append((query, max_results))
        return list(self._results)


def test_tavily_search_provider_request_parsing_and_errors() -> None:
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Pytest Docs",
                        "url": "https://docs.pytest.org/",
                        "content": "Parametrize tests cleanly.",
                    },
                    {
                        "title": "",
                        "url": "",
                        "content": "",
                    },
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = TavilySearchProvider("tvly-secret-key", client=client)
    results = provider.search("pytest parametrize", max_results=3)

    assert len(seen_requests) == 1
    req = seen_requests[0]
    assert str(req.url) == "https://api.tavily.com/search"
    assert req.method == "POST"
    assert req.headers["authorization"] == "Bearer tvly-secret-key"
    assert json.loads(req.content) == {
        "query": "pytest parametrize",
        "search_depth": "basic",
        "max_results": 3,
        "include_answer": False,
        "include_raw_content": False,
    }
    assert results == [
        WebSearchResult(
            title="Pytest Docs",
            url="https://docs.pytest.org/",
            snippet="Parametrize tests cleanly.",
        )
    ]

    for bad_query in ("", "   ", "x" * (DEFAULT_MAX_QUERY_CHARS + 1)):
        with pytest.raises(ValueError):
            provider.search(bad_query)
    with pytest.raises(ValueError):
        provider.search("ok", max_results=0)
    with pytest.raises(ValueError):
        TavilySearchProvider("   ")

    for status_code in (401, 500):
        err_client = httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(status_code, text="boom"))
        )
        err_provider = TavilySearchProvider("tvly-secret-key", client=err_client)
        with pytest.raises(WebSearchError) as exc_info:
            err_provider.search("pytest")
        assert str(status_code) in str(exc_info.value)
        assert "tvly-secret-key" not in str(exc_info.value)

    def raise_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    timeout_client = httpx.Client(transport=httpx.MockTransport(raise_timeout))
    timeout_provider = TavilySearchProvider("tvly-secret-key", client=timeout_client)
    with pytest.raises(WebSearchError, match="timed out"):
        timeout_provider.search("pytest")


def test_format_search_results_spotlighting_and_clipping() -> None:
    long_snippet = "word " * 300
    items = [
        WebSearchResult(
            title="Doc\nTitle",
            url="https://example.com/doc",
            snippet=long_snippet,
        )
    ]
    out1 = format_search_results("q", items, max_snippet_chars=50)
    out2 = format_search_results("q", items, max_snippet_chars=50)

    assert "UNTRUSTED WEB CONTENT" in out1
    assert "<untrusted_web_results nonce=" in out1
    assert "1. Doc Title" in out1
    assert "URL: https://example.com/doc" in out1
    assert "..." in out1
    assert out1 != out2

    empty = format_search_results("nothing", [], nonce="abcd1234")
    assert '<untrusted_web_results nonce="abcd1234" query="nothing">' in empty
    assert "(no results)" in empty
    assert '</untrusted_web_results nonce="abcd1234">' in empty


def test_agent_loop_web_search_registration_and_policy_gate() -> None:
    default_names = [d.name for d in build_default_registry().definitions()]
    assert "web_search" not in default_names

    provider = _FakeSearchProvider(
        [WebSearchResult(title="Example", url="https://example.com", snippet="Snippet text")]
    )
    registry = build_default_registry(web_search=provider)
    assert "web_search" in [d.name for d in registry.definitions()]

    llm_ok = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="s1",
                        name="web_search",
                        arguments={"query": "httpx mock transport", "max_results": 2},
                    )
                ]
            ),
            LLMResponse(content="Found it."),
        ]
    )
    with InMemoryFakeSandbox() as sb:
        res = AgentLoop(llm=llm_ok, sandbox=sb, registry=registry).run(
            system_prompt="sys",
            user_prompt="search",
        )
    assert res.status == RunStatus.COMPLETED
    assert provider.queries == [("httpx mock transport", 2)]
    assert "untrusted_web_results" in res.turns[0].tool_results[0].output

    blocked_provider = _FakeSearchProvider([])
    blocked_registry = build_default_registry(web_search=blocked_provider)
    llm_blocked = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="s2", name="web_search", arguments={"query": "secret?"})
                ]
            ),
            LLMResponse(content="Denied."),
        ]
    )
    with InMemoryFakeSandbox() as sb:
        res_blocked = AgentLoop(
            llm=llm_blocked,
            sandbox=sb,
            registry=blocked_registry,
            policy=ToolPolicy({"web_search": PolicyDecision.ASK}),
        ).run(system_prompt="sys", user_prompt="search")
    assert res_blocked.status == RunStatus.COMPLETED
    assert blocked_provider.queries == []
    assert res_blocked.turns[0].tool_results[0].is_error is True
    assert res_blocked.turns[0].tool_results[0].error_type == "policy_denied"
