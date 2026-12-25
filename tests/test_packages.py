from __future__ import annotations

import pytest

from agent_harness.llm import ScriptedMockLLMClient
from agent_harness.runtime.agent_loop import AgentLoop
from agent_harness.runtime.packages import (
    MAX_PACKAGES_PER_REQUEST,
    PackageManager,
    render_package_dockerfile,
    validate_package_spec,
    validate_package_specs,
)
from agent_harness.runtime.policy import ApprovalOutcome, PolicyDecision, ToolPolicy
from agent_harness.runtime.sandbox import InMemoryFakeSandbox
from agent_harness.types import LLMResponse, RunStatus, ToolCall


@pytest.mark.parametrize(
    ("manager", "spec", "expected"),
    [
        ("pip", "pyyaml", "pyyaml"),
        ("pip", "requests>=2.31,<3", "requests<3,>=2.31"),
        ("pip", "uvicorn[standard]==0.30.0", "uvicorn[standard]==0.30.0"),
        ("pip", "zope.interface!=5.0", "zope.interface!=5.0"),
        ("pip", "pkg~=1.2.3", "pkg~=1.2.3"),
        ("pip", "pkg===1.2.3", "pkg===1.2.3"),
        ("pip", "  httpx  ", "httpx"),
        ("pip", "pkg >= 1.0", "pkg>=1.0"),
        ("pip", "", None),
        ("pip", "--index-url=https://evil.example", None),
        ("pip", "-e .", None),
        ("pip", "git+https://github.com/org/repo.git", None),
        ("pip", "pkg @ https://evil.example/p.whl", None),
        ("pip", "pkg; python_version < '3.12'", None),
        ("pip", "pkg>=1.2.3.+.foo", None),
        ("pip", "pkg;rm -rf /", None),
        ("pip", "pkg && echo hi", None),
        ("pip", "pkg/sub", None),
        ("pip", "pkg\\sub", None),
        ("apt", "jq", "jq"),
        ("apt", "libssl-dev", "libssl-dev"),
        ("apt", "g++-13", "g++-13"),
        ("apt", "python3.12", "python3.12"),
        ("apt", "", None),
        ("apt", "a", None),
        ("apt", "JQ", None),
        ("apt", "-y", None),
        ("apt", "jq;id", None),
        ("apt", "jq foo", None),
        ("apt", "a" * 129, None),
    ],
)
def test_validate_package_spec_pip_and_apt(
    manager: PackageManager,
    spec: str,
    expected: str | None,
) -> None:
    if expected is not None:
        assert validate_package_spec(spec, manager=manager) == expected
    else:
        with pytest.raises(ValueError):
            validate_package_spec(spec, manager=manager)


def test_validate_package_specs_dedup_and_limits() -> None:
    assert validate_package_specs(["six", "httpx", "six"], manager="pip") == ["six", "httpx"]
    with pytest.raises(ValueError):
        validate_package_specs([], manager="pip")
    with pytest.raises(ValueError):
        validate_package_specs(
            [f"pkg{i}" for i in range(MAX_PACKAGES_PER_REQUEST + 1)],
            manager="pip",
        )


def test_render_package_dockerfile() -> None:
    pip_df = render_package_dockerfile("sha256:abc123", ["pyyaml", "httpx>=0.27"], manager="pip")
    assert pip_df == (
        "FROM sha256:abc123\n"
        "USER 0:0\n"
        'RUN ["pip", "install", "--no-cache-dir", "--", "pyyaml", "httpx>=0.27"]\n'
        "USER 1000:1000\n"
    )

    apt_df = render_package_dockerfile("agent-harness-sandbox:latest", ["jq"], manager="apt")
    assert apt_df == (
        "FROM agent-harness-sandbox:latest\n"
        "USER 0:0\n"
        "RUN DEBIAN_FRONTEND=noninteractive apt-get update "
        "&& apt-get install -y --no-install-recommends -- jq "
        "&& rm -rf /var/lib/apt/lists/*\n"
        "USER 1000:1000\n"
    )

    for bad_base in ("", "base image", "base\nRUN evil"):
        with pytest.raises(ValueError):
            render_package_dockerfile(bad_base, ["six"], manager="pip")


def test_agent_loop_request_package_always_asks_and_executes_when_approved() -> None:
    outcomes = iter(
        [
            ApprovalOutcome.ALLOW_SESSION,
            ApprovalOutcome.DENY,
            ApprovalOutcome.ALLOW_ONCE,
        ]
    )
    prompts_seen: list[str] = []

    def approve(call: ToolCall) -> ApprovalOutcome:
        prompts_seen.append(call.id)
        return next(outcomes)

    policy = ToolPolicy({"request_package": PolicyDecision.ASK})
    llm = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="p1",
                        name="request_package",
                        arguments={"packages": ["six"], "reason": "compat helper"},
                    )
                ]
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="p2",
                        name="request_package",
                        arguments={"packages": ["jq"], "manager": "apt"},
                    )
                ]
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="p3",
                        name="request_package",
                        arguments={"packages": ["jq"], "manager": "apt"},
                    )
                ]
            ),
            LLMResponse(content="Packages handled."),
        ]
    )

    with InMemoryFakeSandbox() as sb:
        result = AgentLoop(
            llm=llm,
            sandbox=sb,
            policy=policy,
            approve_tool=approve,
        ).run(system_prompt="sys", user_prompt="install deps")

        assert result.status == RunStatus.COMPLETED
        assert prompts_seen == ["p1", "p2", "p3"]
        assert sb.installed_packages == [("pip", ["six"]), ("apt", ["jq"])]

        r1, r2, r3 = (turn.tool_results[0] for turn in result.turns[:3])
        assert r1.is_error is False
        assert "Installed pip package(s): six" in r1.output
        assert "/workspace preserved" in r1.output
        assert r2.is_error is True
        assert r2.error_type == "policy_denied"
        assert r3.is_error is False
        assert "Installed apt package(s): jq" in r3.output
