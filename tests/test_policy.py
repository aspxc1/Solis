from __future__ import annotations

import io

from agent_harness.llm import ScriptedMockLLMClient
from agent_harness.runtime.agent_loop import AgentLoop
from agent_harness.runtime.breakers import CircuitBreaker
from agent_harness.runtime.policy import (
    ApprovalOutcome,
    PolicyDecision,
    ToolPolicy,
    make_cli_approver,
)
from agent_harness.runtime.sandbox import InMemoryFakeSandbox
from agent_harness.types import (
    BreakerConfig,
    BreakerReason,
    ExecResult,
    LLMResponse,
    RunStatus,
    ToolCall,
    ToolResult,
)


class _TtyStringIO(io.StringIO):
    def __init__(self, text: str, *, is_tty: bool) -> None:
        super().__init__(text)
        self._is_tty = is_tty

    def isatty(self) -> bool:
        return self._is_tty


def test_tool_policy_allow_deny_ask_and_session_allow() -> None:
    policy = ToolPolicy(
        {
            "run_command": PolicyDecision.DENY,
            "web_search": PolicyDecision.ASK,
            "request_package": PolicyDecision.ASK,
        }
    )

    assert policy.authorize(ToolCall(id="1", name="read_file", arguments={"path": "a.py"})) == (
        True,
        "",
    )
    denied, deny_msg = policy.authorize(
        ToolCall(id="2", name="run_command", arguments={"command": "ls"})
    )
    assert denied is False
    assert "denied by policy" in deny_msg

    headless_ok, headless_msg = policy.authorize(
        ToolCall(id="3", name="web_search", arguments={"query": "pytest"})
    )
    assert headless_ok is False
    assert "no interactive approver" in headless_msg

    search_call = ToolCall(id="4", name="web_search", arguments={"query": "pytest"})
    assert policy.authorize(search_call, lambda _: ApprovalOutcome.ALLOW_ONCE) == (True, "")
    assert policy.evaluate(search_call) == PolicyDecision.ASK

    assert policy.authorize(search_call, lambda _: ApprovalOutcome.ALLOW_SESSION) == (True, "")
    assert policy.evaluate(search_call) == PolicyDecision.ALLOW
    assert policy.authorize(search_call, lambda _: ApprovalOutcome.DENY) == (True, "")

    pkg_call = ToolCall(id="5", name="request_package", arguments={"packages": ["httpx"]})
    assert policy.authorize(pkg_call, lambda _: ApprovalOutcome.ALLOW_SESSION) == (True, "")
    assert policy.evaluate(pkg_call) == PolicyDecision.ASK
    pkg_ok, pkg_msg = policy.authorize(pkg_call, lambda _: ApprovalOutcome.DENY)
    assert pkg_ok is False
    assert "User denied" in pkg_msg


def test_make_cli_approver_tty_and_non_tty() -> None:
    non_tty_in = _TtyStringIO("y\n", is_tty=False)
    non_tty_out = io.StringIO()
    non_tty_approver = make_cli_approver(in_stream=non_tty_in, out_stream=non_tty_out)
    assert (
        non_tty_approver(ToolCall(id="1", name="web_search", arguments={"query": "x"}))
        == ApprovalOutcome.DENY
    )
    assert non_tty_out.getvalue() == ""

    tty_in = _TtyStringIO("y\na\nn\n\na\n", is_tty=True)
    tty_out = io.StringIO()
    approver = make_cli_approver(
        in_stream=tty_in,
        out_stream=tty_out,
        format_target=lambda call: str(call.arguments.get("query", call.arguments)),
    )
    search_call = ToolCall(id="2", name="web_search", arguments={"query": "python"})
    pkg_call = ToolCall(id="3", name="request_package", arguments={"packages": ["numpy"]})

    assert approver(search_call) == ApprovalOutcome.ALLOW_ONCE
    assert approver(search_call) == ApprovalOutcome.ALLOW_SESSION
    assert approver(search_call) == ApprovalOutcome.DENY
    assert approver(search_call) == ApprovalOutcome.DENY
    assert approver(pkg_call) == ApprovalOutcome.DENY

    prompts = tty_out.getvalue()
    assert "[y/N/a]" in prompts
    assert "Allow request_package" in prompts
    assert "[y/N]:" in prompts


def test_agent_loop_policy_denies_without_executing_and_allows_recovery() -> None:
    hook_calls: list[str] = []

    def hook(call: ToolCall, result: ToolResult, sandbox: object) -> ToolResult:
        hook_calls.append(call.name)
        return result

    policy = ToolPolicy({"run_command": PolicyDecision.DENY})
    llm = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c0", name="run_command", arguments={"command": "echo nope"})
                ]
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="finish", arguments={"summary": "Adapted"})]
            ),
        ]
    )
    with InMemoryFakeSandbox(
        exec_handler=lambda argv, timeout_s: ExecResult(exit_code=0)
    ) as sb:
        res = AgentLoop(
            llm=llm,
            sandbox=sb,
            post_tool_hook=hook,
            policy=policy,
        ).run(system_prompt="sys", user_prompt="go")
        assert sb.exec_history == []

    assert res.status == RunStatus.COMPLETED
    assert res.turns[0].tool_results[0].is_error is True
    assert res.turns[0].tool_results[0].error_type == "policy_denied"
    assert hook_calls == ["finish"]

    llm_repeat = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="r0", name="run_command", arguments={"command": "ls"})]
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="r1", name="run_command", arguments={"command": "ls"})]
            ),
        ]
    )
    with InMemoryFakeSandbox() as sb:
        res_trip = AgentLoop(
            llm=llm_repeat,
            sandbox=sb,
            policy=ToolPolicy({"run_command": PolicyDecision.DENY}),
            breaker=CircuitBreaker(BreakerConfig(max_consecutive_tool_errors=2)),
        ).run(system_prompt="sys", user_prompt="go")

    assert res_trip.status == RunStatus.BREAKER_TRIPPED
    assert res_trip.breaker_reason == BreakerReason.CONSECUTIVE_TOOL_ERRORS
