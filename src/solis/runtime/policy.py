from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable, Mapping
from enum import StrEnum
from typing import TextIO

from solis.types import ToolCall

DEFAULT_NEVER_SESSION_ALLOW: frozenset[str] = frozenset(
    {"request_package", "git_commit", "git_branch", "git_push"}
)


class PolicyDecision(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


class ApprovalOutcome(StrEnum):
    ALLOW_ONCE = "allow_once"
    ALLOW_SESSION = "allow_session"
    DENY = "deny"


ApprovalFn = Callable[[ToolCall], ApprovalOutcome]


class ToolPolicy:
    def __init__(
        self,
        rules: Mapping[str, PolicyDecision] | None = None,
        *,
        default: PolicyDecision = PolicyDecision.ALLOW,
        never_session_allow: Iterable[str] = DEFAULT_NEVER_SESSION_ALLOW,
    ) -> None:
        self._rules: dict[str, PolicyDecision] = dict(rules) if rules is not None else {}
        self._default = default
        self._never_session_allow: frozenset[str] = frozenset(never_session_allow)
        self._session_allowed: set[str] = set()

    @property
    def never_session_allow(self) -> frozenset[str]:
        return self._never_session_allow

    def evaluate(self, call: ToolCall) -> PolicyDecision:
        if call.name in self._session_allowed:
            return PolicyDecision.ALLOW
        return self._rules.get(call.name, self._default)

    def authorize(
        self,
        call: ToolCall,
        approve: ApprovalFn | None = None,
    ) -> tuple[bool, str]:
        decision = self.evaluate(call)
        if decision == PolicyDecision.ALLOW:
            return True, ""
        if decision == PolicyDecision.DENY:
            return False, f"Tool '{call.name}' is denied by policy."
        if approve is None:
            return (
                False,
                f"Tool '{call.name}' requires approval, but no interactive approver is available.",
            )
        outcome = approve(call)
        if outcome == ApprovalOutcome.ALLOW_ONCE:
            return True, ""
        if outcome == ApprovalOutcome.ALLOW_SESSION:
            if call.name not in self._never_session_allow:
                self._session_allowed.add(call.name)
            return True, ""
        return False, f"User denied tool call '{call.name}'."


def make_cli_approver(
    *,
    in_stream: TextIO | None = None,
    out_stream: TextIO | None = None,
    format_target: Callable[[ToolCall], str] | None = None,
    never_session_allow: frozenset[str] = DEFAULT_NEVER_SESSION_ALLOW,
) -> ApprovalFn:
    stream_in = in_stream if in_stream is not None else sys.stdin
    stream_out = out_stream if out_stream is not None else sys.stdout

    def approve(call: ToolCall) -> ApprovalOutcome:
        if not stream_in.isatty():
            return ApprovalOutcome.DENY
        label = (
            format_target(call)
            if format_target is not None
            else json.dumps(call.arguments, sort_keys=True)
        )
        allow_session = call.name not in never_session_allow
        choices = "[y/N/a]" if allow_session else "[y/N]"
        stream_out.write(f"Allow {call.name}({label})? {choices}: ")
        stream_out.flush()
        try:
            raw = stream_in.readline()
        except (EOFError, KeyboardInterrupt):
            return ApprovalOutcome.DENY
        if not raw:
            return ApprovalOutcome.DENY
        answer = raw.strip().lower()
        if answer in {"y", "yes"}:
            return ApprovalOutcome.ALLOW_ONCE
        if allow_session and answer in {"a", "always"}:
            return ApprovalOutcome.ALLOW_SESSION
        return ApprovalOutcome.DENY

    return approve
