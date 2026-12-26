from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from fakes import InMemoryFakeSandbox
from solis.llm import ScriptedMockLLMClient
from solis.runtime.agent_loop import AgentLoop
from solis.runtime.git_tools import GitToolError, HostGitRunner, is_git_repo_root
from solis.runtime.policy import ApprovalOutcome, PolicyDecision, ToolPolicy
from solis.runtime.tools import build_default_registry
from solis.types import LLMResponse, RunStatus, ToolCall


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "other.py").write_text("y = 1\n", encoding="utf-8")
    _git(repo, "add", "app.py", "other.py")
    _git(repo, "commit", "-m", "initial commit")


def test_is_git_repo_root_rejects_non_git_and_subdirs(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    assert is_git_repo_root(plain) is False

    repo = tmp_path / "repo"
    _init_repo(repo)
    sub = repo / "sub"
    sub.mkdir()
    assert is_git_repo_root(repo) is True
    assert is_git_repo_root(sub) is False


def test_host_git_read_and_input_validation(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "app.py").write_text("x = 2\n", encoding="utf-8")

    runner = HostGitRunner(repo, max_output_chars=120)
    assert "main" in runner.read("status")
    assert "app.py" in runner.read("status")
    assert "+x = 2" in runner.read("diff", path="app.py")
    assert "initial commit" in runner.read("log", limit=5)
    assert "main" in runner.read("branches")

    with pytest.raises(GitToolError):
        runner.read("diff", ref="--output=/tmp/leak")
    with pytest.raises(GitToolError):
        runner.read("log", limit=0)

    (repo / "big.txt").write_text("a" * 500, encoding="utf-8")
    diff_out = runner.read("diff")
    # Untracked file won't show in diff; modify app.py to test truncation.
    (repo / "app.py").write_text("x = " + ("1" * 300) + "\n", encoding="utf-8")
    truncated = runner.read("diff")
    assert "truncated" in truncated
    assert diff_out == "(no diff)" or "app.py" in diff_out


def test_host_git_commit_only_requested_paths_and_guards(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)

    (repo / "app.py").write_text("x = 2\n", encoding="utf-8")
    (repo / "new.py").write_text("z = 3\n", encoding="utf-8")
    (repo / "other.py").unlink()
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")

    blocked = False
    runner = HostGitRunner(repo, is_sync_blocked=lambda: blocked)

    blocked = True
    with pytest.raises(GitToolError, match="sync is currently blocked"):
        runner.commit(["app.py"], "blocked")
    blocked = False

    with pytest.raises(GitToolError):
        runner.commit([".env"], "leak secret")
    with pytest.raises(GitToolError):
        runner.commit([".git/config"], "tamper")
    with pytest.raises(GitToolError):
        runner.commit(["missing.py"], "missing")

    # Symlink refusal (skip if host forbids creating symlinks).
    outside = tmp_path / "outside.txt"
    outside.write_text("outside\n", encoding="utf-8")
    sym = repo / "link.txt"
    try:
        os.symlink(outside, sym)
    except OSError:
        sym = Path()
    if sym == repo / "link.txt":
        with pytest.raises(GitToolError, match="symlink"):
            runner.commit(["link.txt"], "symlink")

    summary = runner.commit(["app.py", "new.py", "other.py", "app.py"], "update app and add new")
    assert "update app and add new" in summary

    committed_files = set(_git(repo, "show", "--name-only", "--pretty=format:").splitlines())
    assert committed_files == {"app.py", "new.py", "other.py"}


def test_host_git_branch_and_push_with_local_remote(tmp_path: Path) -> None:
    bare = tmp_path / "remote.git"
    bare.mkdir()
    _git(bare, "init", "--bare", "-b", "main")

    repo = tmp_path / "repo"
    _init_repo(repo)
    _git(repo, "remote", "add", "origin", str(bare))

    sync_calls: list[str] = []
    blocked = False
    runner = HostGitRunner(
        repo,
        is_sync_blocked=lambda: blocked,
        on_workspace_changed=lambda: sync_calls.append("synced") or "+0 ~1 -0",
    )

    with pytest.raises(GitToolError):
        runner.branch("create", "--bad-name")

    assert "feature/demo" in runner.branch("create", "feature/demo")
    (repo / "app.py").write_text("x = 42\n", encoding="utf-8")
    runner.commit(["app.py"], "feature update")

    blocked = True
    with pytest.raises(GitToolError, match="sync is currently blocked"):
        runner.branch("switch", "main")
    blocked = False

    switch_msg = runner.branch("switch", "main")
    assert "Switched to branch 'main'" in switch_msg
    assert "+0 ~1 -0" in switch_msg
    assert sync_calls == ["synced"]

    runner.branch("switch", "feature/demo")
    push_msg = runner.push()
    assert push_msg
    remote_branches = _git(bare, "branch", "--list")
    assert "feature/demo" in remote_branches

    no_remote = tmp_path / "no_remote"
    _init_repo(no_remote)
    with pytest.raises(GitToolError, match="not configured"):
        HostGitRunner(no_remote).push()


def test_agent_loop_git_policy_enforces_always_ask_on_writes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "app.py").write_text("x = 2\n", encoding="utf-8")

    runner = HostGitRunner(repo)
    registry = build_default_registry(git_runner=runner)
    policy = ToolPolicy(
        {
            "git_commit": PolicyDecision.ASK,
            "git_branch": PolicyDecision.ASK,
            "git_push": PolicyDecision.ASK,
        }
    )

    asked: list[str] = []
    outcomes = iter([ApprovalOutcome.ALLOW_SESSION, ApprovalOutcome.DENY])

    def approve(call: ToolCall) -> ApprovalOutcome:
        asked.append(call.name)
        return next(outcomes)

    llm = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="g1", name="git_read", arguments={"action": "status"})
                ]
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="g2",
                        name="git_commit",
                        arguments={"paths": ["app.py"], "message": "commit app"},
                    )
                ]
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="g3",
                        name="git_branch",
                        arguments={"action": "create", "name": "blocked-branch"},
                    )
                ]
            ),
            LLMResponse(content="Done."),
        ]
    )

    with InMemoryFakeSandbox() as sb:
        result = AgentLoop(
            llm=llm,
            sandbox=sb,
            registry=registry,
            policy=policy,
            approve_tool=approve,
        ).run(system_prompt="sys", user_prompt="check and commit")

    assert result.status == RunStatus.COMPLETED
    assert asked == ["git_commit", "git_branch"]
    assert result.turns[0].tool_results[0].is_error is False
    assert "app.py" in result.turns[0].tool_results[0].output
    assert result.turns[1].tool_results[0].is_error is False
    assert "commit app" in result.turns[1].tool_results[0].output
    assert result.turns[2].tool_results[0].is_error is True
    assert result.turns[2].tool_results[0].error_type == "policy_denied"
    assert _git(repo, "branch", "--show-current") == "main"
