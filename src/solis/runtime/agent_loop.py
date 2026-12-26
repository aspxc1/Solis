from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from solis.llm import ContextOverflowError, LLMClient
from solis.runtime.breakers import CircuitBreaker
from solis.runtime.compaction import (
    CompactionEvent,
    clear_old_tool_outputs,
    summarize_older_turns,
)
from solis.runtime.git_tools import (
    MAX_COMMIT_PATHS,
    MAX_LOG_LIMIT,
    GitBranchAction,
    GitReadAction,
    HostGitRunner,
)
from solis.runtime.packages import MAX_PACKAGES_PER_REQUEST, PackageManager
from solis.runtime.paths import UnsafePathError, validate_writable_workspace_path
from solis.runtime.policy import ApprovalFn, ToolPolicy
from solis.runtime.sandbox import SandboxProtocol
from solis.runtime.web_search import (
    DEFAULT_MAX_QUERY_CHARS,
    WebSearchProvider,
    format_search_results,
)
from solis.types import (
    BreakerReason,
    ChatMessage,
    LLMResponse,
    MessageRole,
    RunStatus,
    ToolCall,
    ToolDefinition,
    ToolResult,
)


class ReadFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        min_length=1,
        description="Workspace-relative file path to read.",
    )
    start_line: int | None = Field(
        default=None,
        ge=1,
        description="Optional 1-based starting line number (inclusive).",
    )
    end_line: int | None = Field(
        default=None,
        ge=1,
        description="Optional 1-based ending line number (inclusive).",
    )


class WriteFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        min_length=1,
        description="Workspace-relative file path to create or overwrite (no .git/ or .env*).",
    )
    content: str = Field(
        description="Full UTF-8 text content to write to the file.",
    )


class EditFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        min_length=1,
        description="Workspace-relative path of an existing file to edit (no .git/ or .env*).",
    )
    old_str: str = Field(
        min_length=1,
        description="Exact existing text to match (omit read_file line-number prefixes).",
    )
    new_str: str = Field(
        description="Replacement text (must differ from old_str).",
    )
    replace_all: bool = Field(
        default=False,
        description="Replace every occurrence of old_str instead of requiring a unique match.",
    )


class ListFilesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        default=".",
        min_length=1,
        description="Workspace-relative directory path to list (defaults to '.').",
    )


class SearchFilesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pattern: str = Field(
        min_length=1,
        description="Regular expression pattern to search for via ripgrep.",
    )
    path: str = Field(
        default=".",
        min_length=1,
        description="Workspace-relative directory or file path to search within.",
    )
    glob: str | None = Field(
        default=None,
        min_length=1,
        description="Optional ripgrep glob filter (e.g. '*.py' or '!tests/**').",
    )


class RunCommandArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: str = Field(
        min_length=1,
        description="Shell command to execute inside the offline sandbox (/workspace).",
    )
    timeout_s: float = Field(
        default=30.0,
        gt=0.0,
        le=300.0,
        description="Command timeout in seconds (default 30, max 300).",
    )


class WebSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=DEFAULT_MAX_QUERY_CHARS,
        description="Search query string sent via the host (max 300 chars).",
    )
    max_results: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of search results to return (1-10, default 5).",
    )


class RequestPackageArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    packages: list[str] = Field(
        min_length=1,
        max_length=MAX_PACKAGES_PER_REQUEST,
        description=(
            "Packages to install (max 10). Use PEP 508 specs without URLs/markers for pip, "
            "or lowercase Debian package names for apt."
        ),
    )
    manager: PackageManager = Field(
        default="pip",
        description="Package manager to use: 'pip' (default) or 'apt'.",
    )
    reason: str | None = Field(
        default=None,
        description="Short justification displayed directly in the user's [y/N] approval prompt.",
    )


class GitReadArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: GitReadAction = Field(
        description="Read operation: 'status', 'diff', 'log', or 'branches'.",
    )
    path: str | None = Field(
        default=None,
        min_length=1,
        description="Optional workspace-relative path filter (applies to 'diff' and 'log').",
    )
    staged: bool = Field(
        default=False,
        description="When true with action='diff', inspect staged changes (--cached).",
    )
    ref: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Optional commit, branch, or range (e.g. 'HEAD~1') for 'diff' or 'log'. "
            "Must not start with '-'."
        ),
    )
    limit: int = Field(
        default=10,
        ge=1,
        le=MAX_LOG_LIMIT,
        description="Maximum number of commits to show for action='log' (1-50, default 10).",
    )


class GitCommitArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paths: list[str] = Field(
        min_length=1,
        max_length=MAX_COMMIT_PATHS,
        description=(
            "Explicit workspace-relative file paths to stage and commit "
            "(modified, new, or deleted; blocks .env*, .git/, and symlinks)."
        ),
    )
    message: str = Field(
        min_length=1,
        description="Non-empty commit message shown in the user's [y/N] approval prompt.",
    )


class GitBranchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: GitBranchAction = Field(
        description="Branch action: 'create' (new branch and switch) or 'switch' (existing).",
    )
    name: str = Field(
        min_length=1,
        description="Valid git branch name (must not start with '-').",
    )


class GitPushArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    branch: str | None = Field(
        default=None,
        min_length=1,
        description="Branch to push to origin (defaults to the current checked-out branch).",
    )


PostToolHook = Callable[[ToolCall, ToolResult, SandboxProtocol], ToolResult]


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any, SandboxProtocol], str]


@dataclass(frozen=True)
class LoopTurn:
    step_index: int
    response: LLMResponse
    tool_calls: list[ToolCall]
    tool_results: list[ToolResult]
    delta_messages: list[ChatMessage] = field(default_factory=list)


OnTurnCallback = Callable[[LoopTurn], None]
OnCompactionCallback = Callable[[CompactionEvent], None]


@dataclass(frozen=True)
class AgentLoopConfig:
    max_steps: int | None = None
    temperature: float = 0.0
    max_completion_tokens: int | None = None
    max_tool_output_chars: int = 16_000
    model: str | None = None
    compact_at_tokens: int | None = None
    keep_recent_turns: int = 2
    max_compactions: int | None = None
    compaction_model: str | None = None


@dataclass(frozen=True)
class AgentRunResult:
    status: RunStatus
    breaker_reason: BreakerReason | None
    final_summary: str | None
    messages: list[ChatMessage]
    turns: list[LoopTurn]
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cached_prompt_tokens: int
    compactions: list[CompactionEvent] = field(default_factory=list)


def make_post_edit_check_hook(
    checks_by_suffix: Mapping[str, Sequence[str]],
    *,
    timeout_s: float = 10.0,
) -> PostToolHook:
    if timeout_s <= 0:
        raise ValueError(f"timeout_s must be > 0, got {timeout_s}")

    normalized: dict[str, tuple[str, ...]] = {}
    for raw_suffix, cmd in checks_by_suffix.items():
        suffix = raw_suffix.strip().lower()
        if not suffix:
            raise ValueError("Check suffix must not be empty")
        if not suffix.startswith("."):
            suffix = f".{suffix}"
        if not cmd:
            raise ValueError(f"Check command for suffix {suffix!r} must not be empty")
        normalized[suffix] = tuple(cmd)

    def _hook(call: ToolCall, result: ToolResult, sandbox: SandboxProtocol) -> ToolResult:
        if call.name not in {"write_file", "edit_file"} or result.is_error:
            return result
        raw_path = call.arguments.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            return result
        suffix = PurePosixPath(raw_path).suffix.lower()
        template = normalized.get(suffix)
        if template is None:
            return result

        argv = [part.replace("{path}", raw_path) for part in template]
        exec_res = sandbox.exec(argv, timeout_s=timeout_s)
        if exec_res.exit_code == 0:
            return result

        detail_parts: list[str] = []
        stderr_text = exec_res.stderr.strip()
        stdout_text = exec_res.stdout.strip()
        if stderr_text:
            detail_parts.append(stderr_text)
        if stdout_text:
            detail_parts.append(stdout_text)
        if not detail_parts:
            if exec_res.timed_out:
                detail_parts.append("timed out")
            elif exec_res.oom_killed:
                detail_parts.append("oom killed")
            else:
                detail_parts.append("(no output)")
        detail = "\n".join(detail_parts)
        return result.model_copy(
            update={
                "output": (
                    f"{result.output}\n"
                    f"[post-edit check failed (exit {exec_res.exit_code})]:\n{detail}"
                )
            }
        )

    return _hook


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register[TArgs: BaseModel](
        self,
        *,
        name: str,
        description: str,
        args_model: type[TArgs],
        handler: Callable[[TArgs, SandboxProtocol], str],
    ) -> None:
        if name in self._tools:
            raise ValueError(f"Duplicate tool name: {name!r}")
        self._tools[name] = RegisteredTool(
            name=name,
            description=description,
            args_model=args_model,
            handler=handler,
        )

    def definitions(self) -> list[ToolDefinition]:
        result: list[ToolDefinition] = []
        for tool in self._tools.values():
            result.append(
                ToolDefinition(
                    name=tool.name,
                    description=tool.description,
                    parameters=tool.args_model.model_json_schema(),
                )
            )
        return result

    def execute(self, tool_call: ToolCall, sandbox: SandboxProtocol) -> ToolResult:
        registered = self._tools.get(tool_call.name)
        if registered is None:
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                output=f"Unknown tool: {tool_call.name}",
                is_error=True,
                error_type="unknown_tool",
            )

        try:
            parsed_args = registered.args_model.model_validate(tool_call.arguments)
        except ValidationError as exc:
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                output=str(exc),
                is_error=True,
                error_type="validation_error",
            )

        try:
            output = registered.handler(parsed_args, sandbox)
        except UnsafePathError as exc:
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                output=str(exc),
                is_error=True,
                error_type="unsafe_path",
            )
        except Exception as exc:
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                output=f"{type(exc).__name__}: {exc}",
                is_error=True,
                error_type=type(exc).__name__,
            )

        return ToolResult(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            output=output,
            is_error=False,
        )


def _handle_read_file(args: ReadFileArgs, sandbox: SandboxProtocol) -> str:
    return sandbox.read_file(args.path, start_line=args.start_line, end_line=args.end_line)


def _handle_write_file(args: WriteFileArgs, sandbox: SandboxProtocol) -> str:
    validate_writable_workspace_path(args.path)
    sandbox.write_file(args.path, args.content)
    byte_count = len(args.content.encode("utf-8"))
    return f"Wrote {byte_count} bytes to {args.path}"


def _handle_edit_file(args: EditFileArgs, sandbox: SandboxProtocol) -> str:
    validate_writable_workspace_path(args.path)
    if args.old_str == args.new_str:
        raise ValueError("Edit file must produce changes in the file.")
    content = sandbox.read_bytes(args.path).decode("utf-8")
    target_old = args.old_str
    target_new = args.new_str
    count = content.count(target_old)

    if count == 0 and "\r\n" in content and "\r\n" not in target_old:
        target_old = target_old.replace("\n","\r\n")
        target_new = target_new.replace("\n","\r\n")
        count = content.count(target_old)
    if count == 0:
        raise ValueError(
            "Target string found no match; omit line-number prefixes from read_file "
            "and match exact indentation."
        )
    if count > 1 and not args.replace_all:
        raise ValueError("Target string found more than one match and replace all is not on.")
    content = content.replace(target_old, target_new)
    sandbox.write_file(path=args.path, content=content)
    return f"Replaced {count} occurrences to {args.path}"


def _handle_list_files(args: ListFilesArgs, sandbox: SandboxProtocol) -> str:
    files = sandbox.list_files(args.path)
    if not files:
        return "(no files)"
    return "\n".join(files)


def _handle_search_files(args: SearchFilesArgs, sandbox: SandboxProtocol) -> str:
    search_matches, truncated = sandbox.search_files(args.pattern, path=args.path, glob=args.glob)
    if not search_matches:
        return "(no matches)"

    if truncated:
        search_matches.append("[results truncated — narrow with path or glob]")
    return "\n".join(search_matches)


def _handle_run_command(args: RunCommandArgs, sandbox: SandboxProtocol) -> str:
    exec_res = sandbox.exec(["/bin/sh", "-c", args.command], timeout_s=args.timeout_s)
    parts: list[str] = [f"exit_code: {exec_res.exit_code}"]
    if exec_res.timed_out:
        parts.append("timed_out: true")
    if exec_res.oom_killed:
        parts.append("oom_killed: true")
    if exec_res.stdout:
        parts.append(f"stdout:\n{exec_res.stdout}")
    if exec_res.stdout_truncated:
        parts.append("[stdout truncated at sandbox cap — narrow output or redirect to a file]")
    if exec_res.stderr:
        parts.append(f"stderr:\n{exec_res.stderr}")
    if exec_res.stderr_truncated:
        parts.append("[stderr truncated at sandbox cap — narrow output or redirect to a file]")
    return "\n".join(parts)


def _handle_request_package(args: RequestPackageArgs, sandbox: SandboxProtocol) -> str:
    image_id = sandbox.install_packages(args.packages, manager=args.manager)
    pkg_list = ", ".join(args.packages)
    return (
        f"Installed {args.manager} package(s): {pkg_list}. "
        f"Sandbox restarted on derived image {image_id[:19]} with /workspace preserved."
    )


def register_web_search_tool(registry: ToolRegistry, provider: WebSearchProvider) -> None:
    def _handle_web_search(args: WebSearchArgs, sandbox: SandboxProtocol) -> str:
        results = provider.search(args.query, max_results=args.max_results)
        return format_search_results(args.query, results)

    registry.register(
        name="web_search",
        description=(
            "Search the web via the host (offline sandbox stays isolated). "
            "Returns untrusted reference snippets for docs and API lookups."
        ),
        args_model=WebSearchArgs,
        handler=_handle_web_search,
    )


def register_git_tools(registry: ToolRegistry, git_runner: HostGitRunner) -> None:
    def _handle_git_read(args: GitReadArgs, sandbox: SandboxProtocol) -> str:
        return git_runner.read(
            args.action,
            path=args.path,
            staged=args.staged,
            ref=args.ref,
            limit=args.limit,
        )

    def _handle_git_commit(args: GitCommitArgs, sandbox: SandboxProtocol) -> str:
        return git_runner.commit(args.paths, args.message)

    def _handle_git_branch(args: GitBranchArgs, sandbox: SandboxProtocol) -> str:
        return git_runner.branch(args.action, args.name)

    def _handle_git_push(args: GitPushArgs, sandbox: SandboxProtocol) -> str:
        return git_runner.push(branch=args.branch)

    registry.register(
        name="git_read",
        description=(
            "Inspect the host git repository (status, diff, log, or branches). "
            "Use this instead of running git inside the sandbox."
        ),
        args_model=GitReadArgs,
        handler=_handle_git_read,
    )
    registry.register(
        name="git_commit",
        description=(
            "Stage and commit the explicitly listed workspace files on the host git repository. "
            "Always requires user approval."
        ),
        args_model=GitCommitArgs,
        handler=_handle_git_commit,
    )
    registry.register(
        name="git_branch",
        description=(
            "Create a new branch or switch branches on the host git repository "
            "(switching resyncs the sandbox). Always requires user approval."
        ),
        args_model=GitBranchArgs,
        handler=_handle_git_branch,
    )
    registry.register(
        name="git_push",
        description=(
            "Push a branch to origin on the host (never force-pushes). "
            "Always requires user approval."
        ),
        args_model=GitPushArgs,
        handler=_handle_git_push,
    )


def build_default_registry(
    *,
    web_search: WebSearchProvider | None = None,
    git_runner: HostGitRunner | None = None,
) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        name="read_file",
        description="Read a file from the workspace with optional 1-based line bounds.",
        args_model=ReadFileArgs,
        handler=_handle_read_file,
    )
    registry.register(
        name="write_file",
        description="Write UTF-8 text content to a file in the workspace.",
        args_model=WriteFileArgs,
        handler=_handle_write_file,
    )
    registry.register(
        name="edit_file",
        description=(
            "Replace an exact text snippet in an existing file. Omit line-number prefixes "
            "from read_file; include surrounding context lines so old_str matches uniquely "
            "(or set replace_all=true). Use write_file to create new files."
        ),
        args_model=EditFileArgs,
        handler=_handle_edit_file,
    )
    registry.register(
        name="list_files",
        description="List files inside a workspace directory.",
        args_model=ListFilesArgs,
        handler=_handle_list_files,
    )
    registry.register(
        name="search_files",
        description=(
            "Search workspace files with a regex pattern (ripgrep). "
            "Returns matching path:line:text entries; optionally narrow with path or glob."
        ),
        args_model=SearchFilesArgs,
        handler=_handle_search_files,
    )
    registry.register(
        name="run_command",
        description="Execute a shell command inside the sandbox.",
        args_model=RunCommandArgs,
        handler=_handle_run_command,
    )
    registry.register(
        name="request_package",
        description=(
            "Request host-mediated installation of pip or apt packages into a derived "
            "ephemeral sandbox image, preserving /workspace while keeping the container offline. "
            "Always requires user approval."
        ),
        args_model=RequestPackageArgs,
        handler=_handle_request_package,
    )
    if web_search is not None:
        register_web_search_tool(registry, web_search)
    if git_runner is not None:
        register_git_tools(registry, git_runner)
    return registry


class AgentSession:
    def __init__(
        self,
        *,
        system_prompt: str,
        llm: LLMClient,
        sandbox: SandboxProtocol,
        registry: ToolRegistry,
        config: AgentLoopConfig,
        post_tool_hook: PostToolHook | None = None,
        breaker: CircuitBreaker | None = None,
        on_turn: OnTurnCallback | None = None,
        on_compaction: OnCompactionCallback | None = None,
        policy: ToolPolicy | None = None,
        approve_tool: ApprovalFn | None = None,
    ) -> None:
        self._llm = llm
        self._sandbox = sandbox
        self._registry = registry
        self._tool_defs = registry.definitions()
        self._config = config
        self._post_tool_hook = post_tool_hook
        self._breaker = breaker
        self._on_turn = on_turn
        self._on_compaction = on_compaction
        self._policy = policy
        self._approve_tool = approve_tool

        self.messages: list[ChatMessage] = [
            ChatMessage(role=MessageRole.SYSTEM, content=system_prompt)
        ]
        self.turns: list[LoopTurn] = []
        self.compactions: list[CompactionEvent] = []
        self.step_index = 0
        self.last_prompt_tokens = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cached_prompt_tokens = 0

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    def _build_result(
        self,
        status: RunStatus,
        breaker_reason: BreakerReason | None,
        final_summary: str | None,
    ) -> AgentRunResult:
        return AgentRunResult(
            status=status,
            breaker_reason=breaker_reason,
            final_summary=final_summary,
            messages=self.messages,
            turns=self.turns,
            total_prompt_tokens=self.total_prompt_tokens,
            total_completion_tokens=self.total_completion_tokens,
            total_cached_prompt_tokens=self.total_cached_prompt_tokens,
            compactions=self.compactions,
        )

    def _record_turn(self, turn: LoopTurn) -> None:
        self.turns.append(turn)
        if self._on_turn is not None:
            self._on_turn(turn)

    def _record_compaction(self, event: CompactionEvent) -> None:
        self.compactions.append(event)
        if self._on_compaction is not None:
            self._on_compaction(event)

    def _can_compact(self) -> bool:
        return (
            self._config.max_compactions is None
            or len(self.compactions) < self._config.max_compactions
        )

    def _try_clear_stage(self) -> CompactionEvent | None:
        new_messages, cleared_count, chars_saved = clear_old_tool_outputs(
            self.messages,
            keep_recent_turns=self._config.keep_recent_turns,
        )
        if cleared_count == 0:
            return None
        self.messages = new_messages
        self.last_prompt_tokens = 0
        event = CompactionEvent(
            stage="tool_clear",
            before_step_index=self.step_index,
            affected_messages=cleared_count,
            chars_saved=chars_saved,
        )
        self._record_compaction(event)
        return event

    def _try_summary_stage(self) -> tuple[CompactionEvent | None, BreakerReason | None]:
        outcome = summarize_older_turns(
            self.messages,
            self._llm,
            keep_recent_turns=self._config.keep_recent_turns,
            model=self._config.compaction_model or self._config.model,
        )
        if outcome is None:
            return None, None
        new_messages, summary_resp, affected_count, chars_saved = outcome
        self.messages = new_messages
        self.last_prompt_tokens = 0
        prompt_tokens = 0
        completion_tokens = 0
        if summary_resp.usage is not None:
            prompt_tokens = summary_resp.usage.prompt_tokens
            completion_tokens = summary_resp.usage.completion_tokens
            self.total_prompt_tokens += prompt_tokens
            self.total_completion_tokens += completion_tokens
            self.total_cached_prompt_tokens += summary_resp.usage.cached_prompt_tokens
        event = CompactionEvent(
            stage="summary",
            before_step_index=self.step_index,
            affected_messages=affected_count,
            chars_saved=chars_saved,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=summary_resp.latency_ms,
        )
        self._record_compaction(event)
        if self._breaker is not None:
            usage_verdict = self._breaker.record_llm_response(summary_resp.usage)
            if usage_verdict.tripped:
                return event, usage_verdict.reason
        return event, None

    def compact_now(self) -> CompactionEvent | None:
        cleared = self._try_clear_stage()
        if cleared is not None:
            return cleared
        event, _ = self._try_summary_stage()
        return event

    def send(self, user_prompt: str) -> AgentRunResult:
        self.messages.append(ChatMessage(role=MessageRole.USER, content=user_prompt))
        prompt_steps = 0
        if self._breaker is not None:
            self._breaker.reset_turn_counters()

        try:
            while True:
                if self._breaker is not None:
                    pre_verdict = self._breaker.check_before_step(prompt_steps)
                    if pre_verdict.tripped:
                        return self._build_result(
                            RunStatus.BREAKER_TRIPPED, pre_verdict.reason, None
                        )
                if (
                    self._config.max_steps is not None
                    and prompt_steps >= self._config.max_steps
                ):
                    return self._build_result(
                        RunStatus.BREAKER_TRIPPED, BreakerReason.MAX_STEPS, None
                    )

                if (
                    self._config.compact_at_tokens is not None
                    and self.last_prompt_tokens >= self._config.compact_at_tokens
                    and self._can_compact()
                ):
                    if self._try_clear_stage() is None:
                        _, tripped_reason = self._try_summary_stage()
                        if tripped_reason is not None:
                            return self._build_result(
                                RunStatus.BREAKER_TRIPPED, tripped_reason, None
                            )

                cleared_this_step = False
                summarized_this_step = False
                while True:
                    try:
                        response = self._llm.complete(
                            messages=self.messages,
                            tools=self._tool_defs,
                            model=self._config.model,
                            temperature=self._config.temperature,
                            max_completion_tokens=self._config.max_completion_tokens,
                            parallel_tool_calls=False,
                        )
                        break
                    except ContextOverflowError:
                        if self._can_compact() and not cleared_this_step:
                            cleared_this_step = True
                            if self._try_clear_stage() is not None:
                                continue
                        if self._can_compact() and not summarized_this_step:
                            summarized_this_step = True
                            event, tripped_reason = self._try_summary_stage()
                            if tripped_reason is not None:
                                return self._build_result(
                                    RunStatus.BREAKER_TRIPPED, tripped_reason, None
                                )
                            if event is not None:
                                continue
                        return self._build_result(
                            RunStatus.BREAKER_TRIPPED,
                            BreakerReason.CONTEXT_OVERFLOW,
                            None,
                        )

                msg_start = len(self.messages)
                if response.usage is not None:
                    self.total_prompt_tokens += response.usage.prompt_tokens
                    self.total_completion_tokens += response.usage.completion_tokens
                    self.total_cached_prompt_tokens += response.usage.cached_prompt_tokens
                    self.last_prompt_tokens = response.usage.prompt_tokens

                if self._breaker is not None:
                    usage_verdict = self._breaker.record_llm_response(response.usage)
                    if usage_verdict.tripped:
                        self._record_turn(
                            LoopTurn(
                                step_index=self.step_index,
                                response=response,
                                tool_calls=list(response.tool_calls),
                                tool_results=[],
                                delta_messages=[],
                            )
                        )
                        return self._build_result(
                            RunStatus.BREAKER_TRIPPED, usage_verdict.reason, None
                        )

                if response.raw_tool_call_errors:
                    self.messages.append(
                        ChatMessage(role=MessageRole.ASSISTANT, content=response.content)
                    )
                    joined_errors = "; ".join(response.raw_tool_call_errors)
                    truncation_note = (
                        " (output truncated at token limit)"
                        if response.finish_reason == "length"
                        else ""
                    )
                    self.messages.append(
                        ChatMessage(
                            role=MessageRole.USER,
                            content=(
                                f"Malformed tool call JSON{truncation_note}: "
                                f"{joined_errors}. Retry with a smaller valid tool call."
                            ),
                        )
                    )
                    self._record_turn(
                        LoopTurn(
                            step_index=self.step_index,
                            response=response,
                            tool_calls=list(response.tool_calls),
                            tool_results=[],
                            delta_messages=self.messages[msg_start:],
                        )
                    )
                elif not response.tool_calls:
                    self.messages.append(
                        ChatMessage(role=MessageRole.ASSISTANT, content=response.content)
                    )
                    self._record_turn(
                        LoopTurn(
                            step_index=self.step_index,
                            response=response,
                            tool_calls=[],
                            tool_results=[],
                            delta_messages=self.messages[msg_start:],
                        )
                    )
                    self.step_index += 1
                    return self._build_result(
                        RunStatus.COMPLETED, None, response.content or ""
                    )
                else:
                    first_call = response.tool_calls[0]
                    allowed = True
                    denial_reason = ""
                    if self._policy is not None:
                        allowed, denial_reason = self._policy.authorize(
                            first_call,
                            self._approve_tool,
                        )
                    if not allowed:
                        first_result = ToolResult(
                            tool_call_id=first_call.id,
                            tool_name=first_call.name,
                            output=denial_reason,
                            is_error=True,
                            error_type="policy_denied",
                        )
                    else:
                        first_result = self._registry.execute(first_call, self._sandbox)
                        if self._post_tool_hook is not None:
                            first_result = self._post_tool_hook(
                                first_call, first_result, self._sandbox
                            )
                    if len(first_result.output) > self._config.max_tool_output_chars:
                        limit = self._config.max_tool_output_chars
                        omitted = len(first_result.output) - limit
                        truncated_output = (
                            f"{first_result.output[:limit]}\n[truncated {omitted} chars]"
                        )
                        first_result = first_result.model_copy(
                            update={"output": truncated_output}
                        )

                    turn_results: list[ToolResult] = [first_result]
                    for extra_call in response.tool_calls[1:]:
                        turn_results.append(
                            ToolResult(
                                tool_call_id=extra_call.id,
                                tool_name=extra_call.name,
                                output=(
                                    "Not executed: only one tool call per turn is allowed."
                                ),
                                is_error=True,
                                error_type="skipped_parallel_call",
                            )
                        )

                    self.messages.append(
                        ChatMessage(
                            role=MessageRole.ASSISTANT,
                            content=response.content,
                            tool_calls=list(response.tool_calls),
                        )
                    )
                    for result in turn_results:
                        self.messages.append(
                            ChatMessage(
                                role=MessageRole.TOOL,
                                content=result.output,
                                tool_call_id=result.tool_call_id,
                                name=result.tool_name,
                            )
                        )
                    self._record_turn(
                        LoopTurn(
                            step_index=self.step_index,
                            response=response,
                            tool_calls=list(response.tool_calls),
                            tool_results=turn_results,
                            delta_messages=self.messages[msg_start:],
                        )
                    )
                    if self._breaker is not None:
                        tool_verdict = self._breaker.record_tool_result(first_result)
                        if tool_verdict.tripped:
                            self.step_index += 1
                            return self._build_result(
                                RunStatus.BREAKER_TRIPPED,
                                tool_verdict.reason,
                                None,
                            )

                self.step_index += 1
                prompt_steps += 1
        except KeyboardInterrupt:
            if self.messages and self.messages[-1].role == MessageRole.USER:
                self.messages.append(
                    ChatMessage(
                        role=MessageRole.ASSISTANT,
                        content="[interrupted by user]",
                    )
                )
            raise


class AgentLoop:
    def __init__(
        self,
        *,
        llm: LLMClient,
        sandbox: SandboxProtocol,
        registry: ToolRegistry | None = None,
        config: AgentLoopConfig | None = None,
        post_tool_hook: PostToolHook | None = None,
        breaker: CircuitBreaker | None = None,
        on_turn: OnTurnCallback | None = None,
        on_compaction: OnCompactionCallback | None = None,
        policy: ToolPolicy | None = None,
        approve_tool: ApprovalFn | None = None,
    ) -> None:
        self._llm = llm
        self._sandbox = sandbox
        self._registry = registry
        self._config = config if config is not None else AgentLoopConfig()
        self._post_tool_hook = post_tool_hook
        self._breaker = breaker
        self._on_turn = on_turn
        self._on_compaction = on_compaction
        self._policy = policy
        self._approve_tool = approve_tool

    def start_session(self, *, system_prompt: str) -> AgentSession:
        registry = (
            self._registry if self._registry is not None else build_default_registry()
        )
        return AgentSession(
            system_prompt=system_prompt,
            llm=self._llm,
            sandbox=self._sandbox,
            registry=registry,
            config=self._config,
            post_tool_hook=self._post_tool_hook,
            breaker=self._breaker,
            on_turn=self._on_turn,
            on_compaction=self._on_compaction,
            policy=self._policy,
            approve_tool=self._approve_tool,
        )

    def run(self, *, system_prompt: str, user_prompt: str) -> AgentRunResult:
        return self.start_session(system_prompt=system_prompt).send(user_prompt)

