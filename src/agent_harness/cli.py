from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TextIO

from docker.errors import DockerException

from agent_harness.llm import LLMClient, OpenAICompatibleClient
from agent_harness.runtime.agent_loop import (
    AgentLoop,
    AgentLoopConfig,
    LoopTurn,
    make_post_edit_check_hook,
)
from agent_harness.runtime.breakers import CircuitBreaker
from agent_harness.runtime.paths import UnsafePathError, normalize_workspace_path
from agent_harness.runtime.sandbox import DockerSandbox, SandboxProtocol, prune_orphans
from agent_harness.runtime.trace_store import TraceStore
from agent_harness.types import (
    BreakerConfig,
    ChatMessage,
    MessageRole,
    RunRecord,
    RunStatus,
    StepRecord,
)

_HARNESS_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = _HARNESS_ROOT / ".runtime_data" / "traces.db"
DEFAULT_ENV_FILE = _HARNESS_ROOT / ".env"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_MODEL_ENV = "AGENT_HARNESS_MODEL"
DEFAULT_BASE_URL_ENV = "OPENAI_BASE_URL"
DEFAULT_SYSTEM_PROMPT = (
    "You are a coding agent working inside an isolated sandbox workspace. "
    "Inspect files, make targeted edits, verify your changes with run_command, "
    "and call finish when the task is complete."
)
DEFAULT_POST_EDIT_CHECKS: dict[str, list[str]] = {
    ".py": [
        "python",
        "-c",
        (
            "import py_compile, sys; "
            "py_compile.compile(sys.argv[1], cfile='/tmp/_py_compile.pyc', doraise=True)"
        ),
        "{path}",
    ],
    ".json": ["python", "-m", "json.tool", "{path}", "/dev/null"],
}
FORBIDDEN_SYNC_DIRS: frozenset[str] = frozenset({".git", ".vscode", ".idea"})
CACHE_SKIP_DIRS: frozenset[str] = frozenset(
    {".venv", "__pycache__", "node_modules", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
)
SEED_SKIP_DIRS: frozenset[str] = FORBIDDEN_SYNC_DIRS | CACHE_SKIP_DIRS

ConfirmSyncFn = Callable[[str], bool]

_PREVIEW_MAX_CHARS = 160


@dataclass(frozen=True)
class SyncSummary:
    added: list[str]
    modified: list[str]
    deleted: list[str]

    @property
    def changed_count(self) -> int:
        return len(self.added) + len(self.modified) + len(self.deleted)


def is_env_filename(name: str) -> bool:
    return name == ".env" or name.startswith(".env.")


def _is_binary(data: bytes | None) -> bool:
    if data is None:
        return False
    if b"\x00" in data:
        return True
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def _filter_cache_files(files: dict[str, bytes]) -> dict[str, bytes]:
    filtered: dict[str, bytes] = {}
    for path, data in files.items():
        if any(part in CACHE_SKIP_DIRS for part in PurePosixPath(path).parts[:-1]):
            continue
        filtered[path] = data
    return filtered


def build_unified_diff(before: dict[str, bytes], after: dict[str, bytes]) -> str:
    diff_chunks: list[str] = []
    for path in sorted(set(before) | set(after)):
        old_bytes = before.get(path)
        new_bytes = after.get(path)
        if old_bytes == new_bytes:
            continue
        if _is_binary(old_bytes) or _is_binary(new_bytes):
            diff_chunks.append(f"Binary files a/{path} and b/{path} differ\n")
            continue
        old_lines = old_bytes.decode("utf-8").splitlines(keepends=True) if old_bytes else []
        new_lines = new_bytes.decode("utf-8").splitlines(keepends=True) if new_bytes else []
        chunks = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
            )
        )
        if chunks:
            diff_chunks.extend(chunks)
            if not chunks[-1].endswith("\n"):
                diff_chunks.append("\n")
    return "".join(diff_chunks)


def load_dotenv(env_path: Path) -> None:
    if not env_path.exists() or env_path.is_symlink() or not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped.removeprefix("export ").strip()
        if "=" not in stripped:
            continue
        raw_key, raw_val = stripped.split("=", 1)
        key = raw_key.strip()
        if not key:
            continue
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        os.environ.setdefault(key, val)


def default_confirm_sync(prompt: str) -> bool:
    if not sys.stdin.isatty():
        return False
    try:
        answer = input(prompt)
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in {"y", "yes"}


def _require_workspace_dir(root: Path) -> None:
    if root.is_symlink():
        raise UnsafePathError(f"Workspace root must not be a symlink: {root}")
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Workspace directory not found: {root}")


def collect_workspace_files(root: Path) -> dict[str, bytes]:
    _require_workspace_dir(root)
    files: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current_dir = Path(dirpath)
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            if dirname in SEED_SKIP_DIRS or dirname.startswith("-"):
                continue
            if (current_dir / dirname).is_symlink():
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            if is_env_filename(filename) or filename.startswith("-"):
                continue
            full_path = current_dir / filename
            if full_path.is_symlink() or not full_path.is_file():
                continue
            rel_path = normalize_workspace_path(full_path.relative_to(root).as_posix())
            files[rel_path] = full_path.read_bytes()
    return files


def _validate_sync_target(root: Path, raw_path: str) -> tuple[str, Path]:
    norm = normalize_workspace_path(raw_path)
    parts = PurePosixPath(norm).parts
    for part in parts:
        if part in FORBIDDEN_SYNC_DIRS or is_env_filename(part):
            raise UnsafePathError(f"Refusing to sync protected path: {raw_path!r}")

    current = root
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise UnsafePathError(f"Refusing to traverse or overwrite symlink: {norm!r}")
    return norm, current


def sync_workspace_files(
    root: Path,
    before: dict[str, bytes],
    after: dict[str, bytes],
) -> SyncSummary:
    _require_workspace_dir(root)
    to_write: list[tuple[str, Path, bytes, bool]] = []
    to_delete: list[tuple[str, Path]] = []

    for raw_path in sorted(set(before) | set(after)):
        if before.get(raw_path) == after.get(raw_path):
            continue
        norm, target = _validate_sync_target(root, raw_path)
        if raw_path not in after:
            to_delete.append((norm, target))
            continue
        if target.exists() and target.is_dir():
            raise UnsafePathError(f"Cannot overwrite directory with file: {norm!r}")
        parent_cur = root
        for parent_part in PurePosixPath(norm).parts[:-1]:
            parent_cur = parent_cur / parent_part
            if parent_cur.exists() and not parent_cur.is_dir():
                raise UnsafePathError(f"Parent path is not a directory: {norm!r}")
        to_write.append((norm, target, after[raw_path], raw_path not in before))

    added: list[str] = []
    modified: list[str] = []
    deleted: list[str] = []

    for norm, target, data, is_added in to_write:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if is_added:
            added.append(norm)
        else:
            modified.append(norm)

    for norm, target in to_delete:
        if target.exists() and target.is_file() and not target.is_symlink():
            target.unlink()
        deleted.append(norm)

    return SyncSummary(added=added, modified=modified, deleted=deleted)


def _cmd_run(
    args: argparse.Namespace,
    *,
    out: TextIO,
    err: TextIO,
    llm_client: LLMClient | None = None,
    sandbox: SandboxProtocol | None = None,
    confirm_sync: ConfirmSyncFn = default_confirm_sync,
    env_file: Path | None = None,
) -> int:
    if env_file is not None:
        load_dotenv(env_file)
    model: str | None = args.model or os.environ.get(DEFAULT_MODEL_ENV)
    if not model:
        err.write(f"Model is required (pass -m/--model or set ${DEFAULT_MODEL_ENV}).\n")
        return 1

    active_llm: LLMClient
    if llm_client is not None:
        active_llm = llm_client
    else:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            err.write(f"Missing API key in environment variable {args.api_key_env}.\n")
            return 1
        base_url = args.base_url or os.environ.get(DEFAULT_BASE_URL_ENV)
        active_llm = OpenAICompatibleClient(model=model, api_key=api_key, base_url=base_url)

    try:
        before_files = collect_workspace_files(args.workspace)
    except (FileNotFoundError, UnsafePathError) as exc:
        err.write(f"{exc}\n")
        return 1

    post_tool_hook = (
        None if args.no_check else make_post_edit_check_hook(DEFAULT_POST_EDIT_CHECKS)
    )
    breaker = CircuitBreaker(
        BreakerConfig(
            max_steps=args.max_steps,
            max_tokens=args.max_tokens,
            max_wall_time_s=args.max_wall_time_s,
            max_consecutive_tool_errors=args.max_tool_errors,
        )
    )
    run_id = uuid.uuid4().hex[:12]
    active_sandbox: SandboxProtocol = (
        sandbox if sandbox is not None else DockerSandbox(run_id=run_id)
    )
    system_prompt = DEFAULT_SYSTEM_PROMPT
    initial_messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=system_prompt),
        ChatMessage(role=MessageRole.USER, content=args.prompt),
    ]

    with TraceStore(args.db) as store:
        try:
            with active_sandbox:
                active_sandbox.seed_files(before_files)
                store.create_run(
                    RunRecord(
                        run_id=run_id,
                        model=model,
                        image_id=active_sandbox.image_id,
                        system_prompt=system_prompt,
                        started_at=datetime.now(UTC),
                    ),
                    initial_messages=initial_messages,
                )

                def on_turn(turn: LoopTurn) -> None:
                    usage = turn.response.usage
                    error_text = (
                        "; ".join(turn.response.raw_tool_call_errors)
                        if turn.response.raw_tool_call_errors
                        else None
                    )
                    store.append_step(
                        StepRecord(
                            run_id=run_id,
                            step_index=turn.step_index,
                            messages=turn.delta_messages,
                            tool_calls=turn.tool_calls,
                            tool_results=turn.tool_results,
                            prompt_tokens=usage.prompt_tokens if usage is not None else 0,
                            completion_tokens=usage.completion_tokens if usage is not None else 0,
                            latency_ms=turn.response.latency_ms,
                            error_text=error_text,
                        )
                    )

                loop = AgentLoop(
                    llm=active_llm,
                    sandbox=active_sandbox,
                    config=AgentLoopConfig(model=model),
                    post_tool_hook=post_tool_hook,
                    breaker=breaker,
                    on_turn=on_turn,
                )

                try:
                    result = loop.run(system_prompt=system_prompt, user_prompt=args.prompt)
                    after_files = _filter_cache_files(active_sandbox.export_files())
                    final_diff = build_unified_diff(before_files, after_files)
                    store.finish_run(
                        run_id,
                        status=result.status,
                        breaker_reason=result.breaker_reason,
                        final_diff=final_diff,
                    )
                except Exception as exc:
                    best_effort_diff = ""
                    try:
                        best_effort_diff = build_unified_diff(
                            before_files,
                            _filter_cache_files(active_sandbox.export_files()),
                        )
                    except Exception:
                        best_effort_diff = ""
                    store.finish_run(
                        run_id,
                        status=RunStatus.FAILED,
                        final_diff=best_effort_diff,
                    )
                    err.write(f"Run {run_id} failed: {exc}\n")
                    return 1
        except DockerException as exc:
            err.write(
                f"Docker daemon is not reachable — is Docker Desktop running? ({exc})\n"
            )
            return 1

    changed_paths = [
        path
        for path in sorted(set(before_files) | set(after_files))
        if before_files.get(path) != after_files.get(path)
    ]
    sync_summary: SyncSummary | None = None
    if changed_paths and not args.patch_only:
        should_sync = result.status == RunStatus.COMPLETED
        if not should_sync:
            reason_str = (
                result.breaker_reason.value
                if result.breaker_reason is not None
                else result.status.value
            )
            prompt_msg = (
                f"Run {run_id} stopped early ({reason_str}). "
                f"{len(changed_paths)} file(s) changed. Sync partial edits to host? [y/N]: "
            )
            should_sync = confirm_sync(prompt_msg)
            if not should_sync:
                out.write(
                    f"Skipped host sync; run 'harness show {run_id} --diff' "
                    "to inspect partial edits.\n"
                )
        if should_sync:
            try:
                sync_summary = sync_workspace_files(args.workspace, before_files, after_files)
            except UnsafePathError as exc:
                err.write(
                    f"Host sync blocked: {exc}. "
                    f"Run 'harness show {run_id} --diff' to inspect changes.\n"
                )
                return 1

    total_tokens = result.total_prompt_tokens + result.total_completion_tokens
    out.write(f"Run: {run_id}\n")
    out.write(f"Status: {result.status.value}\n")
    if result.breaker_reason is not None:
        out.write(f"Breaker: {result.breaker_reason.value}\n")
    out.write(f"Steps: {len(result.turns)}\n")
    out.write(f"Tokens: {total_tokens}\n")
    if result.final_summary is not None:
        out.write(f"Summary: {result.final_summary}\n")
    if sync_summary is not None:
        out.write(
            f"Synced: +{len(sync_summary.added)} "
            f"~{len(sync_summary.modified)} -{len(sync_summary.deleted)}\n"
        )
    elif changed_paths and args.patch_only:
        out.write(f"Patch only: run 'harness show {run_id} --diff' to view changes.\n")

    return 0 if result.status == RunStatus.COMPLETED else 1


def _format_preview(text: str) -> str:
    single_line = " ".join(text.split())
    if len(single_line) <= _PREVIEW_MAX_CHARS:
        return single_line
    return f"{single_line[:_PREVIEW_MAX_CHARS]}..."


def _cmd_list(args: argparse.Namespace, *, out: TextIO) -> int:
    with TraceStore(args.db) as store:
        runs = store.list_runs(limit=args.limit)

    if not runs:
        out.write("No runs found.\n")
        return 0

    header = (
        f"{'RUN_ID':<20} {'STATUS':<16} {'BREAKER':<24} "
        f"{'MODEL':<24} {'TOKENS':>8}  STARTED_AT\n"
    )
    out.write(header)
    for run in runs:
        breaker = run.breaker_reason.value if run.breaker_reason is not None else "-"
        out.write(
            f"{run.run_id:<20} {run.status.value:<16} {breaker:<24} "
            f"{run.model:<24} {run.total_tokens:>8}  {run.started_at.isoformat()}\n"
        )
    return 0


def _cmd_show(args: argparse.Namespace, *, out: TextIO, err: TextIO) -> int:
    with TraceStore(args.db) as store:
        run = store.get_run(args.run_id)
        if run is None:
            err.write(f"Run not found: {args.run_id}\n")
            return 1
        steps = store.get_steps(args.run_id)

    out.write(f"Run: {run.run_id}\n")
    out.write(f"Status: {run.status.value}\n")
    if run.breaker_reason is not None:
        out.write(f"Breaker: {run.breaker_reason.value}\n")
    out.write(f"Model: {run.model}\n")
    out.write(f"Tokens: {run.total_tokens}\n")
    out.write(f"Started: {run.started_at.isoformat()}\n")
    if run.finished_at is not None:
        out.write(f"Finished: {run.finished_at.isoformat()}\n")

    if not steps:
        out.write("Steps: (none)\n")
    else:
        out.write(f"Steps ({len(steps)}):\n")
        for step in steps:
            out.write(
                f"  [{step.step_index}] tokens={step.prompt_tokens}+{step.completion_tokens} "
                f"latency={step.latency_ms:.1f}ms\n"
            )
            for call in step.tool_calls:
                args_json = json.dumps(call.arguments, sort_keys=True)
                out.write(f"    call: {call.name}({args_json})\n")
            for result in step.tool_results:
                tag = "[ERR]" if result.is_error else "[OK]"
                preview = _format_preview(result.output)
                out.write(f"    result {tag} {result.tool_name}: {preview}\n")
            if step.error_text is not None:
                out.write(f"    error: {step.error_text}\n")

    if args.diff:
        if run.final_diff:
            out.write("\nDiff:\n")
            out.write(run.final_diff)
            if not run.final_diff.endswith("\n"):
                out.write("\n")
        else:
            out.write("\nDiff: (empty)\n")
    return 0


def _cmd_prune(args: argparse.Namespace, *, out: TextIO, err: TextIO) -> int:
    try:
        containers, volumes = prune_orphans(run_id=args.run_id)
    except DockerException as exc:
        err.write(f"Docker daemon is not reachable — is Docker Desktop running? ({exc})\n")
        return 1
    out.write(f"Removed {containers} container(s) and {volumes} volume(s).\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness",
        description="Coding Agent Runtime & Eval Harness",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the coding agent against a workspace.")
    run_parser.add_argument("prompt", type=str, help="Task prompt for the agent.")
    run_parser.add_argument(
        "-w",
        "--workspace",
        type=Path,
        default=Path("."),
        help="Host workspace directory to seed into the sandbox.",
    )
    run_parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=None,
        help=f"Model identifier (defaults to ${DEFAULT_MODEL_ENV}).",
    )
    run_parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help=f"OpenAI-compatible base URL (defaults to ${DEFAULT_BASE_URL_ENV}).",
    )
    run_parser.add_argument(
        "--api-key-env",
        type=str,
        default=DEFAULT_API_KEY_ENV,
        help="Environment variable name holding the API key.",
    )
    run_parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Path to SQLite trace store.",
    )
    run_parser.add_argument("--max-steps", type=int, default=None)
    run_parser.add_argument("--max-tokens", type=int, default=None)
    run_parser.add_argument("--max-wall-time-s", type=float, default=None)
    run_parser.add_argument("--max-tool-errors", type=int, default=4)
    run_parser.add_argument(
        "--no-check",
        action="store_true",
        help="Disable built-in post-edit syntax checks.",
    )
    run_parser.add_argument(
        "--patch-only",
        action="store_true",
        help="Save final diff without syncing edits back to the host workspace.",
    )

    list_parser = subparsers.add_parser("list", help="List recent runs.")
    list_parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    list_parser.add_argument("--limit", type=int, default=20)

    show_parser = subparsers.add_parser("show", help="Show details for a single run.")
    show_parser.add_argument("run_id", type=str)
    show_parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    show_parser.add_argument(
        "--diff",
        action="store_true",
        help="Include the final unified diff.",
    )

    prune_parser = subparsers.add_parser(
        "prune",
        help="Remove orphaned managed sandbox containers and volumes.",
    )
    prune_parser.add_argument("--run-id", type=str, default=None)

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    stdout = out if out is not None else sys.stdout
    stderr = err if err is not None else sys.stderr
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    if args.command == "run":
        return _cmd_run(args, out=stdout, err=stderr, env_file=DEFAULT_ENV_FILE)
    if args.command == "list":
        return _cmd_list(args, out=stdout)
    if args.command == "show":
        return _cmd_show(args, out=stdout, err=stderr)
    if args.command == "prune":
        return _cmd_prune(args, out=stdout, err=stderr)
    raise ValueError(f"Unknown command: {args.command!r}")
