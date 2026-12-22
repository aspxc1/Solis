# Coding Agent Runtime & Eval Harness

A hardened Docker coding-agent runtime, provider-hardened OpenAI-compatible client, circuit breakers, SQLite WAL trace store, and CLI (`harness`) built in Python 3.12+ and Docker.

## Repository Overview

- `src/agent_harness/types.py`: Strict Pydantic v2 schemas for runs, steps, messages, tool calls/results, exec results, snapshots, and breaker verdicts.
- `src/agent_harness/llm.py`: OpenAI-compatible wire client with explicit retry ownership (`max_retries=0` on SDK), equal-jitter backoff + `Retry-After` handling, monotonic request deadlines, typed errors, `cached_prompt_tokens` parsing, and `ScriptedMockLLMClient` for tests.
- `src/agent_harness/cli.py`: `harness` CLI (`run`, `list`, `show [--diff]`, `prune`) with validated host sync, built-in post-edit syntax checks (`--no-check` to disable), binary-safe/cache-filtered unified diffs, and harness-root `.env` auto-loading.
- `src/agent_harness/runtime/`:
  - `paths.py`: Workspace path normalization, symlink/leading-dash rejection, and streaming tar/gzip validation.
  - `sandbox.py`: Hardened `DockerSandbox` (`network_mode="none"`, `read_only=True` rootfs, per-run labeled named volume, UID `1000`, `tmpfs /tmp` `noexec,nosuid`, streamed bounded output, two-tier timeouts, cgroups v2 OOM detection, orphan pruning) and `InMemoryFakeSandbox`.
  - `agent_loop.py`: Declarative 5-tool `ToolRegistry` (`read_file`, `write_file`, `list_files`, `run_command`, `finish`), single-tool-per-turn `AgentLoop` with live `on_turn` persistence, and suffix-based `make_post_edit_check_hook`.
  - `breakers.py`: `CircuitBreaker` enforcing opt-in step/token/wall-clock caps and consecutive tool-error limits.
  - `trace_store.py`: Thread-local SQLite WAL store (`BEGIN IMMEDIATE` write transactions, foreign keys, schema versioning) persisting `runs`, `steps`, and append-only `messages`.
- `docker/sandbox.Dockerfile`: Minimal pinned offline Python 3.12 + `pytest` container image (`agent-harness-sandbox:latest`).
- `.github/workflows/ci.yml`: GitHub Actions CI running `ruff`, `mypy`, unit tests, and Docker integration tests.

## Setup

```bash
uv sync
docker build -f docker/sandbox.Dockerfile -t agent-harness-sandbox:latest .
docker run --rm --network none agent-harness-sandbox:latest python -m pytest --version
```

Copy `.env.example` to `.env` (gitignored) and configure `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `AGENT_HARNESS_MODEL`. Explicitly exported shell environment variables take precedence over `.env`.

## CLI Usage

```bash
harness run "Fix the bug in app.py and verify with pytest." -w /path/to/repo --max-steps 10
harness run "Inspect and propose a patch." --patch-only
harness list
harness show <run_id> --diff
harness prune
```

`harness` stores traces in `<repo-root>/.runtime_data/traces.db` by default (override with `--db`). Completed runs sync validated non-cache edits back to the host workspace unless `--patch-only` is set; incomplete runs prompt `[y/N]` interactively (defaulting to skip when non-interactive).

## Development Checks

```bash
uv run ruff check src tests
uv run mypy src
uv run pytest -q tests -m "not docker"
uv run pytest -v tests/test_sandbox.py -m docker
```
