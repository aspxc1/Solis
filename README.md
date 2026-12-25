# Coding Agent Harness

A hardened Docker coding-agent runtime, provider-hardened OpenAI-compatible client, interactive multi-turn CLI (`harness`), tool policy gate, host-mediated search and package installs, two-stage context compaction, circuit breakers, and SQLite WAL trace store built in Python 3.12+ and Docker.

## Repository Overview

- `src/agent_harness/types.py`: Strict Pydantic v2 schemas for runs, steps, messages, tool calls/results, exec results, token usage, and breaker verdicts.
- `src/agent_harness/llm.py`: OpenAI-compatible wire client with explicit retry ownership (`max_retries=0` on SDK), equal-jitter backoff + `Retry-After` handling, monotonic request deadlines, typed errors (`ContextOverflowError`, rate limit, auth, etc.), `cached_prompt_tokens` parsing, and `ScriptedMockLLMClient` for tests.
- `src/agent_harness/cli.py`: Interactive `harness` CLI (`run`, `list`, `show`, `prune`) with `.gitignore`-aware workspace seeding, live two-way host sync, built-in post-edit syntax checks (`--no-check` to disable), live step and compaction output (`-v`/`--verbose` for previews), and harness-root `.env` auto-loading.
- `src/agent_harness/runtime/`:
  - `paths.py`: Workspace path normalization, `.git/` and `.env*` write guards, symlink/leading-dash rejection, and streaming tar/gzip validation.
  - `sandbox.py`: `SandboxProtocol`, hardened `DockerSandbox` (`network_mode="none"`, `read_only=True` rootfs, per-run labeled named volume, UID `1000`, `tmpfs /tmp` `noexec,nosuid`, `ripgrep` search, streamed bounded output, two-tier timeouts, cgroups v2 OOM detection, derived ephemeral package images with spawn-first container swaps, and orphan pruning including managed images).
  - `agent_loop.py`: Declarative `ToolRegistry` with 7 built-in tools (`read_file`, `write_file`, `edit_file`, `list_files`, `search_files`, `run_command`, `request_package`) plus optional `web_search` when `TAVILY_API_KEY` is configured; single-tool-per-turn `AgentLoop` and multi-turn `AgentSession` with live `on_turn` / `on_compaction` callbacks, policy hooks, and suffix-based `make_post_edit_check_hook`.
  - `compaction.py`: Two-stage batch context compaction (Stage 1 clears old tool outputs; Stage 2 summarizes older turns into a single handoff message) while preserving raw history in SQLite.
  - `policy.py`: Pluggable `ToolPolicy` (`ALLOW`, `DENY`, `ASK`), interactive CLI approver (`[y/N/a]`, or `[y/N]` for `request_package`), and `DEFAULT_NEVER_SESSION_ALLOW = {"request_package"}`.
  - `web_search.py`: Host-mediated Tavily web search (`httpx`, `Authorization: Bearer`) wrapped in randomized per-call `<untrusted_web_results nonce="...">` delimiters (Spotlighting).
  - `packages.py`: Validation and Dockerfile rendering for host-mediated `pip` (`packaging.requirements.Requirement`, blocking direct URLs and markers) and `apt` (Debian Policy package-name allowlist) installs.
  - `breakers.py`: `CircuitBreaker` enforcing opt-in step/token/wall-clock caps and consecutive tool-error limits, with per-prompt counter resets.
  - `trace_store.py`: Thread-local SQLite WAL store (`BEGIN IMMEDIATE` write transactions, foreign keys, schema versioning) persisting `runs`, `steps`, and append-only `messages`.
- `tests/fakes.py`: `InMemoryFakeSandbox` test double for fast unit tests of loop, compaction, policy, breaker, CLI, and store behavior.
- `docker/sandbox.Dockerfile`: Minimal pinned offline Python 3.12 + `ripgrep` + `pytest` container image (`agent-harness-sandbox:latest`).
- `.github/workflows/ci.yml`: GitHub Actions CI running `ruff`, `mypy`, unit tests, and Docker integration tests.

## Setup

```bash
uv sync
docker build -f docker/sandbox.Dockerfile -t agent-harness-sandbox:latest .
docker run --rm --network none agent-harness-sandbox:latest python -m pytest --version
```

Copy `.env.example` to `.env` (gitignored) and configure `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `AGENT_HARNESS_MODEL`. Set `TAVILY_API_KEY` optionally to enable host-mediated `web_search`. Explicitly exported shell environment variables take precedence over `.env`.

## CLI Usage

```bash
harness run -w /path/to/repo
harness run -w /path/to/repo -m gpt-4o-mini --compact-at-tokens 40000 --ask-search -v
harness list
harness show <run_id>
harness prune
```

`harness run` starts one isolated sandbox for an interactive multi-turn session against `-w/--workspace` (defaults to `.`) and stores traces in `<repo-root>/.runtime_data/traces.db` (override with `--db`). Common flags:

- `-m`, `--model`: Model identifier (falls back to `$AGENT_HARNESS_MODEL`).
- `--max-steps`, `--max-tokens`, `--max-wall-time-s`, `--max-tool-errors`: Circuit breaker limits (`--max-tool-errors` defaults to `4`).
- `--compact-at-tokens`: Proactively run two-stage compaction when prompt tokens reach this threshold (reactive compaction also runs on `ContextOverflowError`).
- `--ask-search`: Require interactive approval before each `web_search` call.
- `--no-check`: Disable built-in post-edit syntax checks (`.py`, `.json`).
- `-v`, `--verbose`: Print token counts, assistant text, and tool output previews live.

Inside a session:

- `/compact`: Trigger context compaction manually.
- `/status`: Show run ID, model, workspace, step/token/compaction counts, and net synced files.
- `/exit` (or `/quit`): Close the session and tear down the sandbox container, volume, and any ephemeral package images.
- `Ctrl+C`: Interrupt the current turn while keeping the session alive.

**Live two-way host sync:** Regular-file changes written by `write_file` or `edit_file` sync back to the host immediately (single-file sync), and changes produced by `run_command` sync after the command finishes (excluding cache directories like `.venv`, `__pycache__`, and `node_modules`). Before each new prompt, edits or deletions made on the host are pulled back into the sandbox. Unsafe paths (`.git/`, `.env*`, symlinks, traversal) are refused and reported to the model.

## Security & Trust Boundaries

- **Isolated execution:** Every container runs with `network_mode="none"`, `read_only=True` rootfs, `init=True`, UID `1000:1000`, `cap_drop=["ALL"]`, `no-new-privileges:true`, `tmpfs /tmp` (`noexec,nosuid`), resource limits, zero host bind mounts, and no Docker socket.
- **Host-only credentials:** API keys (`OPENAI_API_KEY`, `TAVILY_API_KEY`) live only in host environment variables and are never passed into containers, traces, logs, or error messages.
- **Host-mediated `web_search`:** Runs on the host via `httpx` so the container remains offline. Snippets are capped and wrapped in randomized per-call `<untrusted_web_results nonce="...">` delimiters to reduce prompt-injection risk; runs automatically when `TAVILY_API_KEY` is set, or behind `[y/N/a]` approval with `--ask-search`.
- **Host-mediated `request_package`:** Always requires explicit `[y/N]` approval (never session-allowed; automatically denied on non-TTY input). Validates `pip` specifiers with `packaging` (blocking direct URLs and markers) and `apt` names against Debian Policy (`^[a-z0-9][a-z0-9+.-]{1,127}$`). Builds a labeled ephemeral derived image on the host, spawns the new offline container **first** (keeping the old container alive if spawn fails), preserves `/workspace` via the named volume, and deletes all managed containers, volumes, and images on exit or via `harness prune`.

## Development Checks

```bash
uv run ruff check src tests
uv run mypy src
uv run pytest -q tests -m "not docker"
uv run pytest -v tests/test_sandbox.py -m docker
```
