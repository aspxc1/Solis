# Coding Agent Runtime & Eval Harness

A sandboxed coding agent runtime, deterministic time-travel replay debugger, and automated `pass@k` evaluation harness built from scratch in Python 3.12+ and Docker.

## Architecture Overview

- `src/agent_harness/types.py`: Pydantic v2 schemas for agent runs, steps, tool calls, circuit-breaker verdicts, snapshots, and evaluation telemetry.
- `src/agent_harness/llm.py`: Thin OpenAI-compatible wire client, scripted mock client for deterministic tests, and SHA-256 disk response cache.
- `src/agent_harness/runtime/`: Hardened Docker container sandbox, deterministic tar/SHA-256 snapshotting, circuit breakers, SQLite WAL trace store, tool-calling agent loop, and time-travel replay/fork engine.
- `src/agent_harness/evals/`: Unbiased `pass@k` estimator, hidden holdout grader, concurrent sweep runner, and A/B regression comparator.
- `benchmarks/tasks/`: 12 self-contained Python debugging tasks with buggy starter code, visible public tests, and hidden holdout tests.
- `docker/sandbox.Dockerfile`: Minimal offline Python + `pytest` container image (`agent-harness-sandbox:latest`).

## Local Development

```bash
uv sync
uv run pytest
uv run ruff check .
uv run mypy src
```

## Sandbox Image Setup

Build the minimal offline sandbox image once Docker Desktop is running:

```bash
docker build -f docker/sandbox.Dockerfile -t agent-harness-sandbox:latest .
docker run --rm --network none agent-harness-sandbox:latest python -m pytest --version
```
