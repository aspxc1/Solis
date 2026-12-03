# Coding Agent Runtime & Eval Harness

A hardened Docker coding-agent runtime, SQLite trace store (supporting offline playback, re-execution divergence checks, and execution forking), trusted fresh-container grader, and `pass@1` / oracle `pass@k` evaluation harness built from scratch in Python 3.12+ and Docker.

## Documentation & Specs

- [Architecture & Milestone Plan](docs/ARCHITECTURE_PLAN.md)
- [Threat Model](docs/THREAT_MODEL.md)
- [Design Decisions & Probe Log](docs/DECISIONS.md)
- [Progress Checkpoints](docs/PROGRESS.md)

## Repository Overview

- `src/agent_harness/types.py`: Pydantic v2 schemas for agent runs, steps, tool calls, circuit-breaker verdicts, snapshots, and evaluation telemetry.
- `src/agent_harness/llm.py`: Thin OpenAI-compatible wire client, scripted mock client for deterministic tests, and SHA-256 disk response cache (disabled in measured evaluations).
- `src/agent_harness/runtime/`: Path/archive validators, hardened Docker container sandbox, canonical workspace snapshotting, circuit breakers, SQLite WAL trace store, tool-calling agent loop, and playback/re-execution/forking engine *(built incrementally across Milestones 1–3)*.
- `src/agent_harness/evals/`: Fresh-container trusted grader, deterministic trajectory checks, unbiased `pass@1` / oracle `pass@k` estimator, and noise-floor/A-B sweep runner *(built across Milestones 1–4)*.
- `benchmarks/tasks/`: Self-contained Python debugging tasks with starter code, visible `test_public.py`, and hidden `test_hidden.py` holdouts.
- `docker/sandbox.Dockerfile`: Minimal offline Python + `pytest` container image (`agent-harness-sandbox:latest`).

## Local Development

```bash
uv sync
uv run pytest tests -m "not docker"
uv run ruff check src tests
uv run mypy src
```

## Sandbox Image Setup

Build the minimal offline sandbox image once Docker Desktop is running:

```bash
docker build -f docker/sandbox.Dockerfile -t agent-harness-sandbox:latest .
docker run --rm --network none agent-harness-sandbox:latest python -m pytest --version
```
