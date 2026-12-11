# Progress Checkpoints

Each milestone/sub-step appends a 6-line checkpoint block recording verified evidence and unverified behavior.

```text
milestone: Milestone 1 — Setup, Spec Archival & Repo Inspection (Amendment Adopted)
files I changed: none
files you changed: docs/handoff-original.md, docs/handoff-amendment.md, docs/DECISIONS.md, docs/PROGRESS.md
verification commands and results: .venv\Scripts\pytest.exe -q tests\test_types.py tests\test_llm.py -> passed (16 passed in 7.71s); .venv\Scripts\ruff.exe check src tests -> passed (All checks passed!); .venv\Scripts\mypy.exe --config-file pyproject.toml src -> passed (Success: no issues found in 6 source files); .venv\Scripts\python.exe -c "import docker; c = docker.from_env(); print('ping:', c.ping())" -> failed (DockerException: CreateFile The system cannot find the file specified)
unverified behavior: tests/test_benchmarks_valid.py (not run in this session); Docker image build, Docker file-transfer probe, and all Docker sandbox tests (not run because a prerequisite is missing: Docker CLI/daemon unavailable)
my next action: Provide the promised behavior and smallest failing input for the first bug (or pick an existing task / one of the two offered ideas) so we can write the task statement and first regression assertion, and ensure Docker Desktop is available when we reach the Milestone 1 Docker probe.
```

```text
milestone: Milestone 1, Step 1.1 — Architecture Plan & Threat Model
files I changed: none
files you changed: docs/ARCHITECTURE_PLAN.md, docs/THREAT_MODEL.md, docs/DECISIONS.md, docs/PROGRESS.md, README.md, .gitignore
verification commands and results: .venv\Scripts\pytest.exe -q tests\test_types.py tests\test_llm.py -> passed (16 passed in 3.02s); .venv\Scripts\ruff.exe check src tests -> passed (All checks passed!); .venv\Scripts\mypy.exe --config-file pyproject.toml src -> passed (Success: no issues found in 6 source files)
unverified behavior: tests/test_benchmarks_valid.py (not run in this session); Docker image build, Docker file-transfer probe, and all Docker sandbox tests (not run because a prerequisite is missing: Docker CLI/daemon unavailable)
my next action: Review docs/THREAT_MODEL.md, answer the quick Step 1.1 threat-model check, and choose/define the first bug for Step 1.2.
```

```text
milestone: Milestone 1 — Scope Pivot to Path A (v1 Coding Agent Runtime First, v2.0 Eval Lab)
files I changed: none
files you changed: docs/ARCHITECTURE_PLAN.md, docs/DECISIONS.md, docs/THREAT_MODEL.md, docs/PROGRESS.md, README.md
verification commands and results: docs-only update; existing tests/linters not re-run in this turn
unverified behavior: tests/test_benchmarks_valid.py (not run in this session); Docker image build, file-transfer probe, and Docker sandbox tests (not run because a prerequisite is missing: Docker CLI/daemon unavailable)
my next action: Begin Milestone 1, Step 1.2 (pure path & archive safety validators in runtime/paths.py) whenever ready after Python prep.
```

```text
milestone: Milestone 1, Step 1.2 (Scaffold) — Path & Archive Validator Stubs, Failing Tests & Repo Relocation
files I changed: none (authored test_file_jump & test_cleanup_path invariants in chat)
files you changed: docs/DECISIONS.md, docs/PROGRESS.md, src/agent_harness/runtime/paths.py, tests/test_paths.py
verification commands and results: .venv\Scripts\pytest.exe -q tests\test_types.py tests\test_llm.py -> passed (16 passed); .venv\Scripts\pytest.exe -q tests\test_paths.py -> failed as intended (46 failed, 0 passed, all NotImplementedError); .venv\Scripts\ruff.exe check src tests -> passed (All checks passed!); .venv\Scripts\mypy.exe --config-file pyproject.toml src -> passed (Success: no issues found in 7 source files)
unverified behavior: tests/test_benchmarks_valid.py (not run in this session); Docker image build, file-transfer probe, and Docker sandbox tests (not run because a prerequisite is missing: Docker CLI/daemon unavailable)
my next action: Open C:\Users\asere\Projects\agent-harness as your active workspace, implement normalize_workspace_path and validate_tar_archive in src/agent_harness/runtime/paths.py, and reply with "review".
```

```text
milestone: Milestone 1, Step 1.2 — Pure Path & Archive Safety Validators Complete
files I changed: src/agent_harness/runtime/paths.py (normalize_workspace_path)
files you changed: src/agent_harness/runtime/paths.py (validate_tar_archive, per request), docs/PROGRESS.md
verification commands and results: .venv\Scripts\pytest.exe -q tests\test_paths.py -> passed (46 passed in 0.10s); .venv\Scripts\pytest.exe -q tests\test_types.py tests\test_llm.py -> passed (16 passed in 1.64s); .venv\Scripts\ruff.exe check src tests -> passed (All checks passed!); .venv\Scripts\mypy.exe --config-file pyproject.toml src -> passed (Success: no issues found in 7 source files)
unverified behavior: tests/test_benchmarks_valid.py (not run in this session); Docker image build, file-transfer probe, and Docker sandbox tests (not run because a prerequisite is missing: Docker CLI/daemon unavailable)
my next action: Inspect git diff src/agent_harness/runtime/paths.py, commit paths.py, and install/start Docker Desktop when ready for Step 1.3 (Dockerfile pinning + Docker file-transfer probe).
```


