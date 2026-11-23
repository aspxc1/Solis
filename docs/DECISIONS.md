# Design Decisions and Probe Results

## Decisions

### D-001 (2026-11-23) — Vertical-Slice Pivot & Amendment Precedence
- **Decision:** Adopt `docs/handoff-amendment.md` over `docs/handoff-original.md` wherever the two conflict. Switch from horizontal layer-by-layer build to vertical milestones starting with Milestone 1 (one task, one scripted run, one trusted grade in Docker).
- **Existing Scaffold Handling:** Preserve all 3 existing commits (`0e2dc25`, `33f7f1b`, `8d0336b`) without rewriting git history. Leave the 12 existing tasks in `benchmarks/tasks/` untouched for now until we pick the Milestone 1 task or author a new first task together.

### D-002 (2026-11-23) — Test Doubles & Safety Policy
- **Decision:** Do not implement `LocalTempSandbox`; model-written code must never execute directly on the host.
- **Test Doubles Allowed:**
  1. Scripted LLM client (`ScriptedMockLLMClient`).
  2. In-memory fake sandbox (dict of files + scripted exec results) for agent loop logic tests.
  3. Pure functions (no Docker) for path validation, archive validation, and workspace canonicalization.
  4. Real Docker, SQLite, and real files for integration claims.

### D-003 (2026-11-23) — Commit Attribution & Privacy
- **Decision:** Keep the repository private. Assistant commits only files it authored; user commits core runtime/eval implementations so git history preserves authorship. Never force-push or rewrite history.

---

## Probes

### P-001 (2026-11-23) — Host Environment & Docker Daemon Reachability
- **Host OS:** `Windows-11-10.0.26200-SP0` (`AMD64`)
- **Python:** `3.14.7` (`.venv\Scripts\python.exe`)
- **`uv`:** `0.13.9 (6b2d39dcc 2026-11-17 x86_64-pc-windows-msvc)` at `C:\Users\asere\AppData\Local\Python\pythoncore-3.14-64\Scripts\uv.exe` (not on default `PATH`)
- **Docker CLI Probe:**
  - `where.exe docker` -> `INFO: Could not find files for the given pattern(s).`
  - `Test-Path "C:\Program Files\Docker\Docker\resources\bin\docker.exe"` -> `False`
- **Docker Python SDK Probe:**
  - Command: `.venv\Scripts\python.exe -c "import docker; c = docker.from_env(); print('ping:', c.ping())"`
  - Result: Exited `1` with `docker.errors.DockerException: Error while fetching server API version: (2, 'CreateFile', 'The system cannot find the file specified.')` (named pipe unavailable; Docker daemon not running/installed).
- **Status:** Docker file-transfer behavior probe (`read_only=True` + `tmpfs /workspace` vs `get_archive`/`put_archive`) is **not run because a prerequisite is missing** (Docker CLI/daemon unavailable).

---

## Pending Milestone 1 Decisions
1. **Threat model:** Draft the short threat model before writing sandbox code.
2. **First task & manifest:** Author the first task (or pick one existing task) and define the editable-files manifest.
3. **Docker file-transfer mechanism:** Run the real Docker probe (exec tar streaming vs per-run named volume) once a Docker daemon is reachable and choose between the two options.
