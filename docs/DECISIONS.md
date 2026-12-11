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

### D-004 (2026-12-03) — Adopted Takeaways from External Harness Review & v2 Scope
- **Adopted into v1 (low complexity, high payoff):**
  1. Decoupled offline re-grading (`grade` / `regrade` for \$0) and crash-resumable per-attempt sweep persistence.
  2. Deterministic `$0` trajectory checks alongside hidden `pytest` outcomes (`ran_tests_before_finish`, `edited_only_manifest_files`, `recovered_after_tool_error`).
  3. Freezing real Milestone 2 LLM failure traces into permanent `ScriptedMockLLMClient` regression fixtures.
  4. Backend-agnostic `SandboxProtocol` so execution/grading/replay stay decoupled from Docker SDK types.
- **Deferred to v2 (only after Milestone 4 completes):** bounded `search_files` / read-only `ruff`+`mypy` diagnostics, explicit logged context compaction, cloud/microVM sandbox backends (`ModalSandbox`/Firecracker/gVisor), empirically benchmarked multi-agent/persona loops, optional secondary LLM-as-a-Judge, and optional interactive TUI.

### D-005 (2026-12-08) — Refinements from AI Engineer Harness Workshop (Tejas Kumar, IBM)
- **Adopted into v1:**
  1. Declarative `ToolRegistry` (`{name, description, args_model, handler}`) decoupled from `AgentLoop` (Milestone 1 Step 1.6).
  2. Actionable "Agent Experience" recovery hints on truncated outputs and blocked actions (Milestone 1–2).
  3. Optional `cached_prompt_tokens` accounting in `TokenUsage` + keeping system prompt and tool schemas prefix-stable for provider-side prompt caching (Milestone 2).
  4. Lightweight canary pre-flight probe when checking local Ollama effective context limits (Milestone 2).
- **Added to v2 roadmap:**
  1. Pricing-cliff-aware logged compaction triggers in `v2.1`.
  2. Phased clean-context execution (`run_phase` + structured handoff notes) benchmarked against single-loop runs in `v2.3`.
  3. Pluggable tool policy gate (`allow` / `deny` / `askFirst`) for interactive TUI mode in `v2.5`.

### D-006 (2026-12-10) — Toggleable Advisory Post-Edit Diagnostics Hook
- **Decision:** Keep an optional `post_tool_hook` / `stop_hook` seam on `AgentLoop` (`None` by default in Milestone 1), and wire a toggleable **advisory (non-blocking)** post-edit diagnostics hook (`python -m py_compile` + optionally pinned `ruff`) in Milestone 2.
- **Reason:** Gives coding-agent runs immediate syntax/lint feedback without trapping incomplete WIP code, keeps eval runs unmasked by default, and provides a clean A/B independent variable (*baseline loop vs. post-edit diagnostics*) for later evals.

### D-007 (2026-12-10) — Scope Pivot (Path A): v1 Coding Agent Runtime First, v2.0 Eval Lab
- **Decision:** Focus **v1 (Milestones 1–3)** exclusively on the hardened coding agent runtime (`runtime/`), SQLite WAL trace store, snapshots/playback/re-execution/forking, CLI, and local read-only Trace Viewer (`api/`, `web/`). Move the anti-cheat fresh-container Grader and statistical `pass@k` Eval Harness (`evals/`) to **`v2.0`**.
- **Reason:** Avoids juggling two complex systems simultaneously while preserving zero rework via a strict one-way dependency boundary (`evals/` imports `runtime/`, never the reverse). Existing 12 tasks under `benchmarks/tasks/` remain untouched for `v2.0`, using one small fixture to smoke-test Milestone 1.

### D-008 (2026-12-11) — Path & Archive Validator Rules (Step 1.2) and Repo Location
- **Decision:**
  1. Strictly reject any `".."` segment in workspace paths (Option A) rather than lexically collapsing it, since all file tools are root-anchored at `/workspace` and never require parent traversal.
  2. Reject duplicate normalized paths within `.tar` archives and support an optional `strip_prefix` parameter (e.g., `"workspace"` for Docker `get_archive` payloads).
  3. Relocate the local repository from `C:\Users\asere\.gemini\antigravity\scratch\agent-harness` to `C:\Users\asere\Projects\agent-harness` and rebuild `.venv` in place.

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
1. **Threat model:** Drafted in `docs/THREAT_MODEL.md` (Step 1.1; kept current as code evolves).
2. **Docker file-transfer mechanism:** Run the real Docker probe (exec tar streaming vs per-run named volume) in Step 1.3 once Docker Desktop is reachable and choose between the two options.
