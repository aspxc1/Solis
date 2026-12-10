# Coding Agent Runtime & Eval Harness — Architecture & Implementation Plan (v1 + v2)

## Goal Description

Build a **hardened coding agent runtime, trace/replay engine, and statistically rigorous evaluation harness** (`agent_harness`) from first principles in Python 3.12+ and Docker—with **zero agent frameworks** (no LangChain, LangGraph, CrewAI, Pydantic-AI, Opik, or Kitaru).

This unified plan reconciles [handoff-original.md](handoff-original.md) with [handoff-amendment.md](handoff-amendment.md) (where the amendment takes precedence) and folds in **five high-leverage takeaways** from reviewing external coding-agent and evaluation harnesses:

1. **Decoupled Offline Re-Grading & Crash-Resumable Sweeps** — separate execution from grading so saved candidates can be re-graded for \$0 when tests or rubrics evolve, and interrupted sweeps never lose completed attempts.
2. **Deterministic Trajectory Checks Alongside Outcome Grading** — score cheap trace behaviors (`ran_tests_before_finish`, `edited_only_manifest_files`, `recovered_after_tool_error`) at \$0 alongside hidden `pytest` outcomes.
3. **Failure-Trace Regression Fixtures** — freeze real-LLM edge cases encountered in Milestone 2 into permanent `ScriptedMockLLMClient` tests.
4. **Bounded `search_files` Tool for Multi-File Tasks** — keep Milestone 1 minimal, then add bounded repo search once multi-file tasks enter the suite.
5. **Backend-Agnostic `SandboxProtocol`** — decouple the runtime from Docker SDK types so v2 can swap in cloud microVMs (Modal / Firecracker / gVisor) without touching the loop, store, or grader.

---

## System Architecture (v1)

### High-Level Component Diagram

```mermaid
flowchart TD
    Task["Task Bundle (manifest + workspace + hidden)"] --> Loop["Agent Loop (runtime/agent_loop.py)"]
    LLM["LLMClient (ScriptedMock or OpenAICompatible)"] <--> Loop
    Breakers["Circuit Breakers (runtime/breakers.py)"] <--> Loop
    Loop <--> Sandbox["SandboxProtocol (DockerSandbox or InMemoryFakeSandbox)"]
    Sandbox --> Docker["Hardened Docker Container (UID 1000, offline, init=True)"]
    Loop --> Store["Trace & Artifact Store (M1 JSON -> M2/M3 SQLite WAL + Blobs)"]

    Store --> Grader["Trusted Grader (evals/grader.py)"]
    Task --> Grader
    Grader --> GradeContainer["Fresh Grading Container (pristine task + editable files + hidden tests)"]
    Grader --> Store

    Store --> Ops["History Ops (runtime/replay.py): Playback, Re-Execution, Forking"]
    Store --> Harness["Eval Harness (evals/harness.py): pass@1, oracle pass@k, noise floor"]
    Store --> CLI["CLI (cli.py) — Primary Interface"]
    Store --> API["Read-Only FastAPI (127.0.0.1) + React Trace Viewer (M3/M4)"]
```

### Milestone 1 End-to-End Execution & Trusted Grading Flow

```mermaid
sequenceDiagram
    participant CLI as Milestone 1 Runner
    participant Loop as AgentLoop + ScriptedLLM
    participant RunBox as Run DockerSandbox
    participant Disk as Run Record (JSON + Candidate)
    participant Grader as Trusted Grader
    participant GradeBox as Fresh Grading DockerSandbox

    CLI->>RunBox: Boot container (labeled run_id, workspace only)
    CLI->>Loop: Run scripted read -> test -> edit -> test
    Loop->>RunBox: read_file / write_file / run_tests
    RunBox-->>Loop: Bounded output + exit code
    Loop->>Disk: Save JSON run record + candidate files + stop_reason
    Loop->>RunBox: Destroy container (verify 0 labeled orphans)

    CLI->>Grader: Grade saved candidate (decoupled, re-runnable for $0)
    Grader->>GradeBox: Boot fresh container from pristine task
    Grader->>GradeBox: Copy ONLY manifest-declared editable files
    Grader->>GradeBox: Inject grader-owned test_public.py + hidden/test_hidden.py
    Grader->>GradeBox: Run pytest -p no:cacheprovider
    GradeBox-->>Grader: Exact per-test outcomes
    Grader->>Disk: Save GradeResult separately from stop_reason
    Grader->>GradeBox: Destroy grading container
```

---

## Target Repository Layout

```text
agent-harness/
├── docs/
│   ├── handoff-original.md         # Verbatim original spec
│   ├── handoff-amendment.md        # Verbatim amendment (takes precedence)
│   ├── ARCHITECTURE_PLAN.md        # Canonical architecture & milestone plan (v1 + v2)
│   ├── THREAT_MODEL.md             # Security boundary & trust model (kept current)
│   ├── DECISIONS.md                # Design decisions & real behavior probes
│   └── PROGRESS.md                 # 6-line checkpoint log
├── docker/
│   └── sandbox.Dockerfile          # Pinned base digest, pinned pytest, deterministic env vars
├── benchmarks/
│   └── tasks/                      # Existing 12 tasks untouched; active M1 task gets editable manifest
├── src/agent_harness/
│   ├── types.py                    # Strict Pydantic v2 schemas
│   ├── llm.py                      # Thin OpenAI wire client + ScriptedMock (cache off in evals)
│   ├── cli.py                      # Primary CLI (run, grade, regrade, prune, show, replay, eval, export)
│   ├── runtime/
│   │   ├── paths.py                # Pure path/symlink/leading-dash & archive validators
│   │   ├── sandbox.py              # SandboxProtocol, InMemoryFakeSandbox, DockerSandbox
│   │   ├── snapshots.py            # Canonical uncompressed manifest identity vs. uid-1000 restore archive
│   │   ├── agent_loop.py           # Raw single-tool-per-turn loop & bounded tool results
│   │   ├── breakers.py             # Step/wall-clock/output/budget caps + M3 loop/oscillation detectors
│   │   ├── trace_store.py          # SQLite WAL (BEGIN IMMEDIATE, ordered messages, blobs-before-rows)
│   │   └── replay.py               # Playback, Re-Execution (divergence checks), Forking
│   ├── evals/
│   │   ├── grader.py               # Fresh-container trusted grader + offline re-grade
│   │   ├── trajectory.py           # Deterministic $0 behavior checks over saved traces
│   │   └── harness.py              # Validated pass@1 / oracle pass@k, noise floor, thread-pool sweep
│   └── api/
│       └── server.py               # Read-only FastAPI bound to 127.0.0.1 (no wildcard CORS)
├── tests/                          # testpaths = ["tests"] (project tests only; grader runs benchmark tests)
└── web/                            # Minimal read-only trace viewer first -> scorecard & static showcase
```

---

## Core Engineering Constraints (Non-Negotiable Across v1)

### 1. Sandbox Isolation & Reproducibility (`runtime/paths.py`, `runtime/sandbox.py`, `docker/sandbox.Dockerfile`)
- **Zero host code execution:** Never implement `LocalTempSandbox`. Use `InMemoryFakeSandbox` (dict of files + scripted `exec` results) for loop tests, pure functions for path/archive/canonicalization tests, and real Docker for integration claims.
- **Hardening flags:** One container per run with `network_mode="none"`, `init=True` (reaps zombies under `pids_limit`), `user="1000:1000"`, `mem_limit`, `memswap_limit`, `nano_cpus`, `pids_limit`, `cap_drop=["ALL"]`, `security_opt=["no-new-privileges:true"]`, zero bind mounts, no Docker socket, labeled with `agent_harness.run_id=<id>` for startup orphan reaping and `prune`.
- **File transfer (probed before coding):** Probe `read_only=True` + `tmpfs /workspace` with `get_archive`/`put_archive` on live Docker first and record output in [DECISIONS.md](DECISIONS.md) before choosing between:
  - **Option A:** Stream tar through `exec` as UID 1000 (keeps `tmpfs` cap + ownership; requires stdin socket plumbing on Windows named pipes).
  - **Option B:** Per-run labeled named volume at `/workspace` + archive API (simpler transfer; requires ownership fix, explicit volume cleanup, and documented size-cap trade-off).
- **Streamed bounded command output & timeouts:** Use low-level Docker APIs (`exec_create`, `exec_start(stream=True)`, `exec_inspect`) to cap retained `stdout`/`stderr` bytes while streaming, keep draining past the cap, and report truncation. Combine in-container `timeout` with a host-side monotonic deadline that kills the container and marks the sandbox dead; report OOM (`OOMKilled`) separately from exit codes `124`/`137`.
- **Path & archive hygiene:** Refuse symlinks inside `/workspace` and guard against paths starting with `-`. In v1 archives, allow regular files and directories only, rejecting links/special files and bounding member count + expanded byte size.
- **Reproducibility:** Pin base image by `@sha256:` digest and exact `pytest==...` version; set `PYTHONDONTWRITEBYTECODE=1` and `PYTHONHASHSEED=0`; run `pytest -p no:cacheprovider`; record the local Docker image ID with every run.

### 2. Agent Loop, Provider & Circuit Breakers (`llm.py`, `runtime/agent_loop.py`, `runtime/breakers.py`)
- **Declarative tool registry & optional hook seam:** Bundle each tool as `{name, description, args_model (Pydantic v2), handler}` inside a `ToolRegistry` decoupled from `AgentLoop` rather than hardcoding `if/elif` branching inside the loop. Expose optional `post_tool_hook` / `stop_hook` callbacks (defaulting to `None` in M1): in M2+, a toggleable **advisory (non-blocking) post-edit diagnostics hook** (`python -m py_compile`, optionally pinned `ruff`) appends syntax/lint errors directly onto `ToolResult` so the model fixes broken edits immediately—and doubles as a clean A/B variable in M4 evals.
- **Single provider & single tool call per turn:** Request `parallel_tool_calls=False` where supported. If a model still returns multiple tool calls, execute the first and return a `"not executed"` `ToolResult` for every remaining `tool_call_id` so the next request stays protocol-valid.
- **Explicit turn outcomes & actionable Agent Experience (AX):** Define clear state transitions for: text-only turn, explicit finish, invalid Pydantic tool arguments (fed back to model), and output-limit truncation (broken tool-call JSON). Failing test assertions count as a **successful tool call with failing test outcome**, never a tool error. Whenever outputs are truncated or actions are blocked, include a concise actionable recovery hint (e.g., `"[truncated at 16 KB — pass start_line/end_line to read_file]"`).
- **Context, prefix-cache & provider safety:** Bound each tool result size and add an explicit `context_overflow` stop reason (no auto-summarization in v1). Keep system prompts and tool definitions strictly static at the front of `messages` so provider-side prefix caching hits automatically, and parse optional `cached_prompt_tokens` alongside `prompt_tokens` and `completion_tokens`. Add per-request host deadline + small bounded retries (rate limit / 5xx) tracked separately from agent steps; treat token `usage` as optional. If testing local Ollama models, run a short **canary pre-flight probe** to verify the true effective context limit. API keys live strictly in host env vars—never in containers, traces, logs, caches, or exports. Disable `DiskCachedLLMClient` during all measured eval runs.
- **Staged breakers:**
  - *Milestone 2:* step cap, monotonic wall-clock cap (injected clock), max output tokens per request, and budget cap (labeled `"hard"` only when worst-case next call cost is bounded beforehand; record estimated vs. reported usage side-by-side).
  - *Milestone 3:* exact-duplicate call detector (unchanged workspace identity) and A-B-A-B oscillation detector keyed on **normalized failing test IDs** (with a negative test proving legitimate edit-and-retest never false-trips).

### 3. Trace Store, Snapshots & History Operations (`runtime/trace_store.py`, `runtime/snapshots.py`, `runtime/replay.py`)
- **SQLite WAL discipline:** Ordered append-only `messages` table (not quadratic `messages_json` per step), unique `(run_id, step_index)`, explicit `schema_version`, one SQLite connection per thread, short write transactions opened with `BEGIN IMMEDIATE`.
- **Workspace identity vs. restore archive:** Compute workspace identity over a **canonical uncompressed manifest** (sorted path, type, executable bit, content SHA-256)—never hash gzip bytes. Keep a separate restore archive preserving UID 1000 editability, and restore **only into a fresh sandbox**.
- **Blobs before rows:** Atomically publish (temp file + verify + rename) and verify every snapshot blob *before* committing any SQLite row referencing it. Handle non-UTF-8 files and cap unified diff sizes.
- **Three distinct named operations:**
  1. **Playback:** Offline inspection of stored data (executes nothing).
  2. **Re-Execution:** Replays recorded tool calls in a fresh sandbox (zero LLM calls) and flags the first divergence in workspace identity, exit code, or **per-test outcomes** (even when workspace identity matches).
  3. **Forking:** Restores a committed checkpoint (after tool result enters transcript) into a fresh sandbox and samples a new model continuation linked to `(parent_run_id, forked_from_step)`, with explicit breaker-counter & spend accounting rules.

### 4. Trusted Grading & Evaluation Rigor (`evals/grader.py`, `evals/trajectory.py`, `evals/harness.py`)
- **Anti-cheat grading workspace:** Always build from the pristine task, copy **only** files listed as editable in the task manifest, inject grader-owned `test_public.py`, `test_hidden.py`, and pytest config, and verify expected test IDs/outcomes (separating collection errors, timeouts, and infra failures). Document the v1 known limit that candidate code shares the Python interpreter with `pytest`.
- **Offline re-grading:** Store `stop_reason` and `grade` separately; grade the final candidate even if the run hit a cap; allow re-grading saved runs via CLI for \$0.
- **Deterministic trajectory checks (`evals/trajectory.py`):** Record `ran_tests_before_finish`, `edited_only_manifest_files`, and `recovered_after_tool_error` over traces at \$0.
- **Unbiased statistics:** Validate `0 <= c <= n` and `1 <= k <= n` first (explicit regression test for `n=1, c=0, k=2` raising `ValueError`, NOT returning `1.0`). Report **`pass@1 = c/n`** as headline metric, label **`pass@k = 1 - C(n-c, k)/C(n, k)`** explicitly as an oracle upper bound, show per-task `c/n`, define every metric denominator (rendering `0/0` as `undefined`), and run a **noise-floor check** (same config twice) before calling any delta a regression or improvement.
- **Concurrency & budget previews:** Show `tasks × configs × attempts`, estimated cost/runtime, and stopping rule before any sweep. Start sequential, then use a small thread pool with one sandbox and one SQLite connection per worker.

---

## v1 Vertical Milestones

Work strictly **one milestone and one sub-step at a time**, pausing for discussion, user invariant test, implementation, and `"review"` at each step.

### Milestone 1: One Task, One Scripted Run, One Trusted Grade *(No real LLM, no SQLite, no UI)*
1. **Threat model & docs (`docs/THREAT_MODEL.md`, `README.md`, `.gitignore`).**
2. **First task & editable manifest (`benchmarks/tasks/<chosen_task>/`).** User writes task statement + first regression assertion; hidden holdout tests + repeated-run reference flakiness check.
3. **Trusted grader (`src/agent_harness/evals/grader.py`, `tests/test_grader.py`).** Fresh workspace + editable files only + grader-owned tests/config + exact test IDs/outcomes + \$0 offline re-grade.
4. **Docker file-transfer probe & pinned image (`docker/sandbox.Dockerfile`).** Real probe logged in [DECISIONS.md](DECISIONS.md); user picks Option A vs. Option B.
5. **Path validators & minimal `DockerSandbox` (`runtime/paths.py`, `runtime/sandbox.py`, `tests/`).** Pure path/symlink/leading-`-` + archive checks, `InMemoryFakeSandbox`, and labeled `DockerSandbox` with orphan reaping and UID 1000 editability verified.
6. **Scripted run & repeatable acceptance command (`runtime/agent_loop.py`, `cli.py`).** Declarative `ToolRegistry` + optional `post_tool_hook` seam (default `None`) + scripted read → edit → test run saving JSON run record + candidate artifact, verified by one command proving all 6 Milestone 1 checks pass and 0 labeled containers remain.

### Milestone 2: One Real Provider, One Observable Run
- Provider adapter hardening (`llm.py` & `types.py`: host deadline, bounded retries tracked separately, optional `usage` including `cached_prompt_tokens`, static prompt/tool prefix, `parallel_tool_calls=False`, Ollama canary context check if used).
- Toggleable advisory post-edit diagnostics hook (`python -m py_compile`, optionally pinned `ruff`) appending syntax/lint feedback to `ToolResult` without blocking edits.
- Streamed bounded `exec_create`/`exec_start(stream=True)`/`exec_inspect` (with actionable truncation hints) + host deadline kill fallback + distinct OOM reporting (`runtime/sandbox.py`).
- Starting limits (`runtime/breakers.py`: step cap, injected monotonic wall-clock cap, max output tokens, bounded-budget accounting).
- First SQLite WAL trace store (`runtime/trace_store.py`: `BEGIN IMMEDIATE`, 1 connection/thread, ordered append-only `messages`, unique `(run_id, step_index)`, `schema_version`, zero credentials/headers).
- Deterministic trajectory checks (`evals/trajectory.py`) + CLI to run, inspect, re-grade, and freeze real failures into regression fixtures.

### Milestone 3: Playback, Re-Execution, Forking & First Read-Only Viewer
- Canonical uncompressed workspace identity + UID-1000 restore archives + atomic blobs-before-rows + non-UTF-8-safe capped diffs (`runtime/snapshots.py`).
- Separate **Playback**, **Re-Execution** (divergence in workspace, exit code, or per-test outcomes), and **Forking** (`runtime/replay.py`).
- Duplicate-call and normalized-failure-ID oscillation detectors calibrated on Milestone 2 traces (`runtime/breakers.py`).
- Read-only FastAPI bound to `127.0.0.1` (`api/server.py`, no wildcard CORS) + first trace viewer tab (`web/`) after CLI operations pass.

### Milestone 4: Small Measured Comparison, Showcase & Closing Work
- Calibrated task growth toward 12 (piloting on baseline model; discarding all-pass/all-fail tasks).
- Crash-resumable sweep runner (`evals/harness.py`: sequential → bounded thread pool), pre-sweep budget preview, `pass@1` + oracle `pass@k` + noise-floor check + one budget-approved A/B comparison.
- Fork tree, A/B scorecard, and audited static export (`export-demo` checked for zero secrets, hidden tests, reference solutions, or private source).
- Closing work: finalize `README.md` threat model, run final mock interview, and draft resume bullets using only measured numbers and sample sizes.

---

## v2 Roadmap (Potential Extras — Only After v1 Milestone 4 Is Done)

1. **v2.1 — Context Engineering, AST Repo Maps & Hybrid Code RAG:**
   - Bounded `search_files` (`grep`/ripgrep), read-only `ruff`/`mypy` diagnostics tool inside container, and explicit logged compaction events (preserving Playback/Re-Execution integrity) triggered on **pricing-cliff / degradation thresholds**, not only near 100% window capacity.
   - **AST Repo Map & Structural Editing:** Compact `ast`/`tree-sitter` symbol index (files → classes → function signatures) + `replace_symbol` edit tool to cut browsing tokens and string-match edit errors.
   - **Hybrid AST-Chunked Code RAG:** SQLite FTS5 BM25 + AST-chunked local embeddings, empirically A/B benchmarked against lexical `grep`-only on multi-file repos using our own `pass@1`, token cost, and noise-floor harness.
   - **Host-Mediated Docs & Web RAG (`search_docs`):** Runs strictly on the **trusted host controller** so containers remain `network_mode="none"`. Supports an **eval mode** (version-locked, hash-pinned offline docs/wiki RAG index via SQLite FTS5 + embeddings for reproducible, leakage-free A/B tests on unfamiliar APIs) and an **interactive mode** (allow-listed host doc fetch logging verbatim snippets/URLs in the SQLite trace so Playback and Re-Execution remain offline).
2. **v2.2 — Cloud / MicroVM & Polyglot Sandbox Backends:**
   - `ModalSandbox` or Firecracker/gVisor behind `SandboxProtocol` for stronger multi-tenant isolation and elastic parallel sweeps.
   - **Polyglot Sandbox Images:** TypeScript/Node and C/C++ (`gcc`/`clang` + AddressSanitizer) Dockerfiles reusing the same runtime and grader abstractions.
3. **v2.3 — Test-Time Scaling, Phased Execution & Multi-Agent Experimentation:**
   - **Best-of-N / Verification-Guided Search:** Built on v1 Forking + Grader to sample $N$ candidate fixes in parallel, rank via public tests + diff size + lint/type checks, and plot real accuracy vs. dollar cost curves.
   - **Phased Clean-Context Execution (`run_phase` + Handoff Note):** Split long-horizon tasks into discrete phases starting with clean context + structured handoff notes, empirically benchmarked against a single continuous loop.
   - Read-only `Explore` subagent or `Plan -> Build -> Review` workflow empirically benchmarked against the v1 single-agent baseline.
4. **v2.4 — Adversarial Red-Team Suite, Expanded Evals & CI Gate:**
   - **Adversarial & Prompt-Injection Red-Team Eval Suite:** Tasks whose issue text or code comments try to trick the agent (`conftest.py` tampering, env exfiltration, fork bombs) to stress-test `THREAT_MODEL.md` and the anti-cheat grader.
   - Multi-file real-repo tasks, optional Pydantic LLM-as-a-Judge strictly for secondary qualitative signals (never replacing hidden tests), and a CI gate replaying frozen failure fixtures in <5s for \$0.
5. **v2.5 — Observability Flamegraphs, Policy Gates & Interactive TUI:**
   - **OpenTelemetry Span Export & Latency Flamegraphs:** Structured spans across LLM calls, Docker `exec`, snapshotting, and grading to break down wall-clock bottlenecks.
   - Optional `prompt_toolkit` + `Rich` live terminal interface wired to the same `AgentLoop` + `DockerSandbox` runtime, paired with a pluggable tool policy gate (`allow` / `deny` / `askFirst`) returning clean AX guidance on denial.

---

## Verification Plan

- **Fast unit & pure-function suite (no Docker, no network):**
  ```powershell
  .venv\Scripts\pytest.exe -q tests\ -m "not docker"
  .venv\Scripts\ruff.exe check src tests
  .venv\Scripts\mypy.exe --config-file pyproject.toml src
  ```
- **Docker integration & Milestone 1 acceptance check (once Docker Desktop is running):**
  ```powershell
  .venv\Scripts\pytest.exe -v tests\ -m docker
  .venv\Scripts\python.exe -m agent_harness verify-m1
  docker ps -a --filter "label=agent_harness.managed=true"
  ```
- **Three-state reporting:** Every checkpoint in [PROGRESS.md](PROGRESS.md) records `passed`, `failed`, or `not run because a prerequisite is missing`, citing exact commands and observed outputs.
