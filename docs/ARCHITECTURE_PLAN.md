# Coding Agent Runtime & Eval Harness — Architecture & Implementation Plan (Path A: v1 Runtime + v2 Eval Lab)

## Goal Description

Build a **hardened coding agent runtime, trace store, and playback/re-execution/forking engine** (`agent_harness`) from first principles in Python 3.12+ and Docker—with **zero agent frameworks** (no LangChain, LangGraph, CrewAI, Pydantic-AI, Opik, or Kitaru)—and then layer the **trusted anti-cheat grading and statistical `pass@k` evaluation lab** cleanly on top in **v2.0**.

This plan reconciles [handoff-original.md](handoff-original.md) with [handoff-amendment.md](handoff-amendment.md) (where the amendment takes precedence), implements **Path A** (`D-007`: build the full coding agent runtime first in v1; defer the eval harness to `v2.0`), and keeps a strict **one-way import boundary** (`evals/` imports `runtime/`, never the reverse) so `v2.0` plugs in with zero rework.

---

## System Architecture (v1 Runtime + v2.0 Eval Boundary)

### High-Level Component Diagram

```mermaid
flowchart TD
    Input["Workspace / Sample Bug (copy-in)"] --> Loop["Agent Loop + ToolRegistry (runtime/agent_loop.py)"]
    LLM["LLMClient (ScriptedMock or OpenAICompatible)"] <--> Loop
    Breakers["Circuit Breakers (runtime/breakers.py)"] <--> Loop
    Loop <--> Sandbox["SandboxProtocol (DockerSandbox or InMemoryFakeSandbox)"]
    Sandbox --> Docker["Hardened Docker Container (UID 1000, offline, init=True)"]
    Loop --> Store["Trace & Snapshot Store (M1 JSON -> M2/M3 SQLite WAL + Blobs)"]

    Store --> Ops["History Ops (runtime/replay.py): Playback, Re-Execution, Forking"]
    Store --> Diff["Reviewed Patch / Diff Export (Promotion Gate)"]
    Store --> CLI["CLI (cli.py) — Primary Interface"]
    Store --> API["Read-Only FastAPI (127.0.0.1) + React Trace Viewer (M3)"]

    Store -. "v2.0 plug-in (one-way evals -> runtime)" .-> Grader["Trusted Grader + Trajectory Checks (evals/)"]
    Grader -.-> Harness["pass@1, Oracle pass@k, Noise Floor & A/B Scorecard"]
```

### Milestone 1 End-to-End Execution Flow

```mermaid
sequenceDiagram
    participant CLI as Milestone 1 Runner
    participant Loop as AgentLoop + ToolRegistry + ScriptedLLM
    participant Box as Hardened DockerSandbox
    participant Disk as JSON Run Log + Diff Output

    CLI->>Box: Boot container (labeled run_id, workspace copy-in)
    CLI->>Loop: Run scripted read -> test -> edit -> test
    Loop->>Box: read_file / run_tests (FAIL) -> write_file -> run_tests (PASS)
    Box-->>Loop: Bounded output + exit code
    Loop->>Disk: Save JSON run record, stop_reason, and final unified diff
    Loop->>Box: Destroy container (verify 0 labeled orphans)
```

---

## Target Repository Layout

```text
agent-harness/
├── docs/
│   ├── handoff-original.md         # Verbatim original spec
│   ├── handoff-amendment.md        # Verbatim amendment (takes precedence)
│   ├── ARCHITECTURE_PLAN.md        # Canonical architecture & milestone plan (Path A: v1 + v2)
│   ├── THREAT_MODEL.md             # Security boundary & trust model (kept current)
│   └── DECISIONS.md                # Design decisions & real behavior probes
├── docker/
│   └── sandbox.Dockerfile          # Pinned base digest, pinned pytest, deterministic env vars
├── benchmarks/
│   └── tasks/                      # Existing 12 tasks untouched; 1 small fixture used for M1 smoke run
├── src/agent_harness/
│   ├── types.py                    # Strict Pydantic v2 schemas
│   ├── llm.py                      # Thin OpenAI wire client + ScriptedMock (cache off in measured runs)
│   ├── cli.py                      # Primary CLI (run, show, replay, fork, export-patch, prune)
│   ├── runtime/
│   │   ├── paths.py                # [M1] Pure path/symlink/leading-dash & archive validators
│   │   ├── sandbox.py              # [M1] SandboxProtocol, InMemoryFakeSandbox, DockerSandbox
│   │   ├── agent_loop.py           # [M1..M2] Raw single-tool loop, ToolRegistry & optional hook seam
│   │   ├── breakers.py             # [M2..M3] Step/wall-clock/output/budget caps + M3 loop detectors
│   │   ├── trace_store.py          # [M2..M3] SQLite WAL (BEGIN IMMEDIATE, ordered messages, blobs-before-rows)
│   │   ├── snapshots.py            # [M3] Canonical uncompressed manifest identity vs. uid-1000 restore archive
│   │   └── replay.py               # [M3] Playback, Re-Execution (divergence checks), Forking
│   ├── evals/                      # [v2.0] Deferred until v1 runtime is solid (strict evals -> runtime boundary)
│   └── api/
│       └── server.py               # [M3] Read-only FastAPI bound to 127.0.0.1 (no wildcard CORS)
├── tests/                          # testpaths = ["tests"] (project tests only)
└── web/                            # [M3] Local read-only Trace, Diff & Fork Viewer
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
- **Declarative tool registry & optional hook seam:** Bundle each tool as `{name, description, args_model (Pydantic v2), handler}` inside a `ToolRegistry` decoupled from `AgentLoop` rather than hardcoding `if/elif` branching inside the loop. Expose optional `post_tool_hook` / `stop_hook` callbacks (defaulting to `None` in M1): in M2+, a toggleable **advisory (non-blocking) post-edit diagnostics hook** (`python -m py_compile`, optionally pinned `ruff`) appends syntax/lint errors directly onto `ToolResult` so the model fixes broken edits immediately—and remains cleanly toggleable for later A/B evals.
- **Single provider & single tool call per turn:** Request `parallel_tool_calls=False` where supported. If a model still returns multiple tool calls, execute the first and return a `"not executed"` `ToolResult` for every remaining `tool_call_id` so the next request stays protocol-valid.
- **Explicit turn outcomes & actionable Agent Experience (AX):** Define clear state transitions for: text-only turn, explicit finish, invalid Pydantic tool arguments (fed back to model), and output-limit truncation (broken tool-call JSON). Failing test assertions count as a **successful tool call with failing test outcome**, never a tool error. Whenever outputs are truncated or actions are blocked, include a concise actionable recovery hint (e.g., `"[truncated at 16 KB — pass start_line/end_line to read_file]"`).
- **Context, prefix-cache & provider safety:** Bound each tool result size and add an explicit `context_overflow` stop reason (no auto-summarization in v1). Keep system prompts and tool definitions strictly static at the front of `messages` so provider-side prefix caching hits automatically, and parse optional `cached_prompt_tokens` alongside `prompt_tokens` and `completion_tokens`. Add per-request host deadline + small bounded retries (rate limit / 5xx) tracked separately from agent steps; treat token `usage` as optional. If testing local Ollama models, run a short **canary pre-flight probe** to verify the true effective context limit. API keys live strictly in host env vars—never in containers, traces, logs, caches, or exports.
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

---

## v1 Vertical Milestones (Coding Agent Runtime)

Work strictly **one milestone and one sub-step at a time**, pausing for discussion, user invariant test, implementation, and `"review"` at each step.

### Milestone 1: Minimal Hardened Docker Sandbox + Scripted Tool Loop *(No real LLM, no SQLite, no UI)*
1. **Threat model & docs (`docs/THREAT_MODEL.md`, `README.md`, `.gitignore`) — *Done*.**
2. **Pure path & archive validators (`src/agent_harness/runtime/paths.py`, `tests/test_paths.py`).** Reject `..` traversal, absolute escapes, symlinks, leading `-` paths, non-regular tar members, and member-count/expanded-size bombs (pure functions, zero Docker required).
3. **Docker file-transfer probe & pinned image (`docker/sandbox.Dockerfile`).** Pin base digest, `pytest` version, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONHASHSEED=0`; run real Docker probe logged in [DECISIONS.md](DECISIONS.md) so you choose Option A (tar-over-exec) vs. Option B (per-run named volume).
4. **Minimal hardened `DockerSandbox` & `InMemoryFakeSandbox` (`runtime/sandbox.py`, `tests/test_sandbox.py`).** Offline (`network_mode="none"`), UID `1000`, `init=True`, run-ID labels, orphan reaping + `prune`, and UID `1000` editability verified on real Docker.
5. **Minimal `AgentLoop` + `ToolRegistry` + scripted run (`runtime/agent_loop.py`, `cli.py`, `tests/test_agent_loop.py`).** Declarative `ToolRegistry` + optional `post_tool_hook` seam (`None` in M1) executing a scripted `read_file -> run_tests (FAIL) -> write_file (fix) -> run_tests (PASS)` run on one small sample fixture inside Docker, saving a JSON run log + unified diff and proving 0 labeled containers remain.

### Milestone 2: Real LLM Provider, Streamed Exec, Limits, Post-Edit Diagnostics & SQLite WAL Store
- Provider adapter hardening (`llm.py` & `types.py`: host deadline, bounded retries tracked separately, optional `usage` including `cached_prompt_tokens`, static prompt/tool prefix, `parallel_tool_calls=False`, Ollama canary context check if used).
- Streamed bounded `exec_create`/`exec_start(stream=True)`/`exec_inspect` (with actionable truncation hints) + host deadline kill fallback + distinct OOM reporting (`runtime/sandbox.py`).
- Starting limits (`runtime/breakers.py`: step cap, injected monotonic wall-clock cap, max output tokens, bounded-budget accounting).
- Toggleable advisory post-edit diagnostics hook (`python -m py_compile`, optionally pinned `ruff`) appending syntax/lint feedback to `ToolResult` without blocking edits.
- First SQLite WAL trace store (`runtime/trace_store.py`: `BEGIN IMMEDIATE`, 1 connection/thread, ordered append-only `messages`, unique `(run_id, step_index)`, `schema_version`, zero credentials/headers).
- CLI commands to run a real LLM on a workspace, inspect the transcript/stop reason, export the final diff/patch for human review, prune containers, and freeze real failures into `ScriptedMockLLMClient` regression fixtures.

### Milestone 3: Canonical Snapshots, Playback / Re-Execution / Forking & Local Trace Viewer
- Canonical uncompressed workspace identity + UID-1000 restore archives + atomic blobs-before-rows + non-UTF-8-safe capped diffs (`runtime/snapshots.py`).
- Separate **Playback**, **Re-Execution** (divergence in workspace, exit code, or per-test outcomes), and **Forking** (`runtime/replay.py`).
- Duplicate-call and normalized-failure-ID oscillation detectors calibrated on real Milestone 2 traces (`runtime/breakers.py`).
- Read-only FastAPI bound to `127.0.0.1` (`api/server.py`, no wildcard CORS; container-spawning/spending stays CLI-only or token-gated) + React Trace, Diff & Fork Viewer (`web/`) built **after** CLI operations pass.
- **v1 Closing Work:** Finalize `README.md` threat model, run v1 runtime mock interview, and draft accurate v1 resume bullets.

---

## v2 Roadmap (Eval Lab First, Then Extensions — Strictly After v1 Is Done)

### v2.0 — Anti-Cheat Trusted Grader & Statistical Eval Lab (`evals/`)
Plugs directly onto v1's finished `runtime/` via the one-way `evals/ -> runtime/` boundary with zero rework:
- **Trusted fresh-container grader (`evals/grader.py`):** Pristine task rebuild + **only** manifest-declared `editable_files` + grader-owned `test_public.py`, `hidden/test_hidden.py`, and pytest config; exact expected test-ID parsing separating assertion failures, collection errors, timeouts, and infra failures; decoupled \$0 offline re-grading; 6-part tamper-resistance acceptance suite (`test_public.py` edit fails, `conftest.py` tampering fails, etc.).
- **Deterministic `$0` trajectory checks (`evals/trajectory.py`):** `ran_tests_before_finish`, `edited_only_manifest_files`, `recovered_after_tool_error`.
- **Calibrated benchmark suite (`benchmarks/tasks/`):** Pilot tasks on baseline model (discarding all-pass/all-fail tasks), verify statement sufficiency & repeated-run reference flakiness, and grow toward 12 tasks.
- **Statistical `pass@k` & A/B sweep harness (`evals/harness.py`):** Validate `0 <= c <= n` and `1 <= k <= n` (including `n=1, c=0, k=2` regression test), report unbiased `pass@1 = c/n` as headline + labeled oracle `pass@k`, crash-resumable sequential → bounded thread-pool execution (`1` sandbox + `1` SQLite connection per worker), pre-sweep budget/runtime preview, `DiskCachedLLMClient` disabled, noise-floor run (same config twice), and A/B comparison (e.g., baseline vs. post-edit diagnostics hook).
- **Eval Scorecard UI & Static Export (`web/`):** A/B scorecard showing noise floor + undefined denominators (`0/0`), plus audited `export-demo` checked for zero secrets, hidden tests, reference solutions, or private source.

### v2.1 – v2.5 — Advanced Agent Capabilities (Measured on v2.0 Eval Lab)
1. **v2.1 — Context Engineering, AST Repo Maps & Hybrid Code/Docs RAG:**
   - Bounded `search_files` (`grep`/ripgrep), read-only `ruff`/`mypy` diagnostics tool inside container, and explicit logged compaction events triggered on **pricing-cliff / degradation thresholds**.
   - **AST Repo Map & Structural Editing:** Compact `ast`/`tree-sitter` symbol index + `replace_symbol` edit tool.
   - **Hybrid AST-Chunked Code RAG:** SQLite FTS5 BM25 + AST-chunked local embeddings benchmarked against lexical `grep`-only on multi-file repos.
   - **Host-Mediated Docs & Web RAG (`search_docs` / `web_search`):** Containers stay strictly `network_mode="none"`. Supports **two explicit modes**: (a) pinned offline pre-indexed docs (default for sensitive repos and mandatory for evals—zero network), and (b) interactive coding-agent web search mediated through a **hosted Web Search API** (e.g., Brave Search / Tavily / Exa) so the host never directly crawls arbitrary untrusted URLs or exposes localhost/LAN to SSRF, with every query/result trace-logged and optional `askFirst` gating. Apply **prompt-injection defense-in-depth** on all retrieved external snippets: Spotlighting / provenance delimiting, an optional runtime input/action classifier hook (e.g., Prompt Guard / alignment screener), and strict exclusion of secrets from workspaces.
2. **v2.2 — Cloud / MicroVM, Polyglot Sandboxes & Host-Mediated Package Installs:**
   - `ModalSandbox` or Firecracker/gVisor behind `SandboxProtocol`, plus TypeScript/Node and C/C++ (`gcc`/`clang` + AddressSanitizer) Dockerfiles.
   - **Host-Mediated Mid-Run Package Installation (`request_package`):** Behind a human `askFirst` gate (or pinned package allowlist), the trusted host installs requested pinned packages into a derived ephemeral Docker image layer or read-only wheelhouse, restores the workspace snapshot into a fresh offline container, and resumes the loop—keeping containers strictly `network_mode="none"`.
3. **v2.3 — Test-Time Scaling, Phased Execution & Multi-Agent Experimentation:** Best-of-$N$ verification-guided search atop v1 forking, `run_phase` clean-context handoff notes, and read-only `Explore` / `Plan -> Build -> Review` loops benchmarked against the v1 baseline.
4. **v2.4 — Adversarial Red-Team Suite, Expanded Evals & CI Gate:** Prompt-injection/tampering red-team tasks, multi-file real-repo tasks, optional secondary Pydantic LLM-as-a-Judge, and a CI gate replaying frozen failure fixtures in <5s for \$0.
5. **v2.5 — Observability Flamegraphs, Policy Gates & Interactive TUI / Local GUI Runner:** OpenTelemetry span export + latency flamegraphs, pluggable tool policy gates (`allow` / `deny` / `askFirst`), and an optional interactive runner—either a `prompt_toolkit` + `Rich` terminal UI (TUI) and/or a local-token-gated Web/Desktop GUI driving runs, forks, and `askFirst` approvals over `127.0.0.1`.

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
- **Three-state reporting:** Every verification summary records `passed`, `failed`, or `not run because a prerequisite is missing`, citing exact commands and observed outputs.
