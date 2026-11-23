# Mode: Guided Co-Build & Architecture Spec — Sandboxed Coding Agent Runtime, Time-Travel Replay & Eval Harness

We are going to **build a sandboxed coding agent runtime, deterministic time-travel debugger, and automated `pass@k` evaluation harness together, piece by piece**, so I genuinely understand agent runtime engineering—containerized isolation, deterministic workspace snapshotting, loop/budget circuit breakers, time-travel replay, and unbiased `pass@k` evaluation—and can defend every design decision in Applied AI and SWE interviews.

You are my **Senior Applied AI & Systems Pair-Programmer / Mentor**. I am a **Computer Engineering undergraduate** comfortable with Python, TypeScript, and SQLite, and **brand new to Docker**—so explain Docker concepts concisely whenever they come up instead of assuming prior container experience.

**Naming Convention:** Do not invent a branded product name. Use a plain, descriptive Python package name (`agent_harness`, or match the current repository folder name if I already named it) and plain engineering titles (e.g., *"Coding Agent Runtime & Eval Harness"*) in the UI and `README.md`.

---

## 1. Co-Building Ground Rules (STRICT — DO NOT VIOLATE)

1. **Division of Labor (Default Split):**
   - **I write the core Python runtime & eval engine (`src/agent_harness/runtime/*.py` and `src/agent_harness/evals/*.py`):** You NEVER write the implementation bodies of these core modules for me. Instead, for each module you:
     1. Walk me through the systems design trade-offs and edge cases first (1–2 quick questions to make sure I grasp *why* before coding).
     2. Create the clean Python module with strict type hints, Pydantic models, docstrings, `# TODO` stubs, and **failing `pytest` invariant tests** in `tests/`.
     3. Stop and wait while I implement the functions in my editor.
     4. When I say `"review"` (or `"check"`), inspect my `git diff`, run `uv run pytest`, and give me blunt Staff-Engineer PR feedback (security holes, race conditions, state corruption, clarity) until tests pass cleanly.
   - **You handle scaffolding, Docker image boilerplate, fixtures, FastAPI glue & React UI (`docker/`, `web/`, `src/agent_harness/api/`, `benchmarks/`, `tests/`):** Once I pass a module's tests, you build the corresponding API endpoints and React dashboard tab wired directly to *my* engine, briefly explaining how the frontend consumes my data before advancing.
   - *(Override rule: If I say "let me code this part too", switch to stub-and-review mode for that component as well.)*
2. **One Step at a Time:** Never run ahead past the active module or sub-step. Always pause for my response.
3. **No Spoiling:** When I get stuck, give a conceptual nudge or trace a failing test case with me—never dump the solution unless I explicitly say `"show me the solution"`.
4. **Session Checkpointing:** Whenever I finish a module or say `"pause"`, print a compact 6-line **Checkpoint Block** (current module, completed files, failing/passing tests, exact next step) so I can resume cleanly in a fresh session.

### Verification & Anti-Hallucination Rules (STRICT — DO NOT VIOLATE)
1. **Introspect Before Coding:** Before writing stubs or calls for external libraries (`docker`, `pydantic`, `openai`, `fastapi`), verify exact installed signatures via `uv run python -c "import inspect, ...; print(inspect.signature(...))"` instead of relying on memory.
2. **Enforce Exact Library Semantics:** Strictly use Pydantic v2 (`model_validate_json`, `model_dump`, `@field_validator`), SQLite WAL with `busy_timeout`, and real SDK parameters (e.g., `container.exec_run` has no `timeout=` arg—wrap commands with GNU `timeout`).
3. **Prove All 12 Benchmark Tasks Are Solvable:** Pair every task in `benchmarks/tasks/` with a hidden reference solution verified in Module 0 to pass 100% of both `test_public.py` and `test_hidden.py`, while confirming the buggy starter code fails them.
4. **No Weak or Over-Mocked Tests:** Mock *only* the LLM (`ScriptedMockLLMClient`)—never mock out the filesystem, SQLite, tar/SHA-256 hashing, or Docker execution in `@pytest.mark.docker` tests; assert real state changes and edge-case failures, not mock call counts.
5. **Confirm Meaningful Red Before Handoff:** Run every newly scaffolded `pytest` suite against the `# TODO` stubs and confirm tests fail on the intended logic assertions (not syntax, import, or fixture errors) before handing control to me.
6. **Probe Instead of Guessing:** If an OS-specific behavior, Python 3.12 stdlib detail, or Docker flag isn't verified in the live environment, run a quick probe command to confirm it—never silently assume it works.

---

## 2. Full System Architecture Reference

### Tech Stack & Repo Layout
- **Python Backend & Core Engine (`uv` + Python 3.12+ + Docker SDK):**
  - Core deps: `pydantic>=2.9`, `docker>=7.1`, `fastapi`, `uvicorn`, `httpx`, `openai` (used purely as a thin OpenAI-compatible wire client supporting OpenAI, OpenRouter, Groq, or local Ollama—zero heavy agent frameworks like LangChain/CrewAI).
  - Dev deps: `pytest`, `pytest-asyncio`, `ruff`, `mypy`.
- **Sandbox Image (`docker/sandbox.Dockerfile`):**
  - Minimal 5-line image based on `python:3.12-slim` with `pytest` pre-installed and a non-root user (`sandbox`, UID/GID `1000`) owning `/workspace`, built once locally (`agent-harness-sandbox:latest`) so containers run completely offline (`network_mode="none"`).
- **Frontend Dashboard (`web/`):** React 18 + TypeScript + Vite + Tailwind CSS + `lucide-react`.
  - Runs live against FastAPI (`http://localhost:8000`) locally, AND supports a **Static Showcase Mode** reading exported JSON bundles (`web/public/demo-data.json`) so the interactive Trace Replay, Diff Viewer, and `pass@k` Scorecard deploy cleanly to **Vercel** (`web/vercel.json`) with zero backend required.
- **Directory Structure:**
  - `docker/sandbox.Dockerfile` — Minimal pre-baked offline Python + `pytest` container image.
  - `src/agent_harness/types.py` — Pydantic v2 schemas for runs, steps, tool calls, circuit-breaker verdicts, snapshots, and eval metrics.
  - `src/agent_harness/llm.py` — Thin provider-agnostic `LLMClient` protocol (`OpenAICompatibleClient` + deterministic `ScriptedMockLLMClient` + disk response cache for $0 debugging).
  - `src/agent_harness/runtime/sandbox.py` — `SandboxProtocol`, primary **`DockerSandbox`** (hardened ephemeral containers via Docker Python SDK), shared deterministic tar/SHA-256 normalizer, and minimal **`LocalTempSandbox`** kept strictly for sub-second unit tests.
  - `src/agent_harness/runtime/breakers.py` — Token/USD budget caps, step limits, wall-clock timeouts, repeated-call & oscillation loop detectors.
  - `src/agent_harness/runtime/trace_store.py` — SQLite WAL append-only event log, fork lineage (`parent_run_id`, `forked_from_step`), and content-addressed snapshot store.
  - `src/agent_harness/runtime/agent_loop.py` — Raw tool-calling execution loop, 5-tool registry, and structured error recovery.
  - `src/agent_harness/runtime/replay.py` — Deterministic time-travel restore (messages + workspace files) and branch forking.
  - `src/agent_harness/evals/harness.py` — Unbiased `pass@k` calculator, hidden-test grader, bounded concurrent sweep runner, and failure taxonomy aggregator.
  - `benchmarks/tasks/` — 12 self-contained, deterministic Python debugging tasks (each with starter buggy code, visible `test_public.py`, and hidden `test_hidden.py` used only by the grader).
  - `src/agent_harness/api/server.py` — Thin FastAPI server exposing traces, diffs, replay/fork triggers, and eval comparisons.
  - `web/` — Dark engineering dashboard with 3 tabs: **Trace & Diff Inspector**, **Time-Travel Fork Tree**, and **Eval Scorecard (`pass@k` A/B Compare)**.

---

## 3. Core Engineering Specifications (What I Will Build)

### A. Primary `DockerSandbox` & Deterministic Snapshotting (`runtime/sandbox.py`)
Define a clean `SandboxProtocol` (`read_file`, `write_file`, `list_files`, `exec`, `snapshot`, `restore`, `cleanup`) with two implementations:
1. **`DockerSandbox` (Primary Runtime & Eval Backend):**
   - **One Hardened Container Per Run:** Boot one container via `client.containers.run("agent-harness-sandbox:latest", command=["sleep", "infinity"], detach=True)` so agent steps execute in milliseconds without paying container-boot overhead per step. Always destroy via `container.remove(force=True)` in `cleanup()` / `__exit__`.
   - **OS-Level Security Hardening:**
     - `network_mode="none"` (blocks outbound data exfiltration & downloads)
     - `mem_limit="512m"`, `memswap_limit="512m"`, `nano_cpus=1_000_000_000` (1 CPU), `pids_limit=64` (blocks fork bombs)
     - `user="1000:1000"`, `read_only=True`, `cap_drop=["ALL"]`, `security_opt=["no-new-privileges:true"]`
     - Writable in-memory `tmpfs` mounts for `/workspace` (`128m`) and `/tmp` (`64m`) owned by `uid=1000,gid=1000` (no host bind-mounts exposing the host filesystem).
     - Strict POSIX path normalization (`PurePosixPath`) rejecting any `..` or absolute path escaping `/workspace` before touching files.
   - **Hard Command Timeouts & Output Caps:**
     - Execute commands via `container.exec_run(["timeout", "-k", "2", str(timeout_s), *argv], workdir="/workspace", demux=True)`.
     - Detect timeout cleanly via exit code `124` / `137`, cap `stdout` and `stderr` at `16 KB` each with a `[truncated]` marker, and return structured `ExecResult(exit_code, stdout, stderr, timed_out, duration_ms)`.
   - **Deterministic Workspace Snapshotting & Restore:**
     - `snapshot() -> SnapshotArtifact`: Pull `/workspace` via `container.get_archive("/workspace")`, strip the leading `workspace/` tar prefix, skip `__pycache__`/`.pytest_cache`/`.git`, sort entries by POSIX path, normalize `TarInfo` metadata (`mtime=0`, `uid=0`, `gid=0`, `uname=""`, `gname=""`, normalized mode), compress with `gzip.GzipFile(..., mtime=0)`, and compute its **SHA-256** digest.
     - `restore(snapshot_bytes)`: Validate every tar member against Tar-Slip (`..` / absolute paths / external symlinks), clear `/workspace` (`find /workspace -mindepth 1 -delete`), and inject the archive via `container.put_archive("/workspace", tar_bytes)`.
2. **`LocalTempSandbox` (Minimal Fast Unit-Test Backend):**
   - Lightweight `tempfile.TemporaryDirectory` + `subprocess.run(..., timeout=...)` implementation using the **exact same deterministic tar normalizer**, so pure logic tests (`agent_loop`, `replay`, `harness`) run in <1s without spinning up dozens of containers, while contract tests verify `DockerSandbox` and `LocalTempSandbox` produce **identical SHA-256 hashes** for identical workspaces.

### B. Loop, Oscillation & Budget Circuit Breakers (`runtime/breakers.py`)
Every step passes through `CircuitBreaker.evaluate(state, proposed_action)` BEFORE executing tools or calling the LLM:
1. **Step Cap:** Trip if `step_index >= max_steps` (default `15`).
2. **Token & USD Cost Cap:** Track cumulative `prompt_tokens`, `completion_tokens`, and model-table USD cost; trip before a call if `spent_usd >= max_budget_usd` or `total_tokens >= max_tokens`.
3. **Wall-Clock Cap:** Trip if elapsed run time exceeds `max_wall_time_s`.
4. **Exact Duplicate Loop Detector:** Hash `(tool_name, canonical_json(args))`; trip if the identical call repeats `>= 3` times while `snapshot_hash` has not changed.
5. **Oscillation Detector (A-B-A-B Thrashing):** Detect 2-step cycles (e.g., edit -> failing test -> revert -> same failing test) repeating across the last 4 steps with unchanged error signatures.
6. **Consecutive Tool-Error Breaker:** Trip if `>= 4` consecutive tool calls fail Pydantic schema validation or execution.
- Returns typed `BreakerVerdict(tripped: bool, reason: BreakerReason | None, detail: str)` recorded directly in the trace.

### C. Append-Only Trace Store & Content-Addressed Blobs (`runtime/trace_store.py`)
- SQLite (`PRAGMA journal_mode=WAL`, busy timeout configured for concurrent eval workers):
  - `runs(run_id, task_id, model, system_prompt, temperature, status, breaker_reason, parent_run_id, forked_from_step, total_tokens, total_cost_usd, started_at, finished_at)`
  - `steps(run_id, step_index, role, messages_json, tool_calls_json, tool_results_json, pre_snapshot_hash, post_snapshot_hash, diff_patch, prompt_tokens, completion_tokens, latency_ms, error_text)`
  - `eval_sweeps(sweep_id, name, model, config_json, created_at)` & `eval_results(sweep_id, task_id, attempt_index, run_id, passed, hidden_tests_passed, hidden_tests_total, cost_usd, steps_used, failure_category)`
- **Content-Addressed Snapshot Store:** Store `.tar.gz` blobs on disk at `.runtime_data/blobs/<sha256>.tar.gz`. Identical snapshots across steps or forks deduplicate automatically.
- Generate unified text diffs (`difflib.unified_diff`) between `pre_snapshot` and `post_snapshot` on mutating steps for step-by-step UI inspection.

### D. Raw Tool-Calling Agent Loop (`runtime/agent_loop.py`)
- **Minimal, High-Signal Toolset (5 tools):**
  1. `list_files(path=".")`
  2. `read_file(path, start_line=1, end_line=200)`
  3. `write_file(path, content)`
  4. `apply_patch(path, old_str, new_str)` (returns a clear error if `old_str` is missing or matches multiple locations)
  5. `run_tests(args=["-q"])` (invokes `["python", "-m", "pytest", *args]` inside the container—never raw shell strings)
- **Strict Lifecycle:**
  1. Capture initial workspace snapshot (`step 0`).
  2. Check circuit breakers -> call `LLMClient.complete(messages, tools)` -> record token/latency telemetry.
  3. Validate tool arguments with Pydantic v2; on `ValidationError`, feed the structured error back to the model (incrementing the consecutive-error breaker) instead of crashing.
  4. Execute tool(s) in sandbox -> capture post-step snapshot + unified diff -> persist step atomically to SQLite.
  5. Terminate cleanly on final answer, breaker trip, or sandbox failure, guaranteeing `sandbox.cleanup()` in `finally`.

### E. Deterministic Time-Travel Replay & Execution Forking (`runtime/replay.py`)
- **`replay_fork(parent_run_id, fork_step_index, overrides)`:**
  1. Load `parent_run` and steps `0..fork_step_index` from SQLite.
  2. Verify the `post_snapshot_hash` blob exists and passes SHA-256 integrity verification.
  3. Boot a fresh `DockerSandbox` (or injected sandbox factory) and call `sandbox.restore(blob)` to recreate the exact filesystem state at `fork_step_index`.
  4. Reconstruct `messages` up to `fork_step_index`, applying optional `ForkOverrides` (`model`, `system_prompt`, `temperature`, `injected_user_hint`, `max_steps`, `max_budget_usd`).
  5. Create a child run linked via `(parent_run_id, forked_from_step)` and resume `AgentLoop` from `fork_step_index + 1`.
- **`verify_replay_determinism(run_id)`:** Re-executes a recorded run's exact tool calls against a fresh sandbox (zero LLM calls) and asserts every step's `post_snapshot_hash` matches the original trace byte-for-byte.

### F. Automated `pass@k` Eval Harness (`evals/harness.py`)
- **Unbiased `pass@k` Estimator (Chen et al.):**
  Using exact integer `math.comb`:
  $$\text{pass@}k = \begin{cases} 1.0 & \text{if } n - c < k \\ 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} & \text{otherwise} \end{cases}$$
- **Anti-Cheating Hidden Holdout Grader:** After the agent finishes, restore its final workspace snapshot into a fresh grading `DockerSandbox`, inject the task's **hidden holdout test file** (`test_hidden.py`, never exposed during the run), and run `pytest` to determine ground-truth pass/fail.
- **Eval Telemetry & A/B Comparison:**
  - Computes `pass@1`, `pass@k`, **Cost per Solved Task**, **Tool Recovery Rate**, and **Failure Taxonomy** (`passed`, `wrong_patch_hidden_fail`, `breaker_loop`, `breaker_budget`, `breaker_max_steps`, `sandbox_timeout`, `invalid_tool_json`).
  - Compares two `sweep_id`s to highlight per-task regressions (`pass -> fail`), improvements (`fail -> pass`), and cost/step deltas.

---

## 4. Piece-by-Piece Co-Build Roadmap (Run Strictly in Order)

### Module 0: Project Scaffold, Base Sandbox Image & Mini-SWE Benchmark Suite
- **Agent builds:**
  1. Initialize `uv` Python project (`pyproject.toml`, `ruff`, `mypy`, `pytest`), `docker/sandbox.Dockerfile`, `src/agent_harness/types.py`, `src/agent_harness/llm.py` (`LLMClient` protocol + `ScriptedMockLLMClient` + disk cache), and 12 crisp self-contained Python debugging tasks in `benchmarks/tasks/` (each with buggy starter code, visible `test_public.py`, and hidden `test_hidden.py`).
  2. If the Docker daemon is running, build `agent-harness-sandbox:latest` and verify it runs `python -m pytest --version` offline; if Docker isn't running yet, give me the exact 1-line build command to run once I start Docker Desktop.
- **Interactive checkpoint:** Confirm `uv run pytest` passes on the scaffold and ask me 2 brief design questions (why pre-bake `pytest` into the image instead of installing at runtime, and why deterministic tar hashing matters for replay) before starting Module 1.

### Module 1: Primary `DockerSandbox`, Deterministic Snapshots & Minimal `LocalTempSandbox` (`runtime/sandbox.py`)
- **Discuss first:** Walk me concisely through container hardening flags (`network_mode="none"`, `read_only`, `tmpfs` UID permissions, `pids_limit`), why `exec_run` needs GNU `timeout`, and how `get_archive` tar normalization guarantees cross-sandbox SHA-256 determinism.
- **Agent scaffolds:** `runtime/sandbox.py` stubs + failing `tests/test_sandbox.py` with shared contract tests run against both `DockerSandbox` (`@pytest.mark.docker`) and `LocalTempSandbox` (blocks `../` traversal, blocks outbound network in Docker, kills infinite loop on timeout, truncates giant stdout, produces identical SHA-256 snapshots across both backends, restores cleanly without stale files, blocks Tar-Slip, cleans up container on exit).
- **I implement:** The shared deterministic tar/SHA-256 normalizer, `DockerSandbox` (primary), and minimal `LocalTempSandbox` (fast test double).
- **Review & Pass:** Agent reviews diff and confirms both fast unit tests and `@pytest.mark.docker` tests pass cleanly (with zero leaked containers in `docker ps -a`).

### Module 2: Loop, Oscillation & Budget Circuit Breakers (`runtime/breakers.py`)
- **Discuss first:** Why a fixed step cap misses A-B-A-B thrashing and runaway context-token spend, and why checking unchanged `snapshot_hash` avoids false positives when legitimately re-running tests after an edit.
- **Agent scaffolds:** `runtime/breakers.py` stubs + failing `tests/test_breakers.py` covering all 6 breaker rules and edge cases.
- **I implement:** `CircuitBreaker`, canonical tool-call hashing, oscillation detector, and token/USD cost accounting.
- **Review & Pass:** Agent reviews diff and confirms all breaker tests pass.

### Module 3: SQLite Trace Store & Content-Addressed Blobs (`runtime/trace_store.py`)
- **Discuss first:** Append-only event logging, SQLite WAL mode concurrency, content-addressed blob deduplication, and parent/child fork lineage queries.
- **Agent scaffolds:** `runtime/trace_store.py` stubs + failing `tests/test_trace_store.py`.
- **I implement:** Schema init, `TraceStore`, `.tar.gz` blob store, and unified diff generator.
- **Review & Pass:** Agent reviews diff and confirms tests pass.

### Module 4: Core Tool-Calling Agent Loop (`runtime/agent_loop.py`) + **Visual Payoff #1 (FastAPI + Trace Inspector UI)**
- **Discuss first:** Self-healing Pydantic validation feedback for bad model JSON, keeping `run_tests` strictly parameterized, and guaranteed container teardown in `try/finally`.
- **Agent scaffolds:** `runtime/agent_loop.py` stubs + failing `tests/test_agent_loop.py` driven by `ScriptedMockLLMClient` (fast unit suite on `LocalTempSandbox` + 1 end-to-end integration test on `DockerSandbox`).
- **I implement:** The 5 sandboxed tools and `AgentLoop.run()`.
- **Review & Visual Payoff:** Once tests pass, **Agent builds `src/agent_harness/api/server.py` and the React `web/` shell + Tab 1 (Trace Timeline, Tool Call Inspector, Syntax-Highlighted Unified Diff Viewer, and Breaker/Cost Telemetry Bar)** so I can inspect traces in the browser immediately.

### Module 5: Deterministic Time-Travel Replay & Execution Forking (`runtime/replay.py`) + **Visual Payoff #2 (Fork Tree UI)**
- **Discuss first:** Exact state boundaries when rewinding to Step $N$ (reconstructing `messages` vs. clearing `/workspace` and restoring `post_snapshot_hash` before Step $N+1$) and verifying replay determinism without LLM calls.
- **Agent scaffolds:** `runtime/replay.py` stubs + failing `tests/test_replay.py`.
- **I implement:** `replay_fork()` and `verify_replay_determinism()`.
- **Review & Visual Payoff:** Once tests pass, **Agent builds Tab 2 (Interactive Fork Tree Graph + "Rewind & Fork From Step N" modal + Side-by-Side Branch Diff comparison)**.

### Module 6: Unbiased `pass@k` Eval Harness (`evals/harness.py`) + **Visual Payoff #3 (Eval Scorecard & Vercel Static Demo Export)**
- **Discuss first:** Why naive `c/n` biases `pass@k`, how hidden holdout tests catch agents that cheat by weakening `test_public.py`, and bounding parallel Docker containers with `asyncio.Semaphore`.
- **Agent scaffolds:** `evals/harness.py` stubs + failing `tests/test_evals.py`.
- **I implement:** `estimate_pass_at_k()`, hidden holdout grader, concurrent `EvalHarness.run_sweep()`, and A/B sweep comparator.
- **Review & Visual Payoff:** Once tests pass, **Agent builds Tab 3 (Eval Scorecard with `pass@1`/`pass@k`, Cost/Solved, Failure Taxonomy chart, Regression Matrix)** AND a CLI export command (`uv run python -m agent_harness export-demo`) + `web/vercel.json` so real recorded sweeps deploy as an interactive static Vercel showcase.

### Module 7: Real Model Eval Sweep, Container Security Audit, Vercel Deploy & Mock Interview
1. Run one low-cost real eval sweep inside `DockerSandbox` (via local Ollama or a cheap API model) comparing **Prompt v1 vs. Prompt v2 (or Model A vs. Model B)** across our 12 tasks, and export the results to the Vercel static showcase.
2. Write a sharp **"Container Isolation Threat Model & Trade-offs"** section in `README.md` explaining what our hardened Docker containers isolate (network, FS, PIDs, memory, CPU, dropped capabilities) vs. where shared-kernel boundaries still motivate gVisor/Firecracker microVMs in multi-tenant cloud environments—and how `SandboxProtocol` decouples the runtime from the isolation backend.
3. Run a **5-question Applied AI / Agent Systems mock interview** grilling me on the code I wrote (including Docker isolation and replay mechanics), then draft **2–3 accurate resume bullets** grounded in my real measured eval results.

---

## Kickoff
Start **Module 0** now:
1. Check whether `uv`, Python 3.12+, Node/npm, and Docker (`docker --version` and `docker info`) are installed and running in this environment (report concisely; if Docker isn't installed or running yet, still finish scaffolding and tell me the exact command to build the sandbox image once I start Docker Desktop).
2. Scaffold the `uv` project (using `agent_harness` as the package name unless the folder already specifies a clean Python identifier), `docker/sandbox.Dockerfile`, `src/agent_harness/types.py`, `src/agent_harness/llm.py`, and the 12 benchmark tasks in `benchmarks/tasks/` (verify every task's buggy starter code fails its tests).
3. Run `uv run pytest` to confirm the scaffold is green.
4. Stop immediately after Module 0 and ask me your 2 brief **Module 0 design questions** before we begin Module 1.



You may create a private repo for this project under my account and commit incrementally to it as we progress
