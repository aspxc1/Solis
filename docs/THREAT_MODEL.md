# Threat Model (v1)

This document defines the trust boundaries, assets, attacker assumptions, and known limits of `agent_harness`. It is kept current as the sandbox and grader evolve.

## 1. Assets & Trust Boundaries

- **Trusted Host Controller:** Runs the Python harness, holds LLM API keys (via host environment variables only), owns the SQLite trace store and hidden/reference benchmark files, and communicates with the Docker daemon.
- **Untrusted Execution Environment:** Any container running candidate code or `run_tests`.
- **Critical Fact:** Docker daemon access is **root-equivalent on the host machine**. Therefore, the container must never receive host bind mounts, host filesystem paths, or access to the Docker socket.

## 2. What `run_tests` Actually Is

- Running `pytest` inside a workspace imports and executes candidate Python files—meaning **`run_tests` is arbitrary code execution as UID `1000` inside the container**, not a safe read-only check.
- Passing `argv` lists instead of shell strings (`["python", "-m", "pytest", ...]`) is **hygiene** that avoids accidental shell-quoting and argument-splitting bugs; it is **not** a security boundary against malicious model output. **The container itself is the boundary.**

## 3. Container Isolation Controls

Every candidate execution and grading run executes inside an isolated container configured with:
- `network_mode="none"` (blocks outbound exfiltration and runtime package downloads)
- `init=True` (reaps orphaned/zombie child processes under `pids_limit`)
- `user="1000:1000"`, `cap_drop=["ALL"]`, `security_opt=["no-new-privileges:true"]`
- Resource caps: `mem_limit`, `memswap_limit`, `nano_cpus`, and `pids_limit`
- Zero host bind mounts and no mounted Docker socket
- Streamed bounded `stdout`/`stderr` retention (draining excess output without buffering unbounded bytes on the host)
- In-container command timeout backed by a host-side monotonic deadline that kills the container on overrun
- Run-ID container/volume labels with startup orphan reaping and a CLI `prune` command

## 4. Credential, Path & Archive Rules

- **Credentials:** LLM API keys stay strictly in host environment variables and are never passed into containers, traces, logs, response caches, or exported UI bundles.
- **Paths & Archives:** File tools refuse symlinks inside `/workspace` and guard against paths starting with `-`. Archives accept regular files and directories only (rejecting symlinks, device nodes, FIFOs, and special entries) with bounded member count and expanded byte size.

## 5. Promotion Boundary (v1) & Grading Boundary (v2.0 Known Limits)

- **v1 Promotion Gate (Host Boundary):** In v1 coding-agent mode, untrusted model code executes only inside offline containers (`run_tests`). Promoting a candidate fix onto a host repository exports a unified diff/patch for human review (and optional static checks)—the container never writes directly to host files.
- **v2.0 Anti-Cheat Grading Workspace:** When `evals/` is added in `v2.0`, the grader boots a fresh container from the pristine task, copies **only** files declared editable in the task manifest, injects grader-owned `test_public.py`, `test_hidden.py`, and pytest configuration, and checks exact expected test IDs and outcomes. Hidden tests and reference patches never enter the candidate run workspace, image, or LLM context.
- **Known Limit (Shared Interpreter):** Candidate code runs in the same Python process as `pytest` inside the container. A candidate module could monkeypatch `pytest` internals at import time if not separated by process; the container still blocks host impact, and process-level isolation of test collection/execution is a future hardening step.
- **Shared-Kernel Trade-Off:** Linux containers share the host kernel (WSL2 VM kernel on Windows). Multi-tenant or hostile untrusted code in cloud deployments motivates swapping `DockerSandbox` for gVisor/Firecracker/Modal microVMs via `SandboxProtocol` in v2.
