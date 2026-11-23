Amendment to my Coding Agent Runtime & Eval Harness handoff
You already have my original handoff. This message amends it, and where the two conflict, this one wins. It changes the build order, corrects technical details in the original that are wrong or unsafe, and adds things the original left out.

These parts of the original are unchanged:

I write the core runtime and eval engine myself.
You do not spoil solutions.
You work one step at a time and wait for me.
You review when I say "review".
The package name stays plain.
Docker, SQLite, a trace viewer, and a measured evaluation remain project goals.
Why the plan is changing
The original builds every layer in full before anything runs end to end: 12 tasks, two sandboxes, six breakers, the store, the loop, replay, evals, and a three-tab UI. I would not find out whether the pieces fit until Module 4.

Several of its Docker, SQLite, and statistics details were also written from memory and do not hold up. We will build in vertical slices instead. The first deliverable is one debugging task that goes from an observed failure to an independently graded fix in Docker.

The corrections below include their reasons so you can apply the same judgment to cases I did not list. Treat them as constraints on the tests and stubs you write. I still work out the implementations myself.

Your next turn
Save the documents. Put the original handoff in docs/handoff-original.md and this message in docs/handoff-amendment.md, both verbatim. Create docs/PROGRESS.md for checkpoints and docs/DECISIONS.md for design decisions and probe results. Later sessions start from these files.
Inspect and report. Look at the repository and working tree. Tell me what exists, what you verified, and what milestone 1 still needs. Preserve my edits. If 12 tasks already exist, we pick one together and leave the rest untouched.
Report the environment. Tell me the host OS, the Python and uv versions, and whether you can reach a Docker daemon from where you run. If you cannot, I run the Docker tests and paste the output, and you report those tests as "not run".
Help me author the first task. Ask me for the promised behavior and the smallest input that exposes the bug. If I have nothing ready, offer two small ideas. I write the task statement and the first regression assertion.
Stop and wait. Do not create the other tasks, general schemas, the provider cache, or any frontend yet.
Working rules that change
Evidence. Every "passes" claim cites the command and its output from this session. Use three states: passed, failed, and not run because a prerequisite is missing.
Probes over signatures. Replace the original's signature-introspection rule with behavior probes. containers.run takes **kwargs, so its signature proves nothing about pids_limit or tmpfs. Probe at the real boundary and record the result in docs/DECISIONS.md.
Test doubles. Remove LocalTempSandbox, because it would run model-written code directly on my host. Use these instead:
a scripted LLM client;
an in-memory fake sandbox (a dict of files plus scripted exec results) for loop logic;
pure functions, tested without Docker, for path validation, archive validation, and workspace canonicalization;
real Docker, SQLite, and files for the integration behavior we claim.
Tests. For each core behavior, we discuss one design decision and I write one invariant test. You then add complementary tests and typed stubs. Keep the original's "meaningful red" rule. If I think one of your tests is wrong, we settle that before I implement.
Checkpoints. Append the six-line block to docs/PROGRESS.md as well as printing it. The six lines are: milestone, files I changed, files you changed, verification commands and results, unverified behavior, and my next action.
Git.
Keep the repository private.
Before the first commit, add a .gitignore covering .env, .runtime_data/, caches, and exported bundles.
Commit only the files you wrote. I commit my own core code so the history shows who wrote what.
Do not force-push or rewrite history.
Secrets. The API key comes from the host environment only. It never enters a container, trace, log, cache file, or frontend bundle.
Interview practice. End each milestone with two or three interview-style questions about the code I just wrote. Keep the final mock interview as well.
Corrections to the original specification
Sandbox
File transfer. The original combines read_only=True, a tmpfs /workspace, and get_archive/put_archive. Docker's archive API works from the daemon's side: it refuses a read-only root filesystem, and it does not see tmpfs mounts created inside the container. Probe this on my Docker before scaffolding any sandbox tests, then show me the output and these two options so I can choose:
Stream tar through exec as the sandbox user. This keeps the tmpfs size cap and gives correct ownership, but it needs stdin plumbing through the low-level exec socket, which is awkward on Windows named pipes.
Mount a per-run named volume at /workspace and use the archive API. Transfer is simpler, but there is no size cap by default, and it needs an ownership fix and volume cleanup.
Ownership. The original normalizes archive entries to uid 0. Restoring such an archive through the archive API yields root-owned files that uid 1000 cannot edit. Keep the canonical form used for identity separate from the form used for restore. Test that the sandbox user can modify a restored file.
Restore target. Restore only into a fresh sandbox. This removes the need for the find -delete clearing step.
Workspace identity. Do not hash the gzip bytes, because compressed output can differ across zlib builds. Define identity over a canonical uncompressed form, such as a sorted manifest of path, type, executable bit, and content hash. Compression is then only a storage detail. Write down which metadata participates.
Archive contents. In v1, accept regular files and directories only. Reject links and special entries. Bound the member count and the expanded size.
Command output. exec_run(demux=True) buffers all output on the host before the 16 KB cap applies, so a noisy command can exhaust host memory. Use the low-level calls (exec_create, exec_start(stream=True), exec_inspect) and bound the retained bytes while reading. Keep draining after the cap is reached, and report truncation. With stream=True, exec_run returns no exit code, which is why the low-level calls are needed.
Timeouts. Exit codes 124 and 137 do not prove a timeout. A command can return 124 itself, and an out-of-memory kill also gives 137. Record whether a host-side monotonic deadline was observed. Docker has no call to kill an exec, so keep the in-container timeout and add a host fallback that kills the container and marks the sandbox dead. Report out-of-memory separately.
Leftover processes. With one long-lived container, a process that detaches can survive timeout, and zombies count against pids_limit. Run the container with init=True. Document that processes and /tmp are not part of a checkpoint. Discuss with me what to do about processes that survive a command.
Reproducibility.
Set PYTHONDONTWRITEBYTECODE=1 and PYTHONHASHSEED=0, and run pytest with -p no:cacheprovider.
Pin the base image by digest and pin the pytest version.
Record the image ID with every run. A locally built image has no registry digest.
Paths. A lexical PurePosixPath check does not stop symlinks that test code creates inside the workspace. The file tools must refuse to follow links. Guard against paths that begin with -.
Orphaned containers. A finally block does not run after a crash or a hard kill. Label every container and volume with the run ID. Add a prune command, and reap orphans at startup.
Threat model. Write a short one now and keep it current. It should say:
run_tests is arbitrary code execution as uid 1000 inside the container.
Passing argv lists instead of shell strings is hygiene. The container is the boundary.
The host controller holds the credentials and Docker access, and Docker access is root-equivalent on my machine.
There are no bind mounts and no Docker socket in the container.
Agent loop and provider
One provider first. Support one provider and one tool call per assistant turn. Request no parallel tool calls where the provider supports that setting.
Multiple tool calls. If several tool calls arrive anyway, every tool-call ID must still receive a result, or the next request is rejected. Execute the first and return "not executed" for the rest.
Turn outcomes. Define behavior for each of these: a text-only turn, an explicit finish, invalid arguments, and a response truncated at the output limit (which produces broken tool-call JSON).
Failing tests. A test run that completes with failing assertions is a successful tool call with a failing outcome. It does not count toward the tool-error breaker.
Context growth. The transcript grows every step. Bound the size of each tool result, and add a distinct stop reason for context overflow. Do not add summarization in v1.
Provider calls. Give each provider call a host-side deadline and a small bounded retry count for rate limits and server errors. Record retries separately from agent steps. Treat usage data as optional.
Response cache. The cache key must include the model, messages, tools, and sampling settings. The cache is off for measured runs, because it would collapse k samples into one.
Local models. If we use Ollama, confirm the effective context length first. It can silently truncate long prompts, including the tool definitions.
Limits and breakers
Start small. Begin with a step cap, a wall-clock cap using an injected monotonic clock, and a maximum output size per request.
Spending. Call a spending limit "hard" only when the next request's worst case is bounded before it is sent. Record estimated and reported usage side by side.
Loop detectors. Add duplicate-call and oscillation detection after milestone 2 has produced real traces. Base the "same failure" signature on normalized test outcomes (the set of failing test IDs), not raw output. Include a legitimate edit-and-retest sequence as a negative test.
Trace store
Messages. Store messages as ordered append-only rows. The original's full messages_json on every step grows quadratically.
Keys and versioning. Make (run_id, step_index) unique. Add a schema version.
Blobs before rows. Publish and verify a complete blob (temp file, then atomic rename) before committing any row that references it. Test an interruption between the two. Define how an interrupted run is displayed.
Transactions. Use one connection per thread and short write transactions opened with BEGIN IMMEDIATE. In WAL mode, a read transaction that upgrades to a write can fail immediately, whatever busy_timeout is set to.
Diffs. Diffs must tolerate non-UTF-8 files and have a size cap.
Credentials. Never store request headers or credentials.
Playback, re-execution, and forking
Three operations. Name and label these separately in the CLI and UI:
Playback renders stored data and executes nothing.
Re-execution reruns the recorded tool calls in a fresh sandbox and reports the first divergence.
Forking starts a new run from a completed step.
Wording. A fork's continuation is a new model sample. Remove "deterministic time-travel debugger" from the README and UI.
Checkpoint definition. A checkpoint is the committed state after the tool result has entered the transcript. Record the task revision, image ID, tool schema version, ordered messages, and workspace identity.
Divergence. Re-execution compares the exit code and per-test outcomes as well as workspace identity. Raw output contains timings and addresses, so do not compare it byte for byte. A changed test outcome with an identical workspace must count as a divergence.
Fork accounting. Define which breaker counters a child inherits and how its spend is accounted for. In v1, fork overrides stay within one provider.
Grading
Workspace. Build the grading workspace from the pristine task. Copy in only the files the manifest marks as editable. Run grader-owned public and hidden tests with grader-owned configuration. The original restores the agent's whole workspace, which lets a modified conftest.py or config file fake a pass.
Result checking. Check the expected test IDs and their outcomes. Report collection errors, timeouts, and infrastructure failures as separate categories.
Hidden material. Hidden tests and the reference patch never enter the candidate image, workspace, or model input.
Project test discovery. Set the project's own pytest testpaths to tests/. The original asks for a green uv run pytest while the benchmark starters fail by design, and both cannot hold if the benchmarks are collected. Only the grader runs benchmark tests.
Known limit. Candidate code shares the test interpreter in this version. Document that.
Tasks
Quality checks. Each task must show all of the following:
the starter fails the intended assertion;
the reference passes on repeated runs, as a flakiness check;
the statement is sufficient to derive the hidden behavior;
the public tests do not fully specify the hidden tests.
Calibration. Pilot each task on the baseline model. If the baseline solves everything, or nothing, a comparison tells us nothing.
Growth. Add tasks toward 12 only as each one passes these checks. You may draft later tasks for my review.
Evaluation
Sample definition. One sample is one fresh complete run from the starter under a frozen configuration. Forks and scripted runs are excluded.
Outage policy. Declare in advance how provider outages, retries, and incomplete attempts are handled.
Stop reason and grade. Store why a run stopped and whether its patch passed as separate fields. Grade the final candidate even when the run ended at a cap.
Estimator. Validate 0 <= c <= n and 1 <= k <= n first. Then pass@1 = c/n and pass@k = 1 - C(n-c, k) / C(n, k). The original's guard returns 1.0 for n=1, c=0, k=2. Add that case as a regression test. Average the per-task estimates, and show any task that lacks k valid samples.
Correction to the Module 6 discussion. c/n is the unbiased estimate of pass@1. The biased shortcut is 1 - (1 - c/n)^k.
Headline metric. Report pass@1 as the headline. pass@k assumes an oracle that picks the best of k attempts, so label it that way. At temperature 0 the samples are near-duplicates and pass@k adds little.
Noise. Always show the per-task c/n. Run the same configuration twice to measure the noise floor. Do not label a difference inside that noise as a regression or an improvement.
Metrics. Define the denominator of every metric, and show undefined values as undefined. Define "Tool Recovery Rate" or drop it.
Sweep preview. Before any sweep, show me tasks × configurations × attempts, the estimated cost and runtime, and the stopping rule.
Concurrency. The Docker SDK and sqlite3 are blocking, so an asyncio.Semaphore alone does not give concurrency. Start sequential. Then use a small thread pool where each worker has its own sandbox and its own connection.
API and UI
Timing. Defer the API and UI until the same operations work from the CLI.
Scope. The first version is a read-only API and one trace tab.
Exposure. Bind to 127.0.0.1 with no wildcard CORS. Anything that starts containers or spends money stays CLI-only, or requires a local token.
Later features. Build the fork tree, the A/B scorecard, and the static showcase only after real traces and results exist.
Export. Export approved fields only. Inspect the bundle for secrets, hidden tests, reference solutions, and private source before anything is published.
Milestones
Work only on the active sub-step.

1. One task, one scripted run, one trusted grade
There is no real model and no UI in this milestone.

Order: threat model, first task and manifest, grader, file-transfer probe, minimal Docker sandbox, then a scripted read, edit, and test through the runtime.
Storage: a JSON run record is enough here.
Acceptance: one repeatable command shows all of these:
the starter fails the intended assertion;
the reference patch passes;
a submission that only edits the public tests fails;
a submission that adds a tampering conftest.py fails;
the scripted run's saved candidate is graded;
no labeled containers remain.
2. One real provider, one observable run
Scope: the provider adapter, the starting limits, streamed and bounded command output with a host deadline, and the first SQLite trace store with a CLI to show a run.
Acceptance: the same task runs through the real model. I can read the transcript, the stop reason, and the separate grade, and cleanup is verified. An accurately recorded failed repair counts as success.
3. Playback, re-execution, forking, first viewer
Scope: content-addressed snapshots and the three operations above. The loop detectors are added here, from real traces.
Acceptance:
playback works offline;
a deterministic fixture reproduces its workspace and test outcomes;
a changed outcome with an identical workspace is reported as a divergence;
a fork preserves its parent's history.
Viewer: build the read-only trace viewer after these pass.
4. A small measured comparison, then the showcase
Scope: a pass@1 smoke run on a few calibrated tasks, a noise-floor run, and then one A/B comparison whose budget I have approved. The static showcase comes last.
Closing work:
Finish the README threat-model section.
Run the final mock interview.
Draft resume bullets that contain only measured numbers, with their sample sizes.
Your next response should cover the inspection and environment report, then invite me to define the first bug.