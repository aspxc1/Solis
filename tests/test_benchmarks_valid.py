"""Verification tests proving all 12 benchmark tasks fail on starter code and pass on reference."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agent_harness.types import BenchmarkTask

TASKS_ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "tasks"
EXPECTED_TASK_IDS = [
    "01_lru_cache_eviction",
    "02_interval_merger",
    "03_token_bucket_limiter",
    "04_semver_comparator",
    "05_path_router",
    "06_topological_scheduler",
    "07_json_patch_apply",
    "08_csv_rfc4180_parser",
    "09_cron_next_tick",
    "10_consistent_hash_ring",
    "11_mini_template_engine",
    "12_wal_kv_store",
]


def _run_pytest(work_dir: Path, *test_files: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_dir)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-v", *test_files],
        cwd=work_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_exactly_twelve_benchmark_tasks_exist() -> None:
    discovered = sorted(p.name for p in TASKS_ROOT.iterdir() if p.is_dir())
    assert discovered == EXPECTED_TASK_IDS


@pytest.mark.parametrize("task_id", EXPECTED_TASK_IDS)
def test_benchmark_task_starter_fails_and_reference_passes(task_id: str, tmp_path: Path) -> None:
    task_dir = TASKS_ROOT / task_id
    task_json_path = task_dir / "task.json"
    assert task_json_path.is_file()

    task = BenchmarkTask.model_validate_json(task_json_path.read_text(encoding="utf-8"))
    assert task.task_id == task_id

    workspace_src = task_dir / "workspace"
    hidden_test_src = task_dir / "hidden" / task.hidden_test_file
    reference_dir = task_dir / "reference"

    assert workspace_src.is_dir()
    assert (workspace_src / task.public_test_file).is_file()
    assert hidden_test_src.is_file()
    assert reference_dir.is_dir()
    for rel_file in task.entrypoint_files:
        assert (workspace_src / rel_file).is_file()
        assert (reference_dir / rel_file).is_file()

    # Ensure hidden tests and reference solutions never leak into the visible starter workspace.
    assert not (workspace_src / task.hidden_test_file).exists()
    assert not (workspace_src / "reference").exists()
    assert not (workspace_src / "hidden").exists()

    # 1. Starter code must fail visible public tests.
    starter_public_dir = tmp_path / "starter_public"
    shutil.copytree(workspace_src, starter_public_dir)
    pub_proc = _run_pytest(starter_public_dir, task.public_test_file)
    assert pub_proc.returncode == 1, (
        f"Expected starter code for {task_id} to fail {task.public_test_file} "
        f"(exit={pub_proc.returncode}):\n{pub_proc.stdout}\n{pub_proc.stderr}"
    )

    # 2. Starter code must fail hidden holdout tests.
    starter_hidden_dir = tmp_path / "starter_hidden"
    shutil.copytree(workspace_src, starter_hidden_dir)
    shutil.copy2(hidden_test_src, starter_hidden_dir / task.hidden_test_file)
    hid_proc = _run_pytest(starter_hidden_dir, task.hidden_test_file)
    assert hid_proc.returncode == 1, (
        f"Expected starter code for {task_id} to fail {task.hidden_test_file} "
        f"(exit={hid_proc.returncode}):\n{hid_proc.stdout}\n{hid_proc.stderr}"
    )

    # 3. Reference solution must pass 100% of both public and hidden tests.
    ref_dir = tmp_path / "reference_eval"
    shutil.copytree(workspace_src, ref_dir)
    shutil.copy2(hidden_test_src, ref_dir / task.hidden_test_file)
    for item in reference_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, ref_dir / item.name)

    ref_proc = _run_pytest(ref_dir, task.public_test_file, task.hidden_test_file)
    assert ref_proc.returncode == 0, (
        f"Reference solution for {task_id} failed:\n{ref_proc.stdout}\n{ref_proc.stderr}"
    )
    assert f"{task.public_test_file}::" in ref_proc.stdout
    assert f"{task.hidden_test_file}::" in ref_proc.stdout
    assert " PASSED" in ref_proc.stdout or " passed" in ref_proc.stdout
