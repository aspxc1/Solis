from __future__ import annotations

import uuid

import docker
import pytest

from agent_harness.runtime.paths import UnsafeArchiveError, UnsafePathError
from agent_harness.runtime.sandbox import (
    MANAGED_LABEL_KEY,
    RUN_ID_LABEL_KEY,
    SEARCH_MAX_LINE_CHARS,
    DockerSandbox,
    InMemoryFakeSandbox,
    SandboxConfig,
    SandboxError,
    SandboxNotStartedError,
    _collect_bounded_stream,
    format_numbered_lines,
    parse_cgroup_oom_kill_count,
    prune_orphans,
)
from agent_harness.types import ExecResult


def test_format_numbered_lines() -> None:
    assert format_numbered_lines("") == ""
    assert format_numbered_lines("alpha\nbeta\ngamma") == "1: alpha\n2: beta\n3: gamma"
    assert (
        format_numbered_lines("alpha\nbeta\ngamma\ndelta", start_line=2, end_line=3)
        == "2: beta\n3: gamma"
    )
    assert format_numbered_lines("alpha\nbeta", start_line=5, end_line=10) == ""
    for start_line, end_line in ((0, None), (None, 0), (3, 2)):
        with pytest.raises(ValueError):
            format_numbered_lines("a\nb\nc", start_line=start_line, end_line=end_line)


def test_fake_sandbox_requires_start() -> None:
    sb = InMemoryFakeSandbox(initial_files={"a.py": b"print(1)\n"})

    for call in (
        lambda: sb.seed_files({"b.py": b"x"}),
        lambda: sb.export_files(),
        lambda: sb.read_file("a.py"),
        lambda: sb.write_file("a.py", "y"),
        lambda: sb.list_files("."),
        lambda: sb.exec(["pytest"]),
    ):
        with pytest.raises(SandboxNotStartedError):
            call()

    sb.start()
    sb.close()
    sb.close()

    with pytest.raises(SandboxNotStartedError):
        sb.read_file("a.py")


def test_fake_sandbox_file_lifecycle() -> None:
    with InMemoryFakeSandbox(initial_files={"./src/app.py": b"a = 1\nb = 2\n"}) as sb:
        assert sb.image_id == "fake-sandbox:test"
        assert sb.list_files(".") == ["src/app.py"]
        assert sb.read_file("src/app.py") == "1: a = 1\n2: b = 2"
        assert sb.read_file("src/app.py", start_line=2, end_line=2) == "2: b = 2"

        sb.seed_files({"tests/test_app.py": b"def test_ok(): assert True\n"})
        sb.write_file("src/app.py", "a = 10\nb = 20\n")

        assert sb.list_files(".") == ["src/app.py", "tests/test_app.py"]
        assert sb.list_files("src") == ["src/app.py"]

        exported = sb.export_files()
        assert exported == {
            "src/app.py": b"a = 10\nb = 20\n",
            "tests/test_app.py": b"def test_ok(): assert True\n",
        }
        exported["src/app.py"] = b"mutated"
        assert sb.read_file("src/app.py", start_line=1, end_line=1) == "1: a = 10"

        with pytest.raises(FileNotFoundError):
            sb.read_file("missing.py")

        sb.delete_file("tests/test_app.py")
        assert sb.list_files(".") == ["src/app.py"]
        sb.delete_file("tests/test_app.py")
        with pytest.raises(UnsafePathError):
            sb.delete_file("../escape.py")


def test_fake_sandbox_rejects_unsafe_paths() -> None:
    bad_path = "../escape.py"
    with InMemoryFakeSandbox() as sb:
        with pytest.raises(UnsafePathError):
            sb.read_file(bad_path)
        with pytest.raises(UnsafePathError):
            sb.write_file(bad_path, "evil")
        with pytest.raises(UnsafePathError):
            sb.list_files(bad_path)
        with pytest.raises(UnsafePathError):
            sb.seed_files({bad_path: b"evil"})


def test_fake_sandbox_exec_queue_and_handler() -> None:
    queued = ExecResult(exit_code=1, stdout="1 failed\n")
    with InMemoryFakeSandbox(exec_results=[queued]) as sb:
        with pytest.raises(ValueError):
            sb.exec([])

        res = sb.exec(["python", "-m", "pytest"])
        assert res == queued
        assert sb.exec_history == [["python", "-m", "pytest"]]

        with pytest.raises(SandboxError):
            sb.exec(["python", "-m", "pytest"])

    with InMemoryFakeSandbox(
        exec_handler=lambda argv, timeout_s: ExecResult(
            exit_code=0,
            stdout=f"{' '.join(argv)}@{timeout_s}",
        )
    ) as sb:
        handled = sb.exec(["echo", "hi"], timeout_s=5.0)
        assert handled.stdout == "echo hi@5.0"
        assert sb.exec_history == [["echo", "hi"]]


@pytest.mark.docker
def test_docker_sandbox_lifecycle_and_uid1000_editability() -> None:
    run_id = f"test-life-{uuid.uuid4().hex[:8]}"
    docker_client = docker.from_env()
    try:
        with DockerSandbox(run_id=run_id, client=docker_client) as sb:
            assert sb.image_id is not None
            assert sb.image_id.startswith("sha256:")

            sb.seed_files({"src/app.py": b"x = 1\ny = 2\n"})
            assert sb.read_file("src/app.py") == "1: x = 1\n2: y = 2"
            assert sb.read_file("src/app.py", start_line=2, end_line=2) == "2: y = 2"

            sb.write_file("src/app.py", "x = 10\ny = 20\n")
            res = sb.exec(
                [
                    "python",
                    "-c",
                    "p='/workspace/src/app.py'\n"
                    "open(p, 'a', encoding='utf-8').write('z = 30\\n')",
                ]
            )
            assert res.exit_code == 0, res.stderr

            assert sb.list_files(".") == ["src/app.py"]
            exported = sb.export_files()
            assert exported == {"src/app.py": b"x = 10\ny = 20\nz = 30\n"}

            sb.delete_file("src/app.py")
            assert sb.list_files(".") == []
            sb.delete_file("src/app.py")

        assert (
            docker_client.containers.list(
                all=True, filters={"label": f"{RUN_ID_LABEL_KEY}={run_id}"}
            )
            == []
        )
        assert (
            docker_client.volumes.list(filters={"label": f"{RUN_ID_LABEL_KEY}={run_id}"})
            == []
        )
    finally:
        prune_orphans(docker_client, run_id=run_id)


@pytest.mark.docker
def test_docker_sandbox_hardening_invariants() -> None:
    run_id = f"test-sec-{uuid.uuid4().hex[:8]}"
    docker_client = docker.from_env()
    try:
        with DockerSandbox(run_id=run_id, client=docker_client) as sb:
            uid_res = sb.exec(["python", "-c", "import os; print(os.getuid(), os.getgid())"])
            assert uid_res.exit_code == 0
            assert uid_res.stdout.strip() == "1000 1000"

            for target in ("/usr/evil.txt", "/home/sandbox/evil.txt"):
                ro_res = sb.exec(
                    ["python", "-c", f"open({target!r}, 'w').write('x')"]
                )
                assert ro_res.exit_code != 0

            tmp_script = sb.exec(
                [
                    "python",
                    "-c",
                    "import os; p='/tmp/probe.sh'; "
                    "open(p, 'w').write('#!/bin/sh\\necho hi\\n'); os.chmod(p, 0o755)",
                ]
            )
            assert tmp_script.exit_code == 0
            exec_tmp = sb.exec(["/tmp/probe.sh"])
            assert exec_tmp.exit_code != 0

            net_res = sb.exec(
                [
                    "python",
                    "-c",
                    "import socket; s=socket.create_connection(('1.1.1.1', 80), timeout=1)",
                ]
            )
            assert net_res.exit_code != 0

            containers = docker_client.containers.list(
                all=True, filters={"label": f"{RUN_ID_LABEL_KEY}={run_id}"}
            )
            assert len(containers) == 1
            attrs = containers[0].attrs
            host_cfg = attrs["HostConfig"]
            assert host_cfg["Init"] is True
            assert host_cfg["NetworkMode"] == "none"
            assert host_cfg["ReadonlyRootfs"] is True
            assert not host_cfg.get("Binds")
            assert attrs["Config"]["Labels"][MANAGED_LABEL_KEY] == "true"
            assert attrs["Config"]["Labels"][RUN_ID_LABEL_KEY] == run_id

            volumes = docker_client.volumes.list(
                filters={"label": f"{RUN_ID_LABEL_KEY}={run_id}"}
            )
            assert len(volumes) == 1
            vol_labels = volumes[0].attrs["Labels"]
            assert vol_labels[MANAGED_LABEL_KEY] == "true"
            assert vol_labels[RUN_ID_LABEL_KEY] == run_id
    finally:
        prune_orphans(docker_client, run_id=run_id)


@pytest.mark.docker
def test_docker_sandbox_refuses_symlinks() -> None:
    run_id = f"test-sym-{uuid.uuid4().hex[:8]}"
    docker_client = docker.from_env()
    try:
        with DockerSandbox(run_id=run_id, client=docker_client) as sb:
            plant = sb.exec(
                [
                    "python",
                    "-c",
                    "import os; "
                    "os.symlink('/etc/passwd', '/workspace/leak.txt'); "
                    "os.symlink('/tmp', '/workspace/linkdir'); "
                    "os.symlink('/workspace', '/workspace/loop')",
                ]
            )
            assert plant.exit_code == 0

            with pytest.raises(UnsafePathError):
                sb.read_file("leak.txt")
            with pytest.raises(UnsafePathError):
                sb.write_file("linkdir/pwn.py", "bad")
            with pytest.raises(UnsafePathError):
                sb.list_files("linkdir")

            check_tmp = sb.exec(
                ["python", "-c", "import os; print(os.path.exists('/tmp/pwn.py'))"]
            )
            assert check_tmp.exit_code == 0
            assert check_tmp.stdout.strip() == "False"

            assert sb.list_files(".") == []
            with pytest.raises(UnsafeArchiveError):
                sb.export_files()
    finally:
        prune_orphans(docker_client, run_id=run_id)


@pytest.mark.docker
def test_docker_sandbox_soft_timeout_keeps_container_alive() -> None:
    run_id = f"test-to-{uuid.uuid4().hex[:8]}"
    docker_client = docker.from_env()
    try:
        with DockerSandbox(run_id=run_id, client=docker_client) as sb:
            res = sb.exec(["python", "-c", "import time; time.sleep(30)"], timeout_s=1.0)
            assert res.timed_out is True
            assert res.exit_code == 124
            assert res.duration_ms < 5_000

            after = sb.exec(["python", "-c", "print('still alive')"])
            assert after.exit_code == 0
            assert after.stdout.strip() == "still alive"
    finally:
        prune_orphans(docker_client, run_id=run_id)


def test_parse_cgroup_oom_kill_count() -> None:
    assert parse_cgroup_oom_kill_count("low 0\noom 1\noom_kill 2\n") == 2
    assert parse_cgroup_oom_kill_count("oom_kill 0\n") == 0
    assert parse_cgroup_oom_kill_count("low 0\n") is None
    assert parse_cgroup_oom_kill_count("oom_kill not_an_int\n") is None


def test_collect_bounded_stream_caps_bytes_and_drains_remaining() -> None:
    drained = False

    def _chunks() -> object:
        nonlocal drained
        yield (b"abcd", None)
        yield (b"efghij", b"123")
        yield (b"more_stdout", b"456789")
        drained = True

    out, err, out_trunc, err_trunc = _collect_bounded_stream(
        _chunks(), max_output_bytes=6  # type: ignore[arg-type]
    )
    assert drained is True
    assert out == b"abcdef"
    assert err == b"123456"
    assert out_trunc is True
    assert err_trunc is True

    exact_out, exact_err, exact_out_trunc, exact_err_trunc = _collect_bounded_stream(
        [(b"123456", b"ab")],
        max_output_bytes=6,
    )
    assert exact_out == b"123456"
    assert exact_err == b"ab"
    assert exact_out_trunc is False
    assert exact_err_trunc is False

    full_out, full_err, full_out_trunc, full_err_trunc = _collect_bounded_stream(
        [(b"a" * 100, b"b" * 50)],
        max_output_bytes=None,
    )
    assert full_out == b"a" * 100
    assert full_err == b"b" * 50
    assert full_out_trunc is False
    assert full_err_trunc is False


@pytest.mark.docker
def test_docker_sandbox_streams_and_caps_noisy_output() -> None:
    run_id = f"test-cap-{uuid.uuid4().hex[:8]}"
    docker_client = docker.from_env()
    try:
        cfg = SandboxConfig(max_output_bytes=1024)
        with DockerSandbox(run_id=run_id, config=cfg, client=docker_client) as sb:
            res = sb.exec(
                [
                    "python",
                    "-c",
                    "import sys; "
                    "sys.stdout.write('A' * 200000); sys.stdout.flush(); "
                    "sys.stderr.write('B' * 200000); sys.stderr.flush()",
                ]
            )
            assert res.exit_code == 0
            assert res.stdout_truncated is True
            assert res.stderr_truncated is True
            assert len(res.stdout) == 1024
            assert len(res.stderr) == 1024

            big_payload = ("line_data\n" * 410).strip()
            assert len(big_payload) > 4000
            sb.write_file("large.txt", big_payload)
            numbered = sb.read_file("large.txt")
            assert numbered.startswith("1: line_data")
            assert numbered.endswith("410: line_data")
    finally:
        prune_orphans(docker_client, run_id=run_id)


@pytest.mark.docker
def test_docker_sandbox_detects_child_oom_via_cgroup_events() -> None:
    run_id = f"test-oom-{uuid.uuid4().hex[:8]}"
    docker_client = docker.from_env()
    try:
        cfg = SandboxConfig(mem_limit="64m", memswap_limit="64m")
        with DockerSandbox(run_id=run_id, config=cfg, client=docker_client) as sb:
            res = sb.exec(
                [
                    "python",
                    "-c",
                    "chunks = [bytearray(b'x' * (1024 * 1024)) for _ in range(128)]",
                ]
            )
            assert res.oom_killed is True
            assert res.timed_out is False
            assert res.exit_code == 137

            after = sb.exec(["python", "-c", "print('alive')"])
            assert after.exit_code == 0
            assert after.oom_killed is False
            assert after.stdout.strip() == "alive"
    finally:
        prune_orphans(docker_client, run_id=run_id)


@pytest.mark.docker
def test_prune_orphans_removes_leaked_container_and_volume() -> None:
    run_id = f"test-prune-{uuid.uuid4().hex[:8]}"
    docker_client = docker.from_env()
    sb = DockerSandbox(run_id=run_id, client=docker_client)
    try:
        sb.start()
        assert (
            len(
                docker_client.containers.list(
                    all=True, filters={"label": f"{RUN_ID_LABEL_KEY}={run_id}"}
                )
            )
            == 1
        )
        assert (
            len(
                docker_client.volumes.list(
                    filters={"label": f"{RUN_ID_LABEL_KEY}={run_id}"}
                )
            )
            == 1
        )

        removed_containers, removed_volumes = prune_orphans(
            docker_client, run_id=run_id
        )
        assert (removed_containers, removed_volumes) == (1, 1)
        assert (
            docker_client.containers.list(
                all=True, filters={"label": f"{RUN_ID_LABEL_KEY}={run_id}"}
            )
            == []
        )
        assert (
            docker_client.volumes.list(
                filters={"label": f"{RUN_ID_LABEL_KEY}={run_id}"}
            )
            == []
        )
    finally:
        prune_orphans(docker_client, run_id=run_id)


def test_fake_sandbox_read_bytes_preserves_raw_content() -> None:
    raw = b"alpha\r\nbeta\r\n"
    with InMemoryFakeSandbox(initial_files={"note.txt": raw}) as sb:
        assert sb.read_bytes("note.txt") == raw
        with pytest.raises(FileNotFoundError):
            sb.read_bytes("missing.txt")
        with pytest.raises(UnsafePathError):
            sb.read_bytes("../escape.txt")


def test_fake_sandbox_search_files() -> None:
    long_line = "needle " + ("x" * (SEARCH_MAX_LINE_CHARS + 50))
    initial = {
        "a.py": b"foo = 1\nother = 2\n",
        "sub/b.py": b"bar = 3\n",
        "sub/c.txt": b"foo in text\n",
        "sub/long.py": f"{long_line}\n".encode(),
        "sub/bin.dat": b"foo\x00bar",
        "__pycache__/cached.py": b"foo cached\n",
        ".pytest_cache/state": b"foo state\n",
    }
    with InMemoryFakeSandbox(initial_files=initial) as sb:
        matches, truncated = sb.search_files("foo|bar")
        assert truncated is False
        assert matches == [
            "a.py:1:foo = 1",
            "sub/b.py:1:bar = 3",
            "sub/c.txt:1:foo in text",
        ]

        sub_matches, sub_trunc = sb.search_files("foo|bar", path="sub", glob="*.py")
        assert sub_trunc is False
        assert sub_matches == ["sub/b.py:1:bar = 3"]

        file_matches, file_trunc = sb.search_files("foo", path="a.py")
        assert file_trunc is False
        assert file_matches == ["a.py:1:foo = 1"]

        long_matches, long_trunc = sb.search_files("needle")
        assert long_trunc is False
        assert len(long_matches) == 1
        assert long_matches[0].startswith("sub/long.py:1:")
        assert long_matches[0].endswith("...")
        assert len(long_matches[0]) <= len("sub/long.py:1:") + SEARCH_MAX_LINE_CHARS + 3

        capped, cap_trunc = sb.search_files("foo|bar", max_results=2)
        assert cap_trunc is True
        assert len(capped) == 2

        empty, empty_trunc = sb.search_files("no_such_token")
        assert (empty, empty_trunc) == ([], False)

        with pytest.raises(ValueError):
            sb.search_files("[unclosed")
        with pytest.raises(FileNotFoundError):
            sb.search_files("foo", path="missing_dir")
        with pytest.raises(UnsafePathError):
            sb.search_files("foo", path="../escape")
        with pytest.raises(UnsafePathError):
            sb.search_files("foo", glob="-e")


@pytest.mark.docker
def test_docker_sandbox_search_files_ripgrep() -> None:
    run_id = f"test-rg-{uuid.uuid4().hex[:8]}"
    docker_client = docker.from_env()
    try:
        with DockerSandbox(run_id=run_id, client=docker_client) as sb:
            sb.seed_files(
                {
                    "a.py": b"foo = 1\n",
                    "sub/b.py": b"bar = 2\n",
                    "sub/c.txt": b"foo text\n",
                    "__pycache__/cached.py": b"foo cached\n",
                }
            )
            matches, truncated = sb.search_files("foo|bar")
            assert truncated is False
            assert matches == [
                "a.py:1:foo = 1",
                "sub/b.py:1:bar = 2",
                "sub/c.txt:1:foo text",
            ]

            filtered, f_trunc = sb.search_files("foo|bar", path="sub", glob="*.py")
            assert f_trunc is False
            assert filtered == ["sub/b.py:1:bar = 2"]

            capped, c_trunc = sb.search_files("foo|bar", max_results=2)
            assert c_trunc is True
            assert len(capped) == 2

            empty, e_trunc = sb.search_files("absent_token")
            assert (empty, e_trunc) == ([], False)

            with pytest.raises(ValueError):
                sb.search_files("[unclosed")

            plant = sb.exec(
                ["python", "-c", "import os; os.symlink('/etc/passwd', '/workspace/sym')"]
            )
            assert plant.exit_code == 0
            with pytest.raises(UnsafePathError):
                sb.search_files("root", path="sym")
    finally:
        prune_orphans(docker_client, run_id=run_id)


@pytest.mark.docker
def test_docker_sandbox_install_packages_preserves_workspace_and_cleans_up() -> None:
    run_id = f"test-pkg-{uuid.uuid4().hex[:8]}"
    docker_client = docker.from_env()
    try:
        with DockerSandbox(run_id=run_id, client=docker_client) as sb:
            base_image_id = sb.image_id
            sb.write_file("note.txt", "keep me\n")

            new_image_id = sb.install_packages(["six"], manager="pip")
            assert new_image_id != base_image_id
            assert sb.image_id == new_image_id
            assert sb.read_bytes("note.txt") == b"keep me\n"

            check = sb.exec(["python", "-c", "import six; print(six.__version__)"])
            assert check.exit_code == 0
            assert check.stdout.strip() != ""

            net_check = sb.exec(
                [
                    "python",
                    "-c",
                    (
                        "import socket; "
                        "s = socket.socket(); "
                        "s.settimeout(2); "
                        "s.connect(('1.1.1.1', 80))"
                    ),
                ]
            )
            assert net_check.exit_code != 0

            with pytest.raises(SandboxError):
                sb.install_packages(
                    ["definitely-nonexistent-agent-harness-pkg-xyz"],
                    manager="pip",
                )
            still_alive = sb.exec(["python", "-c", "print('alive')"])
            assert still_alive.exit_code == 0
            assert still_alive.stdout.strip() == "alive"
            assert sb.read_bytes("note.txt") == b"keep me\n"

        assert (
            docker_client.containers.list(
                all=True, filters={"label": f"{RUN_ID_LABEL_KEY}={run_id}"}
            )
            == []
        )
        assert (
            docker_client.volumes.list(
                filters={"label": f"{RUN_ID_LABEL_KEY}={run_id}"}
            )
            == []
        )
        assert (
            docker_client.images.list(
                filters={"label": f"{RUN_ID_LABEL_KEY}={run_id}"}
            )
            == []
        )
    finally:
        prune_orphans(docker_client, run_id=run_id)


def test_docker_sandbox_install_packages_keeps_old_container_when_spawn_fails() -> None:
    class _FakeRemovable:
        def __init__(self) -> None:
            self.removed = False

        def remove(self, *, force: bool = False) -> None:
            self.removed = True

    class _FakeImage:
        def __init__(self, image_id: str) -> None:
            self.id = image_id

    old_container = _FakeRemovable()
    volume = _FakeRemovable()
    spawn_calls: list[tuple[str, str]] = []
    removed_images: list[str] = []

    class _FakeContainers:
        def run(self, image_ref: str, *, name: str, **kwargs: object) -> _FakeRemovable:
            spawn_calls.append((image_ref, name))
            if len(spawn_calls) == 2:
                raise RuntimeError("spawn boom")
            return old_container

    class _FakeVolumes:
        def create(self, *, name: str, labels: dict[str, str]) -> _FakeRemovable:
            return volume

    class _FakeImages:
        def get(self, name: str) -> _FakeImage:
            return _FakeImage("sha256:base")

        def build(self, **kwargs: object) -> tuple[_FakeImage, list[object]]:
            return _FakeImage("sha256:new1"), []

        def remove(self, *, image: str, force: bool = False) -> None:
            removed_images.append(image)

        def list(self, *, filters: dict[str, object]) -> list[_FakeImage]:
            return []

    class _FakeClient:
        containers = _FakeContainers()
        volumes = _FakeVolumes()
        images = _FakeImages()

    sb = DockerSandbox(run_id="spawn-fail", client=_FakeClient())
    sb.start()
    assert sb.image_id == "sha256:base"
    assert spawn_calls[0][1] == "agent-harness-ctr-spawn-fail-0"

    with pytest.raises(SandboxError, match="spawn boom"):
        sb.install_packages(["six"])

    assert spawn_calls[1] == ("sha256:new1", "agent-harness-ctr-spawn-fail-1")
    assert old_container.removed is False
    assert sb._container is old_container
    assert sb.image_id == "sha256:base"
    assert sb._started is True

    sb.close()
    assert old_container.removed is True
    assert volume.removed is True
    assert "sha256:new1" in removed_images
