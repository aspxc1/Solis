from __future__ import annotations

import io
import tarfile
import uuid

import docker
import pytest

from solis.runtime import sandbox as sandbox_mod
from solis.runtime.sandbox import (
    MANAGED_LABEL_KEY,
    RUN_ID_LABEL_KEY,
    DockerSandbox,
    SandboxConfig,
    SandboxError,
    _collect_bounded_stream,
    format_numbered_lines,
    parse_cgroup_oom_kill_count,
    prune_orphans,
)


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

            exported = sb.export_files()
            assert exported == {"src/app.py": b"x = 10\ny = 20\nz = 30\n"}
            assert sb.export_files(["src/app.py"]) == exported
            hashes = sb.file_hashes()
            assert list(hashes.keys()) == ["src/app.py"]

            sb.delete_file("src/app.py")
            assert sb.export_files() == {}
            assert sb.file_hashes() == {}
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
def test_docker_sandbox_skips_symlinks_on_export() -> None:
    run_id = f"test-sym-{uuid.uuid4().hex[:8]}"
    docker_client = docker.from_env()
    try:
        with DockerSandbox(run_id=run_id, client=docker_client) as sb:
            sb.seed_files({"ok.txt": b"hi\n"}, symlinks={"alias.txt": "ok.txt"})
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

            assert sb.read_file("alias.txt") == "1: hi"
            sb.write_file("alias.txt", "updated\n")
            assert sb.export_files() == {"ok.txt": b"updated\n"}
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
                    ["definitely-nonexistent-solis-pkg-xyz"],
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
    assert spawn_calls[0][1] == "solis-ctr-spawn-fail-0"

    with pytest.raises(SandboxError, match="spawn boom"):
        sb.install_packages(["six"])

    assert spawn_calls[1] == ("sha256:new1", "solis-ctr-spawn-fail-1")
    assert old_container.removed is False
    assert sb._container is old_container
    assert sb.image_id == "sha256:base"
    assert sb._started is True

    sb.close()
    assert old_container.removed is True
    assert volume.removed is True
    assert "sha256:new1" in removed_images


def test_docker_sandbox_export_files_skips_symlinks_and_enforces_caps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _make_tar(entries: list[tuple[str, bytes, bytes]]) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for name, tar_type, payload in entries:
                info = tarfile.TarInfo(name=name)
                info.type = tar_type
                if tar_type == tarfile.SYMTYPE:
                    info.linkname = payload.decode("utf-8")
                    tf.addfile(info)
                else:
                    info.size = len(payload)
                    tf.addfile(info, io.BytesIO(payload))
        return buf.getvalue()

    class _FakeAPI:
        def __init__(self, tar_bytes: bytes) -> None:
            self._tar_bytes = tar_bytes
            self.cmds: list[list[str]] = []

        def exec_create(self, container_id: str, **kwargs: object) -> dict[str, str]:
            cmd = kwargs["cmd"]
            assert isinstance(cmd, list)
            self.cmds.append([str(part) for part in cmd])
            return {"Id": "exec-1"}

        def exec_start(
            self, exec_id: str, *, stream: bool, demux: bool
        ) -> list[tuple[bytes, bytes]]:
            return [(self._tar_bytes, b"")]

        def exec_inspect(self, exec_id: str) -> dict[str, int]:
            return {"ExitCode": 0}

    class _FakeClient:
        def __init__(self, api: _FakeAPI) -> None:
            self.api = api

    class _FakeContainer:
        id = "ctr-export"

    sb = DockerSandbox(run_id="export-unit")
    api = _FakeAPI(
        _make_tar(
            [
                ("ok.py", tarfile.REGTYPE, b"x = 1\n"),
                ("link", tarfile.SYMTYPE, b"/etc/passwd"),
            ]
        )
    )
    sb._client = _FakeClient(api)
    sb._container = _FakeContainer()
    sb._started = True

    assert sb.export_files([]) == {}
    assert api.cmds == []

    assert sb.export_files() == {"ok.py": b"x = 1\n"}
    assert sb.export_files(["ok.py"]) == {"ok.py": b"x = 1\n"}
    assert api.cmds[-1][-1] == "ok.py"

    monkeypatch.setattr(sandbox_mod, "MAX_WORKSPACE_BYTES", 4)
    with pytest.raises(SandboxError, match="MB limit"):
        sb.export_files()

    monkeypatch.setattr(sandbox_mod, "MAX_WORKSPACE_BYTES", 1024 * 1024)
    monkeypatch.setattr(sandbox_mod, "MAX_WORKSPACE_FILES", 1)
    api._tar_bytes = _make_tar(
        [
            ("a.py", tarfile.REGTYPE, b"a"),
            ("b.py", tarfile.REGTYPE, b"b"),
        ]
    )
    with pytest.raises(SandboxError, match="files limit"):
        sb.export_files()


def test_docker_sandbox_file_hashes_and_limit() -> None:
    responses: list[tuple[bytes, bytes, int]] = [
        (b'{"a.py": "abc123"}', b"", 0),
        (b"", b"", 13),
    ]
    recorded_cmds: list[list[str]] = []

    class _FakeAPI:
        def exec_create(self, container_id: str, **kwargs: object) -> dict[str, str]:
            cmd = kwargs["cmd"]
            assert isinstance(cmd, list)
            recorded_cmds.append([str(part) for part in cmd])
            return {"Id": f"exec-{len(recorded_cmds)}"}

        def exec_start(
            self, exec_id: str, *, stream: bool, demux: bool
        ) -> list[tuple[bytes, bytes]]:
            stdout, stderr, _ = responses[int(exec_id.split("-")[1]) - 1]
            return [(stdout, stderr)]

        def exec_inspect(self, exec_id: str) -> dict[str, int]:
            _, _, code = responses[int(exec_id.split("-")[1]) - 1]
            return {"ExitCode": code}

    class _FakeClient:
        def __init__(self) -> None:
            self.api = _FakeAPI()

    class _FakeContainer:
        id = "ctr-hash"

    sb = DockerSandbox(run_id="hash-unit")
    sb._client = _FakeClient()
    sb._container = _FakeContainer()
    sb._started = True

    assert sb.file_hashes(skip_dirs={"__pycache__", ".venv"}) == {"a.py": "abc123"}
    assert recorded_cmds[0][-2:] == [".venv", "__pycache__"]

    with pytest.raises(SandboxError, match="files limit"):
        sb.file_hashes()


def test_docker_sandbox_seed_files_packs_symlinks() -> None:
    captured: list[bytes] = []

    class _FakeContainer:
        def put_archive(self, path: str, data: bytes) -> bool:
            assert path == "/workspace"
            captured.append(data)
            return True

    sb = DockerSandbox(run_id="seed-sym-unit")
    sb._client = object()
    sb._container = _FakeContainer()
    sb._started = True

    sb.seed_files({"docs/README.md": b"hi\n"}, symlinks={"README.md": "docs/README.md"})
    assert len(captured) == 1
    with tarfile.open(fileobj=io.BytesIO(captured[0]), mode="r:") as tf:
        members = {m.name: m for m in tf.getmembers()}
    assert members["docs"].isdir()
    assert members["docs/README.md"].isreg()
    assert members["README.md"].issym()
    assert members["README.md"].linkname == "docs/README.md"
