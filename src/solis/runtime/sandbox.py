from __future__ import annotations

import base64
import io
import json
import tarfile
import threading
import time
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Protocol, Self

import docker
from docker.errors import APIError, BuildError, NotFound
from docker.types import Mount

from solis.runtime.packages import (
    PackageManager,
    render_package_dockerfile,
    validate_package_specs,
)
from solis.runtime.paths import (
    MAX_WORKSPACE_BYTES,
    MAX_WORKSPACE_FILES,
    UnsafePathError,
    normalize_workspace_path,
)
from solis.types import ExecResult

DEFAULT_IMAGE = "solis-sandbox:latest"
WORKSPACE_DIR = "/workspace"
MANAGED_LABEL_KEY = "solis.managed"
RUN_ID_LABEL_KEY = "solis.run_id"
SANDBOX_UID = 1000
SANDBOX_GID = 1000

_EXIT_NOT_FOUND = 11
_EXIT_WRONG_TYPE = 12
_EXIT_LIMIT_EXCEEDED = 13
_EXPORT_BATCH_SIZE = 500
_HARD_TIMEOUT_GRACE_S = 5.0
_BUILD_ERROR_MAX_CHARS = 600

_RESOLVE_PATH_SNIPPET = """
import os, sys
root, rel = sys.argv[1], sys.argv[2]
cur = root if rel == "." else os.path.join(root, rel)
"""

_READ_FILE_SCRIPT = _RESOLVE_PATH_SNIPPET + """
import base64
if not os.path.exists(cur):
    sys.exit(11)
if os.path.isdir(cur):
    sys.exit(12)
with open(cur, "rb") as f:
    sys.stdout.write(base64.b64encode(f.read()).decode("ascii"))
"""

_WRITE_FILE_SCRIPT = _RESOLVE_PATH_SNIPPET + """
import base64
payload = sys.argv[3]
if os.path.isdir(cur):
    sys.exit(12)
parent = os.path.dirname(cur)
if parent:
    os.makedirs(parent, exist_ok=True)
with open(cur, "wb") as f:
    f.write(base64.b64decode(payload))
"""

_DELETE_FILE_SCRIPT = _RESOLVE_PATH_SNIPPET + """
if not os.path.lexists(cur):
    sys.exit(0)
if not os.path.islink(cur) and os.path.isdir(cur):
    sys.exit(12)
os.unlink(cur)
"""

_HASH_FILES_SCRIPT = """
import hashlib, json, os, sys
root = sys.argv[1]
max_files = int(sys.argv[2])
skip_dirs = set(sys.argv[3:])
hashes = {}
for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
    dirnames[:] = sorted(
        d for d in dirnames
        if d not in skip_dirs and not os.path.islink(os.path.join(dirpath, d))
    )
    for fname in sorted(filenames):
        full = os.path.join(dirpath, fname)
        if os.path.islink(full) or not os.path.isfile(full):
            continue
        if len(hashes) >= max_files:
            sys.exit(13)
        h = hashlib.sha256()
        with open(full, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        rel = os.path.relpath(full, root).replace(os.sep, "/")
        hashes[rel] = h.hexdigest()
sys.stdout.write(json.dumps(hashes))
"""

_EXPORT_FILES_SCRIPT = """
import os, sys, tarfile
root = sys.argv[1]
requested = sys.argv[2:]
root_real = os.path.realpath(root)
if requested:
    candidates = requested
else:
    candidates = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if not os.path.islink(os.path.join(dirpath, d))
        )
        for fname in sorted(filenames):
            full = os.path.join(dirpath, fname)
            if os.path.islink(full) or not os.path.isfile(full):
                continue
            candidates.append(os.path.relpath(full, root).replace(os.sep, "/"))
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tf:
    for rel in candidates:
        full = os.path.join(root, rel)
        if os.path.islink(full) or not os.path.isfile(full):
            continue
        real = os.path.realpath(full)
        if not real.startswith(root_real + os.sep):
            continue
        tf.add(full, arcname=rel, recursive=False)
"""


def _format_build_error(manager: PackageManager, packages: Sequence[str], detail: str) -> str:
    clipped = detail[-_BUILD_ERROR_MAX_CHARS:] if len(detail) > _BUILD_ERROR_MAX_CHARS else detail
    return f"Package install failed ({manager}: {', '.join(packages)}): {clipped}"


def _default_docker_client() -> Any:
    # Repo-root docker/ shadows the third-party package as a namespace package in mypy.
    sdk: Any = docker
    return sdk.from_env()


class SandboxError(RuntimeError):
    pass


class SandboxNotStartedError(SandboxError):
    pass


@dataclass(frozen=True)
class SandboxConfig:
    image: str = DEFAULT_IMAGE
    mem_limit: str = "512m"
    memswap_limit: str = "512m"
    nano_cpus: int = 1_000_000_000
    pids_limit: int = 128
    tmp_size: str = "64m"
    default_timeout_s: float = 30.0
    max_output_bytes: int = 64 * 1024


def parse_cgroup_oom_kill_count(memory_events_text: str) -> int | None:
    for line in memory_events_text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "oom_kill":
            try:
                return int(parts[1])
            except ValueError:
                return None
    return None


def _append_bounded(buf: bytearray, chunk: bytes | None, max_bytes: int | None) -> bool:
    if not chunk:
        return False
    if max_bytes is None:
        buf.extend(chunk)
        return False
    remaining = max_bytes - len(buf)
    if remaining <= 0:
        return True
    if len(chunk) > remaining:
        buf.extend(chunk[:remaining])
        return True
    buf.extend(chunk)
    return False


def _collect_bounded_stream(
    stream: Iterable[tuple[bytes | None, bytes | None]],
    *,
    max_output_bytes: int | None,
) -> tuple[bytes, bytes, bool, bool]:
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    stdout_truncated = False
    stderr_truncated = False
    for out_chunk, err_chunk in stream:
        if _append_bounded(stdout_buf, out_chunk, max_output_bytes):
            stdout_truncated = True
        if _append_bounded(stderr_buf, err_chunk, max_output_bytes):
            stderr_truncated = True
    return bytes(stdout_buf), bytes(stderr_buf), stdout_truncated, stderr_truncated


def format_numbered_lines(
    content: str,
    *,
    start_line: int | None = None,
    end_line: int | None = None,
) -> str:
    if start_line is not None and start_line < 1:
        raise ValueError(f"start_line must be >= 1, got {start_line}")
    if end_line is not None and end_line < 1:
        raise ValueError(f"end_line must be >= 1, got {end_line}")
    if start_line is not None and end_line is not None and end_line < start_line:
        raise ValueError(f"end_line ({end_line}) must be >= start_line ({start_line})")

    if content == "":
        return ""

    lines = content.splitlines()
    first = start_line if start_line is not None else 1
    if first > len(lines):
        return ""

    last = min(end_line, len(lines)) if end_line is not None else len(lines)
    numbered: list[str] = []
    for line_no in range(first, last + 1):
        numbered.append(f"{line_no}: {lines[line_no - 1]}")
    return "\n".join(numbered)


class SandboxProtocol(Protocol):
    @property
    def image_id(self) -> str | None: ...

    def start(self) -> None: ...

    def close(self) -> None: ...

    def __enter__(self) -> Self: ...

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None: ...

    def seed_files(
        self,
        files: dict[str, bytes],
        *,
        symlinks: dict[str, str] | None = None,
    ) -> None: ...

    def file_hashes(self, *, skip_dirs: Iterable[str] = ()) -> dict[str, str]: ...

    def export_files(self, paths: Sequence[str] | None = None) -> dict[str, bytes]: ...

    def read_bytes(self, path: str) -> bytes: ...

    def read_file(
        self,
        path: str,
        *,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str: ...

    def write_file(self, path: str, content: str) -> None: ...

    def delete_file(self, path: str) -> None: ...

    def exec(self, argv: list[str], *, timeout_s: float = 30.0) -> ExecResult: ...

    def install_packages(
        self,
        packages: Sequence[str],
        *,
        manager: PackageManager = "pip",
    ) -> str: ...


class DockerSandbox:
    def __init__(
        self,
        run_id: str | None = None,
        config: SandboxConfig | None = None,
        client: Any | None = None,
    ) -> None:
        resolved_config = config if config is not None else SandboxConfig()
        if resolved_config.max_output_bytes <= 0:
            raise ValueError(
                f"max_output_bytes must be > 0, got {resolved_config.max_output_bytes}"
            )
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.config = resolved_config
        self._client: Any | None = client
        self._container: Any | None = None
        self._volume: Any | None = None
        self._image_id: str | None = None
        self._ephemeral_images: list[str] = []
        self._build_counter = 0
        self._started = False
        self._oom_kill_count = 0

    @property
    def image_id(self) -> str | None:
        return self._image_id

    @property
    def volume_name(self) -> str:
        return f"solis-ws-{self.run_id}"

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _require_started(self) -> tuple[Any, Any]:
        if not self._started or self._client is None or self._container is None:
            raise SandboxNotStartedError("DockerSandbox is not started")
        return self._client, self._container

    def _managed_labels(self) -> dict[str, str]:
        return {
            MANAGED_LABEL_KEY: "true",
            RUN_ID_LABEL_KEY: self.run_id,
        }

    def _spawn_container(self, client: Any, image_ref: str) -> Any:
        # Explicit Mount avoids populating HostConfig["Binds"].
        workspace_mount = Mount(
            target=WORKSPACE_DIR,
            source=self.volume_name,
            type="volume",
        )
        tmp_opts = (
            f"rw,noexec,nosuid,uid={SANDBOX_UID},"
            f"gid={SANDBOX_GID},size={self.config.tmp_size}"
        )
        return client.containers.run(
            image_ref,
            command=["sleep", "infinity"],
            name=f"solis-ctr-{self.run_id}-{self._build_counter}",
            labels=self._managed_labels(),
            detach=True,
            init=True,
            network_mode="none",
            user=f"{SANDBOX_UID}:{SANDBOX_GID}",
            read_only=True,
            cap_drop=["ALL"],
            security_opt=["no-new-privileges:true"],
            mem_limit=self.config.mem_limit,
            memswap_limit=self.config.memswap_limit,
            nano_cpus=self.config.nano_cpus,
            pids_limit=self.config.pids_limit,
            mounts=[workspace_mount],
            tmpfs={"/tmp": tmp_opts},
            working_dir=WORKSPACE_DIR,
        )

    def start(self) -> None:
        if self._started:
            return
        if self._client is None:
            self._client = _default_docker_client()

        image = self._client.images.get(self.config.image)
        self._image_id = str(image.id)
        self._volume = self._client.volumes.create(
            name=self.volume_name,
            labels=self._managed_labels(),
        )
        try:
            self._container = self._spawn_container(self._client, self.config.image)
            self._started = True
            self._oom_kill_count = 0
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        client = self._client
        container = self._container
        volume = self._volume
        ephemeral_images = list(self._ephemeral_images)
        attempted_build = self._build_counter > 0
        self._container = None
        self._volume = None
        self._ephemeral_images.clear()
        self._build_counter = 0
        self._started = False
        self._oom_kill_count = 0

        if container is not None:
            try:
                container.remove(force=True)
            except NotFound:
                pass
        if volume is not None:
            try:
                volume.remove(force=True)
            except NotFound:
                pass
        if client is not None:
            for image_id in reversed(ephemeral_images):
                try:
                    client.images.remove(image=image_id, force=True)
                except (NotFound, APIError):
                    pass
            if attempted_build:
                label_filters = [
                    f"{MANAGED_LABEL_KEY}=true",
                    f"{RUN_ID_LABEL_KEY}={self.run_id}",
                ]
                for image in client.images.list(filters={"label": label_filters}):
                    try:
                        client.images.remove(image=image.id, force=True)
                    except (NotFound, APIError):
                        pass

    def seed_files(
        self,
        files: dict[str, bytes],
        *,
        symlinks: dict[str, str] | None = None,
    ) -> None:
        _, container = self._require_started()
        if not files and not symlinks:
            return

        normalized_files = {normalize_workspace_path(p): d for p, d in files.items()}
        normalized_symlinks: dict[str, str] = {}
        for raw_path, target in (symlinks or {}).items():
            norm = normalize_workspace_path(raw_path)
            if not target or any(ch in target for ch in ("\x00", "\n", "\r", "\\")):
                raise UnsafePathError(f"Unsafe symlink target for {norm!r}: {target!r}")
            normalized_symlinks[norm] = target

        parent_dirs = {
            str(parent)
            for norm in (*normalized_files, *normalized_symlinks)
            for parent in PurePosixPath(norm).parents
            if str(parent) != "."
        }

        sorted_dirs = sorted(
            parent_dirs,
            key=lambda d: (len(PurePosixPath(d).parts), d),
        )

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for dir_path in sorted_dirs:
                dir_info = tarfile.TarInfo(name=dir_path)
                dir_info.type = tarfile.DIRTYPE
                dir_info.mode = 0o755
                dir_info.uid = SANDBOX_UID
                dir_info.gid = SANDBOX_GID
                dir_info.uname = "sandbox"
                dir_info.gname = "sandbox"
                tf.addfile(dir_info)

            for file_path in sorted(normalized_files):
                data = normalized_files[file_path]
                file_info = tarfile.TarInfo(name=file_path)
                file_info.type = tarfile.REGTYPE
                file_info.mode = 0o644
                file_info.size = len(data)
                file_info.uid = SANDBOX_UID
                file_info.gid = SANDBOX_GID
                file_info.uname = "sandbox"
                file_info.gname = "sandbox"
                tf.addfile(file_info, io.BytesIO(data))

            for link_path in sorted(normalized_symlinks):
                sym_info = tarfile.TarInfo(name=link_path)
                sym_info.type = tarfile.SYMTYPE
                sym_info.mode = 0o777
                sym_info.linkname = normalized_symlinks[link_path]
                sym_info.size = 0
                sym_info.uid = SANDBOX_UID
                sym_info.gid = SANDBOX_GID
                sym_info.uname = "sandbox"
                sym_info.gname = "sandbox"
                tf.addfile(sym_info)

        ok = container.put_archive(WORKSPACE_DIR, buf.getvalue())
        if not ok:
            raise SandboxError("Docker put_archive into /workspace returned False")

    def file_hashes(self, *, skip_dirs: Iterable[str] = ()) -> dict[str, str]:
        self._require_started()
        res = self._exec_raw(
            [
                "python",
                "-c",
                _HASH_FILES_SCRIPT,
                WORKSPACE_DIR,
                str(MAX_WORKSPACE_FILES),
                *sorted(set(skip_dirs)),
            ],
            timeout_s=self.config.default_timeout_s,
            max_output_bytes=None,
            check_oom=False,
        )
        if res.exit_code == _EXIT_LIMIT_EXCEEDED:
            raise SandboxError(f"Sandbox export exceeds {MAX_WORKSPACE_FILES} files limit")
        if res.exit_code != 0:
            raise SandboxError(f"file_hashes failed ({res.exit_code}): {res.stderr}")
        parsed: object = json.loads(res.stdout)
        if not isinstance(parsed, dict):
            raise SandboxError("file_hashes helper returned non-dict payload")
        return {str(k): str(v) for k, v in parsed.items()}

    def _exec_binary(
        self,
        argv: list[str],
        *,
        max_stdout_bytes: int,
    ) -> tuple[bytes, bytes, int, bool]:
        client, container = self._require_started()
        api = client.api
        wrapped_cmd = ["timeout", "-k", "2s", f"{self.config.default_timeout_s:.3f}s", *argv]
        exec_id = str(
            api.exec_create(
                container.id,
                cmd=wrapped_cmd,
                workdir=WORKSPACE_DIR,
                user=f"{SANDBOX_UID}:{SANDBOX_GID}",
                stdout=True,
                stderr=True,
            )["Id"]
        )
        stream = api.exec_start(exec_id, stream=True, demux=True)
        stdout_raw, stderr_raw, stdout_truncated, _ = _collect_bounded_stream(
            stream,
            max_output_bytes=max_stdout_bytes,
        )
        inspect_data = api.exec_inspect(exec_id)
        raw_code = inspect_data.get("ExitCode")
        exit_code = int(raw_code) if isinstance(raw_code, int) else 1
        return stdout_raw, stderr_raw, exit_code, stdout_truncated

    def export_files(self, paths: Sequence[str] | None = None) -> dict[str, bytes]:
        self._require_started()
        batches: list[list[str]]
        if paths is not None:
            normalized = sorted({normalize_workspace_path(p) for p in paths})
            if not normalized:
                return {}
            if len(normalized) > MAX_WORKSPACE_FILES:
                raise SandboxError(f"Sandbox export exceeds {MAX_WORKSPACE_FILES} files limit")
            batches = [
                normalized[i : i + _EXPORT_BATCH_SIZE]
                for i in range(0, len(normalized), _EXPORT_BATCH_SIZE)
            ]
        else:
            batches = [[]]

        files: dict[str, bytes] = {}
        total_bytes = 0
        limit_mb = MAX_WORKSPACE_BYTES // (1024 * 1024)
        for batch in batches:
            max_raw_bytes = (
                (MAX_WORKSPACE_BYTES - total_bytes) + MAX_WORKSPACE_FILES * 1024 + 65_536
            )
            raw_tar, stderr_raw, exit_code, truncated = self._exec_binary(
                ["python", "-c", _EXPORT_FILES_SCRIPT, WORKSPACE_DIR, *batch],
                max_stdout_bytes=max_raw_bytes,
            )
            if truncated:
                raise SandboxError(f"Sandbox export exceeds {limit_mb} MB limit")
            if exit_code != 0:
                detail = stderr_raw.decode("utf-8", errors="replace")
                raise SandboxError(f"export_files failed ({exit_code}): {detail}")

            try:
                with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r|") as tf:
                    for member in tf:
                        if not member.isreg():
                            continue
                        rel_path = normalize_workspace_path(member.name)
                        if len(files) >= MAX_WORKSPACE_FILES:
                            raise SandboxError(
                                f"Sandbox export exceeds {MAX_WORKSPACE_FILES} files limit"
                            )
                        if member.size < 0 or total_bytes + member.size > MAX_WORKSPACE_BYTES:
                            raise SandboxError(f"Sandbox export exceeds {limit_mb} MB limit")
                        extracted = tf.extractfile(member)
                        if extracted is None:
                            continue
                        data = extracted.read()
                        files[rel_path] = data
                        total_bytes += len(data)
            except (tarfile.TarError, EOFError, OSError) as exc:
                raise SandboxError(f"Failed to read sandbox archive: {exc}") from exc
        return files

    def _run_fs_script(
        self,
        op: str,
        script: str,
        args: list[str],
        *,
        norm: str,
        wrong_type_exc: type[Exception] = IsADirectoryError,
    ) -> str:
        res = self._exec_raw(
            ["python", "-c", script, *args],
            timeout_s=self.config.default_timeout_s,
            max_output_bytes=None,
            check_oom=False,
        )
        if res.exit_code == _EXIT_NOT_FOUND:
            raise FileNotFoundError(norm)
        if res.exit_code == _EXIT_WRONG_TYPE:
            raise wrong_type_exc(norm)
        if res.exit_code != 0:
            raise SandboxError(f"{op}({norm!r}) failed ({res.exit_code}): {res.stderr}")
        return res.stdout

    def read_bytes(self, path: str) -> bytes:
        self._require_started()
        norm = normalize_workspace_path(path)
        stdout = self._run_fs_script(
            "read_file",
            _READ_FILE_SCRIPT,
            [WORKSPACE_DIR, norm],
            norm=norm,
        )
        return base64.b64decode(stdout.encode("ascii"))

    def read_file(
        self,
        path: str,
        *,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        format_numbered_lines("", start_line=start_line, end_line=end_line)
        text = self.read_bytes(path).decode("utf-8")
        return format_numbered_lines(text, start_line=start_line, end_line=end_line)

    def write_file(self, path: str, content: str) -> None:
        self._require_started()
        norm = normalize_workspace_path(path)
        payload = base64.b64encode(content.encode("utf-8")).decode("ascii")
        self._run_fs_script(
            "write_file",
            _WRITE_FILE_SCRIPT,
            [WORKSPACE_DIR, norm, payload],
            norm=norm,
        )

    def delete_file(self, path: str) -> None:
        self._require_started()
        norm = normalize_workspace_path(path)
        self._run_fs_script("delete_file", _DELETE_FILE_SCRIPT, [WORKSPACE_DIR, norm], norm=norm)

    def _read_oom_kill_count(self) -> int | None:
        if not self._started or self._client is None or self._container is None:
            return None
        try:
            api = self._client.api
            exec_id = str(
                api.exec_create(
                    self._container.id,
                    cmd=["cat", "/sys/fs/cgroup/memory.events"],
                    user=f"{SANDBOX_UID}:{SANDBOX_GID}",
                    stdout=True,
                    stderr=False,
                )["Id"]
            )
            raw = api.exec_start(exec_id, demux=False)
            if not isinstance(raw, bytes):
                return None
            return parse_cgroup_oom_kill_count(raw.decode("utf-8", errors="replace"))
        except Exception:
            return None

    def _check_container_oom_killed(self, container: Any) -> bool:
        try:
            container.reload()
            state = container.attrs.get("State", {})
            return bool(state.get("OOMKilled", False))
        except Exception:
            return False

    def exec(self, argv: list[str], *, timeout_s: float = 30.0) -> ExecResult:
        return self._exec_raw(
            argv,
            timeout_s=timeout_s,
            max_output_bytes=self.config.max_output_bytes,
            check_oom=True,
        )

    def install_packages(
        self,
        packages: Sequence[str],
        *,
        manager: PackageManager = "pip",
    ) -> str:
        client, old_container = self._require_started()
        validated = validate_package_specs(packages, manager=manager)
        base_image = self._image_id or self.config.image
        dockerfile = render_package_dockerfile(base_image, validated, manager=manager)
        self._build_counter += 1
        tag = f"solis-pkg-{self.run_id}:{self._build_counter}"

        try:
            new_image, _ = client.images.build(
                fileobj=io.BytesIO(dockerfile.encode("utf-8")),
                tag=tag,
                labels=self._managed_labels(),
                rm=True,
                forcerm=True,
            )
        except BuildError as exc:
            chunks: list[str] = []
            for entry in exc.build_log:
                if isinstance(entry, dict):
                    text = entry.get("error") or entry.get("stream")
                    if isinstance(text, str) and text.strip():
                        chunks.append(text.strip())
            detail = "\n".join(chunks) or str(exc)
            raise SandboxError(_format_build_error(manager, validated, detail)) from exc
        except APIError as exc:
            raise SandboxError(_format_build_error(manager, validated, str(exc))) from exc

        new_image_id = str(new_image.id)
        self._ephemeral_images.append(new_image_id)
        try:
            new_container = self._spawn_container(client, new_image_id)
        except Exception as exc:
            raise SandboxError(
                f"Failed to start sandbox with new packages: {exc}"
            ) from exc

        self._container = new_container
        self._image_id = new_image_id
        self._oom_kill_count = 0
        try:
            old_container.remove(force=True)
        except NotFound:
            pass
        return new_image_id

    def _exec_raw(
        self,
        argv: list[str],
        *,
        timeout_s: float,
        max_output_bytes: int | None,
        check_oom: bool,
    ) -> ExecResult:
        client, container = self._require_started()
        if not argv:
            raise ValueError("argv must not be empty")
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s}")

        api = client.api
        wrapped_cmd = ["timeout", "-k", "2s", f"{timeout_s:.3f}s", *argv]
        exec_id = str(
            api.exec_create(
                container.id,
                cmd=wrapped_cmd,
                workdir=WORKSPACE_DIR,
                user=f"{SANDBOX_UID}:{SANDBOX_GID}",
                stdout=True,
                stderr=True,
            )["Id"]
        )

        hard_timed_out = threading.Event()

        def _kill_on_hard_timeout() -> None:
            hard_timed_out.set()
            try:
                container.kill()
            except Exception:
                pass

        timer = threading.Timer(timeout_s + _HARD_TIMEOUT_GRACE_S, _kill_on_hard_timeout)
        timer.daemon = True
        started_at = time.monotonic()
        stdout_raw = b""
        stderr_raw = b""
        stdout_truncated = False
        stderr_truncated = False

        timer.start()
        try:
            stream = api.exec_start(exec_id, stream=True, demux=True)
            stdout_raw, stderr_raw, stdout_truncated, stderr_truncated = (
                _collect_bounded_stream(stream, max_output_bytes=max_output_bytes)
            )
        except Exception:
            if not hard_timed_out.is_set():
                raise
        finally:
            timer.cancel()

        duration_ms = (time.monotonic() - started_at) * 1000.0
        stdout_text = stdout_raw.decode("utf-8", errors="replace")
        stderr_text = stderr_raw.decode("utf-8", errors="replace")

        if hard_timed_out.is_set():
            self.close()
            return ExecResult(
                exit_code=124,
                stdout=stdout_text,
                stderr=stderr_text,
                timed_out=True,
                stdout_truncated=stdout_truncated,
                stderr_truncated=stderr_truncated,
                duration_ms=duration_ms,
            )

        inspect_data = api.exec_inspect(exec_id)
        raw_code = inspect_data.get("ExitCode")
        exit_code = int(raw_code) if isinstance(raw_code, int) else 1

        oom_killed = False
        if check_oom and exit_code != 0:
            current_oom = self._read_oom_kill_count()
            if current_oom is not None and current_oom > self._oom_kill_count:
                oom_killed = True
                self._oom_kill_count = current_oom
            elif exit_code == 137 and self._check_container_oom_killed(container):
                oom_killed = True

        timed_out = (not oom_killed) and (
            exit_code == 124
            or (exit_code == 137 and duration_ms >= timeout_s * 1000.0)
        )
        return ExecResult(
            exit_code=exit_code,
            stdout=stdout_text,
            stderr=stderr_text,
            timed_out=timed_out,
            oom_killed=oom_killed,
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
            duration_ms=duration_ms,
        )


def prune_orphans(client: Any | None = None, *, run_id: str | None = None) -> tuple[int, int]:
    docker_client = client if client is not None else _default_docker_client()
    label_filters = [f"{MANAGED_LABEL_KEY}=true"]
    if run_id is not None:
        label_filters.append(f"{RUN_ID_LABEL_KEY}={run_id}")

    removed_containers = 0
    for container in docker_client.containers.list(
        all=True, filters={"label": label_filters}
    ):
        try:
            container.remove(force=True)
            removed_containers += 1
        except NotFound:
            pass

    # Volumes must be deleted after containers referencing them are gone.
    removed_volumes = 0
    for volume in docker_client.volumes.list(filters={"label": label_filters}):
        try:
            volume.remove(force=True)
            removed_volumes += 1
        except NotFound:
            pass

    for image in docker_client.images.list(filters={"label": label_filters}):
        try:
            docker_client.images.remove(image=image.id, force=True)
        except (NotFound, APIError):
            pass

    return removed_containers, removed_volumes
