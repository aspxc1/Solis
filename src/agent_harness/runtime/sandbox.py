from __future__ import annotations

import base64
import fnmatch
import io
import json
import re
import tarfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Protocol, Self

import docker
from docker.errors import APIError, BuildError, NotFound
from docker.types import Mount

from agent_harness.runtime.packages import (
    PackageManager,
    render_package_dockerfile,
    validate_package_specs,
)
from agent_harness.runtime.paths import (
    UnsafePathError,
    normalize_workspace_path,
    validate_tar_archive,
)
from agent_harness.types import ExecResult

DEFAULT_IMAGE = "agent-harness-sandbox:latest"
WORKSPACE_DIR = "/workspace"
MANAGED_LABEL_KEY = "agent_harness.managed"
RUN_ID_LABEL_KEY = "agent_harness.run_id"
SANDBOX_UID = 1000
SANDBOX_GID = 1000
SEARCH_MAX_LINE_CHARS = 200
SEARCH_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "__pycache__", "node_modules", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
)

_EXIT_SYMLINK = 10
_EXIT_NOT_FOUND = 11
_EXIT_WRONG_TYPE = 12
_HARD_TIMEOUT_GRACE_S = 5.0
_BUILD_ERROR_MAX_CHARS = 600

_CHECK_PATH_SCRIPT = """
import os, sys
root, rel = sys.argv[1], sys.argv[2]
if os.path.islink(root):
    sys.exit(10)
cur = root
if rel != ".":
    for part in rel.split("/"):
        cur = os.path.join(cur, part)
        if os.path.islink(cur):
            sys.exit(10)
if not os.path.exists(cur):
    sys.exit(11)
"""

_READ_FILE_SCRIPT = """
import base64, os, sys
root, rel = sys.argv[1], sys.argv[2]
if os.path.islink(root):
    sys.exit(10)
cur = root
for part in rel.split("/"):
    cur = os.path.join(cur, part)
    if os.path.islink(cur):
        sys.exit(10)
if not os.path.exists(cur):
    sys.exit(11)
if os.path.isdir(cur):
    sys.exit(12)
with open(cur, "rb") as f:
    sys.stdout.write(base64.b64encode(f.read()).decode("ascii"))
"""

_WRITE_FILE_SCRIPT = """
import base64, os, sys
root, rel, payload = sys.argv[1], sys.argv[2], sys.argv[3]
if os.path.islink(root):
    sys.exit(10)
cur = root
for part in rel.split("/"):
    cur = os.path.join(cur, part)
    if os.path.islink(cur):
        sys.exit(10)
if os.path.isdir(cur):
    sys.exit(12)
parent = os.path.dirname(cur)
if parent:
    os.makedirs(parent, exist_ok=True)
with open(cur, "wb") as f:
    f.write(base64.b64decode(payload))
"""

_DELETE_FILE_SCRIPT = """
import os, sys
root, rel = sys.argv[1], sys.argv[2]
if os.path.islink(root):
    sys.exit(10)
cur = root
for part in rel.split("/"):
    cur = os.path.join(cur, part)
    if os.path.islink(cur):
        sys.exit(10)
if not os.path.exists(cur):
    sys.exit(0)
if os.path.isdir(cur):
    sys.exit(12)
os.unlink(cur)
"""

_LIST_FILES_SCRIPT = """
import json, os, sys
root, rel = sys.argv[1], sys.argv[2]
if os.path.islink(root):
    sys.exit(10)
cur = root
if rel != ".":
    for part in rel.split("/"):
        cur = os.path.join(cur, part)
        if os.path.islink(cur):
            sys.exit(10)
if not os.path.exists(cur):
    sys.exit(11)
if not os.path.isdir(cur):
    sys.exit(12)
found = []
for dirpath, dirnames, filenames in os.walk(cur, followlinks=False):
    dirnames[:] = [d for d in dirnames if not os.path.islink(os.path.join(dirpath, d))]
    for fname in filenames:
        full = os.path.join(dirpath, fname)
        if os.path.islink(full):
            continue
        found.append(os.path.relpath(full, root).replace(os.sep, "/"))
sys.stdout.write(json.dumps(sorted(found)))
"""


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


def _validate_search_glob(glob: str) -> str:
    cleaned = glob.strip()
    if not cleaned:
        raise UnsafePathError("Search glob must not be empty")
    if any(ch in cleaned for ch in ("\x00", "\n", "\r", "\\")) or cleaned.startswith("-"):
        raise UnsafePathError(f"Unsafe search glob: {glob!r}")
    return cleaned


def _matches_search_glob(file_path: str, clean_glob: str) -> bool:
    negated = clean_glob.startswith("!")
    pattern = clean_glob[1:] if negated else clean_glob
    if "/" in pattern:
        matched = fnmatch.fnmatch(file_path, pattern)
    else:
        matched = fnmatch.fnmatch(PurePosixPath(file_path).name, pattern)
    return not matched if negated else matched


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

    def seed_files(self, files: dict[str, bytes]) -> None: ...

    def export_files(self) -> dict[str, bytes]: ...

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

    def list_files(self, path: str = ".") -> list[str]: ...

    def search_files(
        self,
        pattern: str,
        *,
        path: str = ".",
        glob: str | None = None,
        max_results: int = 50,
    ) -> tuple[list[str], bool]: ...

    def exec(self, argv: list[str], *, timeout_s: float = 30.0) -> ExecResult: ...

    def install_packages(
        self,
        packages: Sequence[str],
        *,
        manager: PackageManager = "pip",
    ) -> str: ...


class InMemoryFakeSandbox:
    def __init__(
        self,
        initial_files: dict[str, bytes] | None = None,
        exec_results: list[ExecResult] | None = None,
        exec_handler: Callable[[list[str], float], ExecResult] | None = None,
        image_id: str = "fake-sandbox:test",
    ) -> None:
        self._initial_files: dict[str, bytes] = (
            dict(initial_files) if initial_files is not None else {}
        )
        self._files: dict[str, bytes] = {}
        self._exec_queue: deque[ExecResult] = deque(exec_results or [])
        self._exec_handler = exec_handler
        self._image_id = image_id
        self._started = False
        self.exec_history: list[list[str]] = []
        self.installed_packages: list[tuple[PackageManager, list[str]]] = []

    @property
    def image_id(self) -> str | None:
        return self._image_id

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _require_started(self) -> None:
        if not self._started:
            raise SandboxNotStartedError("Sandbox is not started")

    def start(self) -> None:
        if self._started:
            return
        self._files = {}
        self._started = True
        if self._initial_files:
            self.seed_files(self._initial_files)

    def close(self) -> None:
        self._files.clear()
        self._started = False

    def seed_files(self, files: dict[str, bytes]) -> None:
        self._require_started()
        staged: dict[str, bytes] = {}
        for raw_path, data in files.items():
            norm = normalize_workspace_path(raw_path)
            staged[norm] = data
        self._files.update(staged)

    def export_files(self) -> dict[str, bytes]:
        self._require_started()
        return dict(self._files)

    def read_bytes(self, path: str) -> bytes:
        self._require_started()
        norm = normalize_workspace_path(path)
        if norm not in self._files:
            raise FileNotFoundError(norm)
        return self._files[norm]

    def read_file(
        self,
        path: str,
        *,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        text = self.read_bytes(path).decode("utf-8")
        return format_numbered_lines(text, start_line=start_line, end_line=end_line)

    def write_file(self, path: str, content: str) -> None:
        self._require_started()
        norm = normalize_workspace_path(path)
        self._files[norm] = content.encode("utf-8")

    def delete_file(self, path: str) -> None:
        self._require_started()
        norm = normalize_workspace_path(path)
        self._files.pop(norm, None)

    def list_files(self, path: str = ".") -> list[str]:
        self._require_started()
        norm = normalize_workspace_path(path, allow_root=True)
        if norm == ".":
            return sorted(self._files.keys())
        prefix = f"{norm}/"
        matched: list[str] = []
        for file_path in self._files:
            if file_path.startswith(prefix):
                matched.append(file_path)
        return sorted(matched)

    def search_files(
        self,
        pattern: str,
        *,
        path: str = ".",
        glob: str | None = None,
        max_results: int = 50,
    ) -> tuple[list[str], bool]:
        self._require_started()
        if not pattern:
            raise ValueError("Search pattern must not be empty")
        if max_results < 1:
            raise ValueError(f"max_results must be >= 1, got {max_results}")
        norm = normalize_workspace_path(path, allow_root=True)
        clean_glob = _validate_search_glob(glob) if glob is not None else None
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"Invalid search pattern: {exc}") from exc

        if norm == ".":
            candidate_paths = sorted(self._files.keys())
        elif norm in self._files:
            candidate_paths = [norm]
        else:
            prefix = f"{norm}/"
            candidate_paths = sorted(p for p in self._files if p.startswith(prefix))
            if not candidate_paths:
                raise FileNotFoundError(norm)

        matches: list[str] = []
        for file_path in candidate_paths:
            if any(part in SEARCH_SKIP_DIRS for part in PurePosixPath(file_path).parts[:-1]):
                continue
            if clean_glob is not None and not _matches_search_glob(file_path, clean_glob):
                continue
            raw = self._files[file_path]
            if b"\x00" in raw:
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            for line_no, line in enumerate(text.splitlines(), start=1):
                if regex.search(line) is None:
                    continue
                if len(matches) >= max_results:
                    return matches, True
                if len(line) > SEARCH_MAX_LINE_CHARS:
                    line = f"{line[:SEARCH_MAX_LINE_CHARS]}..."
                matches.append(f"{file_path}:{line_no}:{line}")

        return matches, False

    def exec(self, argv: list[str], *, timeout_s: float = 30.0) -> ExecResult:
        self._require_started()
        if not argv:
            raise ValueError("argv must not be empty")
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s}")

        cmd = list(argv)
        self.exec_history.append(cmd)
        if self._exec_handler is not None:
            return self._exec_handler(cmd, timeout_s)
        if not self._exec_queue:
            raise SandboxError("No scripted ExecResult remaining in InMemoryFakeSandbox")
        return self._exec_queue.popleft()

    def install_packages(
        self,
        packages: Sequence[str],
        *,
        manager: PackageManager = "pip",
    ) -> str:
        self._require_started()
        validated = validate_package_specs(packages, manager=manager)
        self.installed_packages.append((manager, validated))
        self._image_id = f"{self._image_id}+{manager}:{','.join(validated)}"
        return self._image_id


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
        return f"agent-harness-ws-{self.run_id}"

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
            name=f"agent-harness-ctr-{self.run_id}-{self._build_counter}",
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

    def seed_files(self, files: dict[str, bytes]) -> None:
        _, container = self._require_started()
        if not files:
            return

        normalized_files: dict[str, bytes] = {}
        parent_dirs: set[str] = set()
        for raw_path, data in files.items():
            norm = normalize_workspace_path(raw_path)
            normalized_files[norm] = data
            for parent in PurePosixPath(norm).parents:
                parent_str = str(parent)
                if parent_str != ".":
                    parent_dirs.add(parent_str)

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

        ok = container.put_archive(WORKSPACE_DIR, buf.getvalue())
        if not ok:
            raise SandboxError("Docker put_archive into /workspace returned False")

    def export_files(self) -> dict[str, bytes]:
        _, container = self._require_started()
        chunks, _ = container.get_archive(WORKSPACE_DIR)
        tar_bytes = b"".join(chunks)
        validate_tar_archive(tar_bytes, strip_prefix="workspace")

        files: dict[str, bytes] = {}
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r|") as tf:
            for member in tf:
                if not member.isreg():
                    continue
                norm_member = normalize_workspace_path(member.name, allow_root=True)
                rel_path = norm_member.removeprefix("workspace/")
                extracted = tf.extractfile(member)
                if extracted is not None:
                    files[rel_path] = extracted.read()
        return files

    def read_bytes(self, path: str) -> bytes:
        self._require_started()
        norm = normalize_workspace_path(path)
        res = self._exec_raw(
            ["python", "-c", _READ_FILE_SCRIPT, WORKSPACE_DIR, norm],
            timeout_s=self.config.default_timeout_s,
            max_output_bytes=None,
            check_oom=False,
        )
        if res.exit_code == _EXIT_SYMLINK:
            raise UnsafePathError(f"Symlink rejected while reading {norm!r}")
        if res.exit_code == _EXIT_NOT_FOUND:
            raise FileNotFoundError(norm)
        if res.exit_code == _EXIT_WRONG_TYPE:
            raise IsADirectoryError(norm)
        if res.exit_code != 0:
            raise SandboxError(f"read_file({norm!r}) failed ({res.exit_code}): {res.stderr}")
        return base64.b64decode(res.stdout.encode("ascii"))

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

        res = self._exec_raw(
            ["python", "-c", _WRITE_FILE_SCRIPT, WORKSPACE_DIR, norm, payload],
            timeout_s=self.config.default_timeout_s,
            max_output_bytes=None,
            check_oom=False,
        )
        if res.exit_code == _EXIT_SYMLINK:
            raise UnsafePathError(f"Symlink rejected while writing {norm!r}")
        if res.exit_code == _EXIT_WRONG_TYPE:
            raise IsADirectoryError(norm)
        if res.exit_code != 0:
            raise SandboxError(f"write_file({norm!r}) failed ({res.exit_code}): {res.stderr}")

    def delete_file(self, path: str) -> None:
        self._require_started()
        norm = normalize_workspace_path(path)
        res = self._exec_raw(
            ["python", "-c", _DELETE_FILE_SCRIPT, WORKSPACE_DIR, norm],
            timeout_s=self.config.default_timeout_s,
            max_output_bytes=None,
            check_oom=False,
        )
        if res.exit_code == _EXIT_SYMLINK:
            raise UnsafePathError(f"Symlink rejected while deleting {norm!r}")
        if res.exit_code == _EXIT_WRONG_TYPE:
            raise IsADirectoryError(norm)
        if res.exit_code != 0:
            raise SandboxError(f"delete_file({norm!r}) failed ({res.exit_code}): {res.stderr}")

    def list_files(self, path: str = ".") -> list[str]:
        self._require_started()
        norm = normalize_workspace_path(path, allow_root=True)

        res = self._exec_raw(
            ["python", "-c", _LIST_FILES_SCRIPT, WORKSPACE_DIR, norm],
            timeout_s=self.config.default_timeout_s,
            max_output_bytes=None,
            check_oom=False,
        )
        if res.exit_code == _EXIT_SYMLINK:
            raise UnsafePathError(f"Symlink rejected while listing {norm!r}")
        if res.exit_code == _EXIT_NOT_FOUND:
            raise FileNotFoundError(norm)
        if res.exit_code == _EXIT_WRONG_TYPE:
            raise NotADirectoryError(norm)
        if res.exit_code != 0:
            raise SandboxError(f"list_files({norm!r}) failed ({res.exit_code}): {res.stderr}")

        parsed: object = json.loads(res.stdout)
        if not isinstance(parsed, list):
            raise SandboxError("list_files helper returned non-list payload")
        return [str(item) for item in parsed]

    def search_files(
        self,
        pattern: str,
        *,
        path: str = ".",
        glob: str | None = None,
        max_results: int = 50,
    ) -> tuple[list[str], bool]:
        self._require_started()
        if not pattern:
            raise ValueError("Search pattern must not be empty")
        if max_results < 1:
            raise ValueError(f"max_results must be >= 1, got {max_results}")
        norm = normalize_workspace_path(path, allow_root=True)
        clean_glob = _validate_search_glob(glob) if glob is not None else None

        check_res = self._exec_raw(
            ["python", "-c", _CHECK_PATH_SCRIPT, WORKSPACE_DIR, norm],
            timeout_s=self.config.default_timeout_s,
            max_output_bytes=None,
            check_oom=False,
        )
        if check_res.exit_code == _EXIT_SYMLINK:
            raise UnsafePathError(f"Symlink rejected while searching {norm!r}")
        if check_res.exit_code == _EXIT_NOT_FOUND:
            raise FileNotFoundError(norm)
        if check_res.exit_code != 0:
            raise SandboxError(
                f"search_files path check for {norm!r} failed ({check_res.exit_code}): "
                f"{check_res.stderr}"
            )

        argv = [
            "rg",
            "--no-heading",
            "--line-number",
            "--with-filename",
            "--color",
            "never",
            "--no-follow",
            "--sort",
            "path",
            "--max-columns",
            str(SEARCH_MAX_LINE_CHARS),
            "--max-columns-preview",
        ]
        for skip_dir in sorted(SEARCH_SKIP_DIRS):
            argv.extend(["--glob", f"!{skip_dir}/**"])
        if clean_glob is not None:
            argv.extend(["--glob", clean_glob])
        argv.extend(["--", pattern, norm])

        res = self._exec_raw(
            argv,
            timeout_s=self.config.default_timeout_s,
            max_output_bytes=self.config.max_output_bytes,
            check_oom=False,
        )
        if res.exit_code == 1:
            return [], False
        if res.exit_code == 2:
            detail = res.stderr.strip() or "invalid search pattern"
            raise ValueError(f"search_files failed: {detail}")
        if res.exit_code != 0:
            raise SandboxError(
                f"search_files({pattern!r}) failed ({res.exit_code}): {res.stderr}"
            )

        raw_lines = res.stdout.splitlines()
        if res.stdout_truncated and raw_lines:
            raw_lines = raw_lines[:-1]
        cleaned = [line.removeprefix("./") for line in raw_lines if line]
        truncated = res.stdout_truncated or len(cleaned) > max_results
        return cleaned[:max_results], truncated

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
        tag = f"agent-harness-pkg-{self.run_id}:{self._build_counter}"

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
            if len(detail) > _BUILD_ERROR_MAX_CHARS:
                detail = detail[-_BUILD_ERROR_MAX_CHARS:]
            raise SandboxError(
                f"Package install failed ({manager}: {', '.join(validated)}): {detail}"
            ) from exc
        except APIError as exc:
            detail = str(exc)
            if len(detail) > _BUILD_ERROR_MAX_CHARS:
                detail = detail[-_BUILD_ERROR_MAX_CHARS:]
            raise SandboxError(
                f"Package install failed ({manager}: {', '.join(validated)}): {detail}"
            ) from exc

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
