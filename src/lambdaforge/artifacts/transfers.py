"""Unified provider-backed streaming transfer planner, transport adapter, and executor.

Unifies dataset and general artifact physical byte movement over LambdaForge's
authoritative ``controlplane.Transport.Transport`` interface.

Guarantees:
- Remote paths are strictly endpoint-namespaced (never resolved through controller FS).
- Direct push/pull routes are directional, require actual capabilities, are revalidated
  at execution time, and NEVER silently fall back to controller relay.
- Streaming uses genuinely bounded incremental chunks (no full-artifact ``bytes`` buffer).
- Archive extraction rejects absolute paths, ``..`` traversal, symlinks, hardlinks,
  special files, and duplicate entries before writing any byte.
- Immutable destination publication is lock-protected against concurrent races and
  never overwrites conflicting content.
"""

from __future__ import annotations

import gzip
import inspect
import json
import queue
import stat
import sys
import tarfile
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from functools import partial
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from lambdaforge.artifacts.models import ArtifactLocation
from lambdaforge.artifacts.service import (
    ArtifactIntegrityError,
    ArtifactService,
    canonical_path_manifest,
)
from lambdaforge.controlplane.LocalTransport import LocalTransport
from lambdaforge.controlplane.SecretRedactor import SecretRedactor
from lambdaforge.controlplane.Transport import Transport
from lambdaforge.work.managed import (
    CANONICAL_FINGERPRINT_ALGORITHM,
    _canonical_entries,
    _canonical_relative_path,
    canonical_fingerprint,
)

if TYPE_CHECKING:
    from lambdaforge.controlplane.ClusterProfile import ClusterProfile

_CHUNK_BYTES = 256 * 1024
_STREAM_QUEUE_DEPTH = 4
_STREAM_COMMIT = b"LF_ARTIFACT_STREAM_COMPLETE_V1\n"
_STREAM_COMMIT_SCRIPT = f"STREAM_COMMIT = {_STREAM_COMMIT!r}\n"


class TransferCancelledError(RuntimeError):
    """Raised when a transfer is cooperatively cancelled before publication."""


class TransferRoute(str, Enum):
    """Explicitly planned physical route for a content-addressed transfer."""

    ALREADY_PRESENT = "already_present"
    SHARED_STORAGE = "shared_storage"
    LOCAL_COPY = "local_copy"
    CONTROLLER_TO_CLUSTER = "controller_to_cluster"
    CLUSTER_TO_CONTROLLER = "cluster_to_controller"
    DIRECT = "direct"
    DIRECT_PULL = "direct_pull"
    RELAY = "relay"


def normalize_endpoint_path(path: str | Path, *, is_local: bool) -> str:
    """Normalize a path strictly within its own endpoint namespace.

    Local paths reject symbolic targets and symbolic ancestors BEFORE resolution;
    remote paths are validated as absolute POSIX paths without consulting the
    controller filesystem.
    """
    if is_local:
        raw = Path(path).expanduser()
        if not raw.is_absolute():
            raw = Path.cwd() / raw
        if ".." in raw.parts:
            raise ValueError(f"Local endpoint path cannot contain '..' traversal: {raw!s}")
        for candidate in (*reversed(raw.parents), raw):
            try:
                info = candidate.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(info.st_mode) or (
                getattr(info, "st_file_attributes", 0)
                & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
            ):
                raise ArtifactIntegrityError(
                    f"Symbolic path or ancestor is forbidden for endpoint path: {candidate}"
                )
            if candidate != raw and not stat.S_ISDIR(info.st_mode):
                raise ArtifactIntegrityError(f"Non-directory endpoint ancestor: {candidate}")
        return str(raw.resolve())
    raw_str = str(path).strip()
    if not raw_str.startswith("/"):
        raise ValueError(f"Remote endpoint path must be an absolute POSIX path: {raw_str!r}")
    posix = PurePosixPath(raw_str)
    if ".." in posix.parts:
        raise ValueError(f"Remote endpoint path cannot contain '..' traversal: {raw_str!r}")
    return str(posix)


@runtime_checkable
class EndpointTransport(Protocol):
    """Transport abstraction for physical artifact/dataset operations on one storage endpoint."""

    endpoint_name: str
    is_local: bool
    storage_namespace: str | None

    @property
    def supports_direct_push(self) -> bool: ...

    @property
    def supports_direct_pull(self) -> bool: ...

    def normalize_path(self, path: str | Path) -> str: ...

    def exists(self, path: str) -> bool: ...

    def content_hash(self, path: str) -> str: ...

    def transfer_to(
        self,
        source_path: str,
        destination_transport: EndpointTransport,
        destination_path: str,
        *,
        expected_hash: str,
        route: TransferRoute = TransferRoute.LOCAL_COPY,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> int: ...


_PATH_SAFETY_SCRIPT = """
import os, stat
from pathlib import Path

def validate_path(path):
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe endpoint path: {path}")
    for component in (*reversed(path.parents), path):
        try:
            info = component.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        ):
            raise ValueError(f"Unsafe symbolic path or ancestor: {component}")
        if component != path and not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"Unsafe non-directory ancestor: {component}")
"""

_REMOTE_EXISTS_SCRIPT = (
    _PATH_SAFETY_SCRIPT
    + """
import sys
p = Path(sys.argv[1])
validate_path(p)
sys.exit(0 if p.exists() else 1)
"""
)

_CANONICAL_HASH_SCRIPT = r"""
import hashlib

def _canonical_hash(p: Path) -> str:
    validate_path(p)
    if p.is_file():
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1048576), b""):
                h.update(chunk)
        return f"sha256:{h.hexdigest()}"
    if not p.is_dir():
        raise ValueError(f"Unsafe non-regular content: {p}")
    entries = []
    for child in sorted(p.rglob("*"), key=lambda c: c.relative_to(p).as_posix()):
        kind = child.lstat().st_mode
        if stat.S_ISDIR(kind):
            continue
        if stat.S_ISREG(kind):
            h = hashlib.sha256()
            with child.open("rb") as f:
                for chunk in iter(lambda: f.read(1048576), b""):
                    h.update(chunk)
            entries.append(
                (child.relative_to(p).as_posix(), f"sha256:{h.hexdigest()}", child.stat().st_size)
            )
        else:
            raise ValueError(f"Unsafe non-regular content: {child}")
    h = hashlib.sha256()
    for rel, dig, sz in entries:
        h.update(f"{rel}\0{dig}\0{sz}\n".encode("utf-8"))
    return f"sha256:{h.hexdigest()}"
"""

_WORK_TREE_HASH_SCRIPT = (
    "import hashlib, unicodedata\nfrom stat import S_ISDIR, S_ISREG\n"
    + inspect.getsource(_canonical_relative_path)
    + "\n"
    + inspect.getsource(_canonical_entries)
    + "\n"
    + inspect.getsource(canonical_fingerprint)
    + f"\nWORK_TREE_HASH = {CANONICAL_FINGERPRINT_ALGORITHM!r}\n"
    + """
def work_tree_hash(path):
    validate_path(path)
    if not path.is_dir():
        raise ValueError(f"Unsafe Job archive directory: {path}")
    return WORK_TREE_HASH + ":" + canonical_fingerprint(path)[0]
"""
)


_REMOTE_HASH_SCRIPT = (
    _PATH_SAFETY_SCRIPT
    + _CANONICAL_HASH_SCRIPT
    + """
import sys
print(_canonical_hash(Path(sys.argv[1])))
"""
)

_REMOTE_PACK_SCRIPT = (
    _PATH_SAFETY_SCRIPT
    + """
import gzip, sys, tarfile
from pathlib import Path

src = Path(sys.argv[1])
validate_path(src)
if src.is_symlink() or not src.exists():
    sys.exit(2)
with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as gz:
    with tarfile.open(fileobj=gz, mode="w|") as tar:
        if src.is_file():
            tar.add(src, arcname="__file__", recursive=False)
        else:
            for child in sorted(src.rglob("*"), key=lambda c: c.relative_to(src).as_posix()):
                if child.is_symlink():
                    sys.exit(3)
                tar.add(child, arcname=child.relative_to(src).as_posix(), recursive=False)
""".strip()
)

_REMOTE_UNPACK_SCRIPT = (
    _PATH_SAFETY_SCRIPT
    + _CANONICAL_HASH_SCRIPT
    + _WORK_TREE_HASH_SCRIPT
    + _STREAM_COMMIT_SCRIPT
    + r"""
import errno, gzip, shutil, sys, tarfile, tempfile, time
from contextlib import contextmanager
from pathlib import PurePosixPath

dst = Path(sys.argv[1])
expected_hash = sys.argv[2]
validate_path(dst)
dst.parent.mkdir(parents=True, exist_ok=True)
validate_path(dst)
stage_dir = Path(tempfile.mkdtemp(prefix=f".{dst.name}.", suffix=".part", dir=dst.parent))
staging = stage_dir / "content"

@contextmanager
def publication_lock():
    # Keep the lease inode stable across waiters. The kernel releases it on process exit
    # (including interruption), allowing recovery of a marked exclusive publication lock.
    lease = dst.with_name(f".{dst.name}.publish.lease")
    lock = dst.with_name(f".{dst.name}.publish.lock")
    marker = b"LF_ARTIFACT_PUBLISH_V1\n"
    deadline = time.monotonic() + 30.0
    validate_path(lease)
    fd = os.open(lease, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        info = os.fstat(fd)
        validate_path(lease)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not os.path.samestat(
            info, lease.lstat()
        ):
            raise ValueError(f"Unsafe publication lease: {lease}")
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as error:
                if error.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for publication lease: {lease}")
                time.sleep(0.02)

        validate_path(lease)
        if not os.path.samestat(info, lease.lstat()):
            raise ValueError(f"Unsafe publication lease changed while waiting: {lease}")
        validate_path(lock)
        try:
            stale = lock.lstat()
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(stale.st_mode) or stale.st_nlink != 1:
                raise ValueError(f"Unsafe publication lock: {lock}")
            stale_fd = os.open(lock, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            with os.fdopen(stale_fd, "rb") as stream:
                if not os.path.samestat(stale, os.fstat(stream.fileno())):
                    raise ValueError(f"Unsafe publication lock changed during recovery: {lock}")
                if stream.read(len(marker) + 1) != marker:
                    raise RuntimeError(
                        f"Unrecognized publication lock requires owner review: {lock}"
                    )
            # Keep unrecognized or replaced ownership records for review.
            if not os.path.samestat(stale, lock.lstat()):
                raise ValueError(f"Unsafe publication lock changed during recovery: {lock}")
            lock.unlink()

        owner = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            os.write(owner, marker)
            yield
        finally:
            owned = os.fstat(owner)
            os.close(owner)
            validate_path(lock)
            if os.path.samestat(owned, lock.lstat()):
                lock.unlink()
    finally:
        os.close(fd)

def _validate_member_path(name: str, staging_root: Path) -> Path:
    if not name or name.startswith("/") or name.startswith("\\"):
        raise ValueError(f"Unsafe absolute tar member: {name!r}")
    if "\\" in name:
        raise ValueError(f"Unsafe tar member separator: {name!r}")
    posix = PurePosixPath(name)
    if posix.is_absolute() or Path(name).is_absolute():
        raise ValueError(f"Unsafe absolute tar member: {name!r}")
    parts = [part for part in posix.parts if part != "."]
    if not parts or any(part in {"..", ""} or ":" in part for part in parts):
        raise ValueError(f"Unsafe traversal tar member: {name!r}")
    rel = Path(*parts)
    candidate = (staging_root / rel).resolve()
    if not candidate.is_relative_to(staging_root):
        raise ValueError(f"Tar member escapes staging root: {name!r}")
    # Ensure no existing ancestor inside staging_root is a symlink
    cursor = staging_root
    for part in parts[:-1]:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"Symbolic ancestor forbidden: {cursor}")
    return candidate

class CommittedInput:
    # Hide the fixed trailer from gzip and require it before reporting EOF.
    def __init__(self, stream):
        self.stream = stream
        self.tail = b""
        self.complete = False

    def read(self, size):
        if self.complete or not size:
            return b""
        trailer_size = len(STREAM_COMMIT)
        while True:
            chunk = self.stream.read(size + trailer_size - len(self.tail))
            if not chunk:
                if self.tail != STREAM_COMMIT:
                    raise ValueError("Incomplete artifact transfer: sender did not commit.")
                self.complete = True
                return b""
            joined = self.tail + chunk
            data, self.tail = joined[:-trailer_size], joined[-trailer_size:]
            if data:
                return data


try:
    with gzip.GzipFile(fileobj=CommittedInput(sys.stdin.buffer), mode="rb") as gz:
        with tarfile.open(fileobj=gz, mode="r|") as tar:
            members_seen = 0
            is_single_file = False
            seen_paths: set[str] = set()
            staging_root: Path | None = None
            for member in tar:
                if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unsafe tar member type: {member.name!r}")
                members_seen += 1
                if members_seen == 1 and member.name == "__file__" and member.isfile():
                    is_single_file = True
                    src_f = tar.extractfile(member)
                    if src_f is None:
                        raise ValueError("Unreadable file member")
                    with staging.open("xb") as out:
                        shutil.copyfileobj(src_f, out, length=262144)
                        out.flush()
                        os.fsync(out.fileno())
                else:
                    if is_single_file:
                        raise ValueError("Mixed file/dir tar stream")
                    if staging_root is None:
                        staging.mkdir()
                        staging_root = staging.resolve()
                    target = _validate_member_path(member.name, staging_root)
                    rel_key = target.relative_to(staging_root).as_posix()
                    if rel_key in seen_paths:
                        raise ValueError(f"Duplicate tar file member or directory: {rel_key!r}")
                    seen_paths.add(rel_key)
                    if member.isfile():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        src_f = tar.extractfile(member)
                        if src_f is None:
                            raise ValueError(f"Unreadable tar member: {member.name!r}")
                        with target.open("xb") as out:
                            shutil.copyfileobj(src_f, out, length=262144)
                            out.flush()
                            os.fsync(out.fileno())
                    elif member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
        while gz.read(262144):
            pass  # Validate the gzip trailer and wait for sender EOF before publishing.
    if members_seen == 0:
        staging.mkdir()

    hash_content = (
        work_tree_hash if expected_hash.startswith(WORK_TREE_HASH + ":") else _canonical_hash
    )
    actual = hash_content(staging)
    if actual != expected_hash:
        raise ValueError(f"Integrity mismatch: expected={expected_hash}, actual={actual}")

    with publication_lock():
        validate_path(dst)
        validate_path(staging)
        if dst.exists():
            existing_hash = hash_content(dst)
            if existing_hash != expected_hash:
                raise ValueError(
                    f"Immutable publication conflict: destination {dst} exists with "
                    f"hash {existing_hash} (expected {expected_hash})."
                )
        else:
            os.rename(staging, dst)
finally:
    validate_path(stage_dir)
    shutil.rmtree(stage_dir)
""".strip()
)


_ARTIFACT_PATH_PROBE = (
    _PATH_SAFETY_SCRIPT
    + """
import sys
path, role = Path(sys.argv[1]), sys.argv[2]
validate_path(path)
if role == "source":
    if not (path.is_dir() or path.is_file()) or not os.access(path, os.R_OK):
        raise PermissionError("Artifact source is not readable.")
else:
    parent = path.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
        raise PermissionError("Artifact destination storage is not writable.")
print("LF_ARTIFACT_TRANSFER_READY")
"""
)

# The native binary streams run on the initiating cluster. The controller receives
# only the count and bounded diagnostics.
_SITE_COPY_SCRIPT = (
    _STREAM_COMMIT_SCRIPT
    + """
import json, sys
from lambdaforge.controlplane.BinaryCommand import subprocess_stream

sender, receiver = json.loads(sys.argv[1])
with subprocess_stream(sender) as source, subprocess_stream(receiver) as target:
    count = 0
    while chunk := source.stdout.read(262144):
        target.stdin.write(chunk)
        count += len(chunk)
    source.wait()
    target.stdin.write(STREAM_COMMIT)
    target.finish_input()
    target.wait()
print(count)
"""
)


def _run_direct_copy(
    initiator: ProviderEndpointTransport,
    source: ProviderEndpointTransport,
    source_path: str,
    destination: ProviderEndpointTransport,
    destination_path: str,
    expected_hash: str,
) -> int:
    from lambdaforge.data.DatasetTransferRouting import site_ssh

    pack = source._command(_REMOTE_PACK_SCRIPT, source_path)
    unpack = destination._command(_REMOTE_UNPACK_SCRIPT, destination_path, expected_hash)
    if initiator is source:
        if destination._profile is None or destination.is_local:
            raise ValueError("Direct artifact push requires a configured SSH destination.")
        unpack = site_ssh(destination._profile, unpack)
    else:
        if source._profile is None or source.is_local:
            raise ValueError("Direct artifact pull requires a configured SSH source.")
        pack = site_ssh(source._profile, pack)
    result = initiator.transport.run(
        initiator._command(_SITE_COPY_SCRIPT, json.dumps([pack, unpack]), require_managed=True)
    )
    if result.returncode:
        message = SecretRedactor.redact(result.stderr[-4000:])
        if (
            "Unsafe" in message
            or "Integrity mismatch" in message
            or "Immutable publication" in message
        ):
            raise ArtifactIntegrityError(message)
        raise RuntimeError(f"Direct artifact transfer failed: {message}")
    return int(result.stdout.strip().splitlines()[-1])


def _pull_direct_copy(
    destination: ProviderEndpointTransport,
    source: ProviderEndpointTransport,
    source_path: str,
    destination_path: str,
    expected_hash: str,
) -> int:
    return _run_direct_copy(
        destination, source, source_path, destination, destination_path, expected_hash
    )


class _BoundedQueueWriter:
    """File-like sink pushing bounded chunks into a backpressured queue."""

    def __init__(
        self,
        q: queue.Queue[bytes | BaseException | None],
        *,
        chunk_size: int,
        stop_event: threading.Event,
    ) -> None:
        self._q = q
        self._chunk_size = chunk_size
        self._stop = stop_event
        self._buf = bytearray()

    def write(self, data: bytes | bytearray | memoryview) -> int:
        if self._stop.is_set():
            raise TransferCancelledError("Source stream packing cancelled.")
        view = bytes(data)
        self._buf.extend(view)
        while len(self._buf) >= self._chunk_size:
            chunk = bytes(self._buf[: self._chunk_size])
            del self._buf[: self._chunk_size]
            self._put(chunk)
        return len(view)

    def _put(self, item: bytes | BaseException | None) -> None:
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.05)
                return
            except queue.Full:
                continue
        raise TransferCancelledError("Source stream packing cancelled.")

    def flush(self) -> None:
        if self._buf and not self._stop.is_set():
            chunk = bytes(self._buf)
            self._buf.clear()
            self._put(chunk)


class ProviderEndpointTransport:
    """Unified endpoint transport backed by LambdaForge's authoritative ``Transport`` ABC."""

    def __init__(
        self,
        endpoint_name: str,
        transport: Transport,
        *,
        python: str = sys.executable,
        command_prefix: tuple[str, ...] = (),
        is_local: bool = False,
        storage_namespace: str | None = None,
        direct_push_handler: Callable[[str, ProviderEndpointTransport, str, str], int]
        | None = None,
        direct_pull_handler: Callable[[ProviderEndpointTransport, str, str, str], int]
        | None = None,
    ) -> None:
        self.endpoint_name = endpoint_name
        self.transport = transport
        self.python = python
        self.command_prefix = command_prefix
        self._profile: ClusterProfile | None = None
        self.is_local = is_local
        self.storage_namespace = storage_namespace
        self._direct_push_handler = direct_push_handler
        self._direct_pull_handler = direct_pull_handler

    @property
    def supports_direct_push(self) -> bool:
        """Return whether this endpoint has an active direct-push capability."""
        return self._direct_push_handler is not None

    @property
    def supports_direct_pull(self) -> bool:
        """Return whether this endpoint has an active direct-pull capability."""
        return self._direct_pull_handler is not None

    def normalize_path(self, path: str | Path) -> str:
        """Normalize ``path`` strictly inside this endpoint's namespace."""
        return normalize_endpoint_path(path, is_local=self.is_local)

    def exists(self, path: str) -> bool:
        """Return whether a non-symbolic file or directory exists on this endpoint."""
        norm = self.normalize_path(path)
        if self.is_local:
            target = Path(norm)
            return target.exists() and not target.is_symlink()
        result = self.transport.run(self._command(_REMOTE_EXISTS_SCRIPT, norm))
        if result.returncode and (result.returncode != 1 or result.stderr.strip()):
            raise ArtifactIntegrityError(
                f"Cannot inspect {self.endpoint_name!r}:{norm}: {result.stderr.strip()}"
            )
        return result.returncode == 0

    def _command(
        self, script: str, *args: str, require_managed: bool = False
    ) -> tuple[str, ...]:
        """Use the active managed interpreter when the endpoint has been bootstrapped."""
        profile = self._profile
        python = self.python
        if profile is not None and profile.environment == "managed":
            from lambdaforge.data.DatasetTransferRouting import transfer_python
            from lambdaforge.data.errors import MissingManagedEnvironmentError

            try:
                python = transfer_python(profile, self.transport)
            except MissingManagedEnvironmentError:
                if require_managed:
                    raise
        return (*self.command_prefix, python, "-c", script, *args)

    def content_hash(self, path: str) -> str:
        """Compute canonical SHA-256 content hash directly on this endpoint."""
        norm = self.normalize_path(path)
        if self.is_local:
            digest, _size, _files = canonical_path_manifest(Path(norm))
            return digest
        result = self.transport.run(self._command(_REMOTE_HASH_SCRIPT, norm))
        if result.returncode != 0:
            raise FileNotFoundError(
                f"Cannot hash path {norm!r} on endpoint {self.endpoint_name!r}: "
                f"{result.stderr.strip()}"
            )
        digest = result.stdout.strip().splitlines()[-1].strip()
        if not digest.startswith("sha256:"):
            raise ArtifactIntegrityError(
                f"Endpoint {self.endpoint_name!r} returned malformed digest {digest!r}."
            )
        return digest

    def owned_tree_fingerprint(self, path: str) -> str:
        """Hash a self-contained Job directory with the native tree format."""
        norm = self.normalize_path(path)
        result = self.transport.run(
            self._command(
                _PATH_SAFETY_SCRIPT + _WORK_TREE_HASH_SCRIPT
                + "\nimport sys\nprint(work_tree_hash(Path(sys.argv[1])))\n",
                norm,
            ),
            timeout=3600,
        )
        if result.returncode:
            raise ArtifactIntegrityError(SecretRedactor.redact(result.stderr[-2000:]))
        return result.stdout.strip()

    def iter_pack_chunks(
        self,
        source_path: str,
        *,
        chunk_size: int = _CHUNK_BYTES,
        cancel_check: Callable[[], bool] | None = None,
    ) -> Iterator[bytes]:
        """Yield bounded gzip-tar chunks incrementally without materializing the full artifact."""
        norm = self.normalize_path(source_path)
        if self.is_local:
            src = Path(norm)
            if src.is_symlink() or not src.exists():
                raise FileNotFoundError(f"Transfer source missing or symbolic: {src}")
            chunk_q: queue.Queue[bytes | BaseException | None] = queue.Queue(
                maxsize=_STREAM_QUEUE_DEPTH
            )
            stop_event = threading.Event()

            def _producer() -> None:
                writer = _BoundedQueueWriter(chunk_q, chunk_size=chunk_size, stop_event=stop_event)
                try:
                    with gzip.GzipFile(fileobj=writer, mode="wb", mtime=0) as gz:
                        with tarfile.open(fileobj=gz, mode="w|") as tar:
                            if src.is_file():
                                tar.add(src, arcname="__file__", recursive=False)
                            else:
                                for child in sorted(
                                    src.rglob("*"), key=lambda c: c.relative_to(src).as_posix()
                                ):
                                    if stop_event.is_set():
                                        raise TransferCancelledError("Source stream cancelled.")
                                    if child.is_symlink():
                                        raise ArtifactIntegrityError(f"Symlink forbidden: {child}")
                                    tar.add(
                                        child,
                                        arcname=child.relative_to(src).as_posix(),
                                        recursive=False,
                                    )
                    writer.flush()
                    writer._put(None)
                except BaseException as exc:
                    try:
                        writer._put(exc)
                    except TransferCancelledError:
                        pass

            worker = threading.Thread(target=_producer, daemon=True)
            worker.start()
            try:
                while True:
                    if cancel_check is not None and cancel_check():
                        stop_event.set()
                        raise TransferCancelledError(
                            f"Source streaming from {self.endpoint_name!r}:{norm} cancelled."
                        )
                    item = chunk_q.get()
                    if item is None:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    yield item
            finally:
                stop_event.set()
                worker.join(timeout=2.0)
            return

        with self.transport.stream(self._command(_REMOTE_PACK_SCRIPT, norm)) as proc:
            while True:
                if cancel_check is not None and cancel_check():
                    raise TransferCancelledError(
                        f"Source streaming from {self.endpoint_name!r}:{norm} cancelled."
                    )
                block = proc.stdout.read(chunk_size)
                if not block:
                    break
                yield block
            proc.wait()

    def stream_unpack_atomic(
        self,
        payload_chunks: Iterable[bytes],
        destination_path: str,
        *,
        expected_hash: str,
        total_bytes: int = 0,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> int:
        """Stream bounded chunks into atomic staging, validate safely, verify hash, and publish."""
        norm = self.normalize_path(destination_path)
        transferred = 0
        with self.transport.stream(
            self._command(_REMOTE_UNPACK_SCRIPT, norm, expected_hash)
        ) as proc:
            try:
                for chunk in payload_chunks:
                    if cancel_check is not None and cancel_check():
                        raise TransferCancelledError(
                            f"Transfer to {self.endpoint_name!r}:{norm} was cancelled."
                        )
                    proc.stdin.write(chunk)
                    proc.stdin.flush()
                    transferred += len(chunk)
                    if progress_callback is not None:
                        progress_callback(transferred, total_bytes or transferred)
                if cancel_check is not None and cancel_check():
                    raise TransferCancelledError(
                        f"Transfer to {self.endpoint_name!r}:{norm} was cancelled."
                    )
                proc.stdin.write(_STREAM_COMMIT)
                proc.finish_input()
            except TransferCancelledError:
                proc.finish_input()
                try:
                    proc.wait()
                except RuntimeError:
                    pass
                raise
            except Exception:
                try:
                    proc.finish_input()
                except Exception:
                    pass
                try:
                    proc.wait()
                except RuntimeError:
                    pass
                raise
            try:
                proc.wait()
            except RuntimeError as exc:
                msg = str(exc)
                if any(
                    marker in msg
                    for marker in (
                        "Integrity mismatch",
                        "Symlink",
                        "Unsafe",
                        "escapes staging root",
                        "Duplicate tar file member",
                        "Immutable publication conflict",
                        "Incomplete artifact transfer",
                    )
                ):
                    raise ArtifactIntegrityError(
                        f"Integrity/safety check failed on {self.endpoint_name!r}:{norm}: {msg}"
                    ) from exc
                raise
        return transferred

    def transfer_to(
        self,
        source_path: str,
        destination_transport: EndpointTransport,
        destination_path: str,
        *,
        expected_hash: str,
        route: TransferRoute = TransferRoute.LOCAL_COPY,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> int:
        """Execute physical byte movement strictly according to the authorized ``route``.

        Never falls back to controller relay when a DIRECT or DIRECT_PULL capability is absent.
        """
        if cancel_check is not None and cancel_check():
            raise TransferCancelledError("Transfer cancelled before start.")
        src_norm = self.normalize_path(source_path)
        dst_norm = destination_transport.normalize_path(destination_path)

        if not isinstance(destination_transport, ProviderEndpointTransport):
            raise NotImplementedError(
                f"Transfer from {self.endpoint_name!r} to "
                f"{destination_transport.endpoint_name!r} requires ProviderEndpointTransport."
            )

        # 1. Direct cluster-to-cluster push: MUST fail closed if handler absent!
        if route == TransferRoute.DIRECT:
            if self._direct_push_handler is None:
                raise RuntimeError(
                    f"Direct push route from {self.endpoint_name!r} to "
                    f"{destination_transport.endpoint_name!r} has no supported push handler; "
                    "refusing unauthorized controller relay."
                )
            transferred = self._direct_push_handler(
                src_norm, destination_transport, dst_norm, expected_hash
            )
            if progress_callback is not None:
                progress_callback(transferred, transferred)
            return transferred

        # 2. Destination-initiated direct pull: MUST fail closed if handler absent!
        if route == TransferRoute.DIRECT_PULL:
            if destination_transport._direct_pull_handler is None:
                raise RuntimeError(
                    f"Direct pull route from {self.endpoint_name!r} to "
                    f"{destination_transport.endpoint_name!r} has no supported pull handler; "
                    "refusing unauthorized controller relay."
                )
            transferred = destination_transport._direct_pull_handler(
                self, src_norm, dst_norm, expected_hash
            )
            if progress_callback is not None:
                progress_callback(transferred, transferred)
            return transferred

        # 3. Genuinely bounded streaming for LOCAL_COPY, CONTROLLER_TO_CLUSTER,
        #    CLUSTER_TO_CONTROLLER, and explicitly authorized RELAY
        if route not in {
            TransferRoute.LOCAL_COPY,
            TransferRoute.CONTROLLER_TO_CLUSTER,
            TransferRoute.CLUSTER_TO_CONTROLLER,
            TransferRoute.RELAY,
        }:
            raise ValueError(f"Unsupported physical transfer route: {route!r}")

        chunks = self.iter_pack_chunks(src_norm, cancel_check=cancel_check)
        return destination_transport.stream_unpack_atomic(
            chunks,
            dst_norm,
            expected_hash=expected_hash,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )


class LocalEndpointTransport(ProviderEndpointTransport):
    """Thin local endpoint adapter over ``LocalTransport`` (no duplicate copy engine)."""

    def __init__(
        self,
        endpoint_name: str = "local",
        *,
        storage_namespace: str | None = None,
    ) -> None:
        def _local_direct_push(
            src_norm: str,
            dst_transport: ProviderEndpointTransport,
            dst_norm: str,
            expected_hash: str,
        ) -> int:
            if not dst_transport.is_local:
                raise RuntimeError(
                    f"LocalEndpointTransport {self.endpoint_name!r} cannot direct-push to remote "
                    f"endpoint {dst_transport.endpoint_name!r}."
                )
            return dst_transport.stream_unpack_atomic(
                self.iter_pack_chunks(src_norm),
                dst_norm,
                expected_hash=expected_hash,
            )

        super().__init__(
            endpoint_name=endpoint_name,
            transport=LocalTransport(),
            python=sys.executable,
            is_local=True,
            storage_namespace=storage_namespace,
            direct_push_handler=_local_direct_push,
        )


@dataclass(frozen=True, slots=True)
class TransferPlan:
    """Immutable transfer plan distinguishing verified replicas from required byte movement."""

    artifact_id: str
    content_hash: str
    source_endpoint: str
    source_path: str
    destination_endpoint: str
    destination_path: str
    route: TransferRoute
    size_bytes: int
    requires_transfer: bool
    reason: str
    current_integrity_verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "content_hash": self.content_hash,
            "source_endpoint": self.source_endpoint,
            "source_path": self.source_path,
            "destination_endpoint": self.destination_endpoint,
            "destination_path": self.destination_path,
            "route": self.route.value,
            "size_bytes": self.size_bytes,
            "requires_transfer": self.requires_transfer,
            "reason": self.reason,
            "current_integrity_verified": self.current_integrity_verified,
        }


@dataclass(frozen=True, slots=True)
class TransferReceipt:
    """Verified outcome of an executed artifact/dataset transfer."""

    plan: TransferPlan
    transferred_bytes: int
    deduplicated: bool
    verified: bool
    attempts: int = 1
    metadata_repaired: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan.to_dict(),
            "transferred_bytes": self.transferred_bytes,
            "deduplicated": self.deduplicated,
            "verified": self.verified,
            "attempts": self.attempts,
            "metadata_repaired": self.metadata_repaired,
        }


class TransferService:
    """Unified planner and executor for content-addressed dataset and artifact transfers."""

    def __init__(
        self,
        artifacts: ArtifactService,
        *,
        transports: Mapping[str, EndpointTransport] | None = None,
        direct_endpoints: set[tuple[str, str]] | None = None,
        pull_endpoints: set[tuple[str, str]] | None = None,
    ) -> None:
        self.artifacts = artifacts
        self._configured_routes_restricted = (
            direct_endpoints is not None or pull_endpoints is not None
        )
        self._transports: dict[str, EndpointTransport] = dict(transports or {})
        self.direct_endpoints: set[tuple[str, str]] = set(direct_endpoints or ())
        self.pull_endpoints: set[tuple[str, str]] = set(pull_endpoints or ())

    def register_transport(self, endpoint: str, transport: EndpointTransport) -> None:
        """Register an explicit endpoint transport implementation."""
        self._transports[endpoint] = transport

    def register_cluster_profile(
        self,
        profile: Any,
        transport: Transport,
        *,
        storage_namespace: str | None = None,
        direct_push_handler: Callable[[str, ProviderEndpointTransport, str, str], int]
        | None = None,
        direct_pull_handler: Callable[[ProviderEndpointTransport, str, str, str], int]
        | None = None,
    ) -> ProviderEndpointTransport:
        """Register a configured ``ClusterProfile`` backed by its provider ``Transport``."""
        is_local = getattr(profile, "transport", None) == "local"
        ep = ProviderEndpointTransport(
            endpoint_name=str(profile.name),
            transport=transport,
            python=str(getattr(profile, "python", sys.executable) or sys.executable),
            is_local=is_local,
            command_prefix=tuple(getattr(profile, "command_prefix", ())),
            storage_namespace=storage_namespace,
            direct_push_handler=direct_push_handler,
            direct_pull_handler=direct_pull_handler,
        )
        self.register_transport(ep.endpoint_name, ep)
        return ep

    @classmethod
    def from_cluster_catalog(
        cls,
        artifacts: ArtifactService,
        catalog: Any,
        *,
        factory: Any | None = None,
        direct_endpoints: set[tuple[str, str]] | None = None,
        pull_endpoints: set[tuple[str, str]] | None = None,
    ) -> TransferService:
        """Construct a ``TransferService`` pre-registered with all configured cluster profiles."""
        from lambdaforge.controlplane.ControlPlaneFactory import ControlPlaneFactory

        provider_factory = factory or ControlPlaneFactory()
        service = cls(
            artifacts,
            direct_endpoints=direct_endpoints,
            pull_endpoints=pull_endpoints,
        )
        for name in catalog.names():
            profile = catalog.get(name)
            try:
                transport = provider_factory.transport(profile)
            except Exception:
                continue
            endpoint = service.register_cluster_profile(profile, transport)
            endpoint._profile = profile
            if profile.transport == "ssh":
                endpoint._direct_push_handler = partial(_run_direct_copy, endpoint, endpoint)
                endpoint._direct_pull_handler = partial(_pull_direct_copy, endpoint)
        return service

    def _transport_for(self, endpoint: str) -> EndpointTransport:
        if endpoint in self._transports:
            return self._transports[endpoint]
        if endpoint == "local":
            return LocalEndpointTransport("local")
        raise KeyError(
            f"Unregistered endpoint transport {endpoint!r}. "
            "Register an explicit EndpointTransport rather than treating remote endpoints as local."
        )

    def _select_route(
        self,
        src_transport: EndpointTransport,
        dst_transport: EndpointTransport,
        *,
        source_path: str,
        destination_path: str,
        allow_relay: bool,
    ) -> tuple[TransferRoute, str]:
        src = src_transport.endpoint_name
        dst = dst_transport.endpoint_name
        if src == dst:
            return TransferRoute.LOCAL_COPY, "Same-endpoint streaming atomic copy."
        if (
            src_transport.storage_namespace is not None
            and src_transport.storage_namespace == dst_transport.storage_namespace
        ):
            return (
                TransferRoute.SHARED_STORAGE,
                f"Endpoints share storage namespace {src_transport.storage_namespace!r}.",
            )
        if src_transport.is_local and not dst_transport.is_local:
            return (
                TransferRoute.CONTROLLER_TO_CLUSTER,
                "Controller-to-cluster streaming push.",
            )
        if not src_transport.is_local and dst_transport.is_local:
            return (
                TransferRoute.CLUSTER_TO_CONTROLLER,
                "Cluster-to-controller streaming pull.",
            )
        if (
            isinstance(src_transport, ProviderEndpointTransport)
            and isinstance(dst_transport, ProviderEndpointTransport)
            and src_transport._profile is not None
            and dst_transport._profile is not None
        ):
            route, reason = self._configured_route(
                src_transport, dst_transport, source_path, destination_path
            )
            if route is not None:
                return route, reason
            if allow_relay:
                return TransferRoute.RELAY, f"Explicit controller relay authorized. {reason}"
            raise ValueError(reason)
        # Directional authorization ONLY: (src, dst) does NOT authorize (dst, src)!
        if (src, dst) in self.direct_endpoints:
            if getattr(src_transport, "supports_direct_push", False):
                return TransferRoute.DIRECT, "Direct endpoint-to-endpoint push route authorized."
            if not allow_relay:
                raise ValueError(
                    f"Direct push route ({src!r} -> {dst!r}) lacks a supported push capability "
                    "on the source transport, and relay fallback is disabled (allow_relay=False)."
                )
        if (src, dst) in self.pull_endpoints:
            if getattr(dst_transport, "supports_direct_pull", False):
                return (
                    TransferRoute.DIRECT_PULL,
                    "Destination-initiated direct pull route authorized.",
                )
            if not allow_relay:
                raise ValueError(
                    f"Direct pull route ({src!r} -> {dst!r}) lacks a supported pull capability "
                    "on the destination transport, and relay fallback is disabled."
                )
        if allow_relay:
            return TransferRoute.RELAY, "Explicit controller relay fallback authorized."
        raise ValueError(
            f"No authorized direct push/pull route from {src!r} to {dst!r}, "
            "and relay fallback is disabled (allow_relay=False)."
        )

    def _configured_route(
        self,
        source: ProviderEndpointTransport,
        destination: ProviderEndpointTransport,
        source_path: str,
        destination_path: str,
    ) -> tuple[TransferRoute | None, str]:
        from lambdaforge.data.DatasetTransferRouting import (
            classify_route_failure,
            probe_site_peer,
            site_directions,
            site_ssh,
        )

        origin, target = source._profile, destination._profile
        assert origin is not None and target is not None
        diagnostics = []
        for mode, host, peer in site_directions(origin, target):
            push = mode == "direct-ssh"
            allowed = self.direct_endpoints if push else self.pull_endpoints
            if self._configured_routes_restricted and (origin.name, target.name) not in allowed:
                continue
            initiator, other = (source, destination) if push else (destination, source)
            if not (initiator.supports_direct_push if push else initiator.supports_direct_pull):
                continue
            own_args = (source_path, "source") if push else (destination_path, "destination")
            peer_args = (destination_path, "destination") if push else (source_path, "source")
            try:
                own = initiator.transport.run(
                    initiator._command(
                        "from lambdaforge.controlplane.BinaryCommand import subprocess_stream\n"
                        + _ARTIFACT_PATH_PROBE,
                        *own_args,
                        require_managed=True,
                    ),
                    timeout=15,
                )
                if own.returncode or own.stdout.strip() != "LF_ARTIFACT_TRANSFER_READY":
                    raise RuntimeError(own.stderr[-1500:] or "Unexpected initiating host response.")
                result = probe_site_peer(
                    initiator.transport,
                    site_ssh(peer, other._command(_ARTIFACT_PATH_PROBE, *peer_args)),
                )
                if result.returncode or result.stdout.strip() != "LF_ARTIFACT_TRANSFER_READY":
                    raise RuntimeError(result.stderr[-1500:] or "Unexpected peer response.")
                route = TransferRoute.DIRECT if push else TransferRoute.DIRECT_PULL
                return route, f"Verified peer SSH {mode} initiated by {host.name!r}."
            except (OSError, RuntimeError, ValueError) as error:
                message = SecretRedactor.redact(str(error))[-1500:]
                diagnostics.append(f"{mode} ({classify_route_failure(message)}): {message}")
        return (
            None,
            f"No verified direct push/pull route from {origin.name!r} to {target.name!r}. "
            + " ".join(diagnostics),
        )

    def owned_tree_fingerprint(self, endpoint: str, path: str) -> str:
        transport = self._transport_for(endpoint)
        if not isinstance(transport, ProviderEndpointTransport):
            raise TypeError("Job archives require a native provider endpoint.")
        return transport.owned_tree_fingerprint(path)

    def copy_owned_path(
        self,
        *,
        source_endpoint: str,
        source_path: str,
        destination_endpoint: str,
        destination_path: str,
        expected_hash: str,
        allow_relay: bool = False,
    ) -> None:
        """Publish verified bytes for an owner that maintains its own placement index."""
        source = self._transport_for(source_endpoint)
        destination = self._transport_for(destination_endpoint)
        source_path = source.normalize_path(source_path)
        destination_path = destination.normalize_path(destination_path)
        if destination.exists(destination_path):
            if self.owned_tree_fingerprint(destination_endpoint, destination_path) != expected_hash:
                raise ArtifactIntegrityError("Archive destination contains conflicting content.")
            return
        if source_endpoint == destination_endpoint or source.is_local and destination.is_local:
            if not isinstance(source, ProviderEndpointTransport):
                raise TypeError("Same-host archive requires a provider endpoint.")
            # Keep both ends of the binary stream on the storage host.
            pack = source._command(_REMOTE_PACK_SCRIPT, source_path)
            unpack = source._command(_REMOTE_UNPACK_SCRIPT, destination_path, expected_hash)
            result = source.transport.run(
                source._command(_SITE_COPY_SCRIPT, json.dumps([pack, unpack])), timeout=3600
            )
            if result.returncode:
                raise ArtifactIntegrityError(SecretRedactor.redact(result.stderr[-2000:]))
        else:
            route, _ = self._select_route(
                source,
                destination,
                source_path=source_path,
                destination_path=destination_path,
                allow_relay=allow_relay,
            )
            source.transfer_to(
                source_path,
                destination,
                destination_path,
                expected_hash=expected_hash,
                route=route,
            )
        if self.owned_tree_fingerprint(destination_endpoint, destination_path) != expected_hash:
            raise ArtifactIntegrityError("Archive failed post-publication verification.")

    def plan(
        self,
        artifact_id: str,
        *,
        destination_endpoint: str,
        destination_path: str | Path,
        preferred_source_endpoint: str | None = None,
        allow_relay: bool = False,
        verify_existing: bool = True,
    ) -> TransferPlan:
        """Build an explicit transfer plan with endpoint-namespaced paths and live attestation."""
        record = self.artifacts.get(artifact_id)
        if record is None:
            raise KeyError(f"Unknown artifact: {artifact_id!r}")

        dest_transport = self._transport_for(destination_endpoint)
        dest_path_str = dest_transport.normalize_path(destination_path)

        existing = next(
            (
                loc
                for loc in record.locations
                if loc.endpoint == destination_endpoint and loc.available
            ),
            None,
        )
        if existing is not None and dest_transport.exists(existing.path):
            if verify_existing:
                actual_hash = dest_transport.content_hash(existing.path)
                if actual_hash != record.manifest.content_hash:
                    raise ArtifactIntegrityError(
                        f"Existing replica for {artifact_id!r} on {destination_endpoint!r} "
                        f"at {existing.path} is corrupt or modified: "
                        f"expected={record.manifest.content_hash}, actual={actual_hash}. "
                        "Refusing to treat corrupt replica as valid."
                    )
                return TransferPlan(
                    artifact_id=artifact_id,
                    content_hash=record.manifest.content_hash,
                    source_endpoint=existing.endpoint,
                    source_path=existing.path,
                    destination_endpoint=destination_endpoint,
                    destination_path=existing.path,
                    route=TransferRoute.ALREADY_PRESENT,
                    size_bytes=record.manifest.size_bytes,
                    requires_transfer=False,
                    reason="Current physical bytes verified against immutable manifest.",
                    current_integrity_verified=True,
                )
            return TransferPlan(
                artifact_id=artifact_id,
                content_hash=record.manifest.content_hash,
                source_endpoint=existing.endpoint,
                source_path=existing.path,
                destination_endpoint=destination_endpoint,
                destination_path=existing.path,
                route=TransferRoute.ALREADY_PRESENT,
                size_bytes=record.manifest.size_bytes,
                requires_transfer=False,
                reason="Historical replica present (unverified by caller policy).",
                current_integrity_verified=False,
            )

        candidates = [loc for loc in record.locations if loc.available]
        if not candidates:
            raise FileNotFoundError(f"No available source location for artifact {artifact_id!r}.")

        # When the caller explicitly pins preferred_source_endpoint and a replica exists there,
        # honor it strictly (fail closed rather than silently substituting another source).
        if preferred_source_endpoint is not None:
            preferred = [loc for loc in candidates if loc.endpoint == preferred_source_endpoint]
            if preferred:
                candidates = preferred

        # Multi-replica source selection: respect preferred_source_endpoint first, otherwise
        # prefer direct/shared-storage/local routes over relay or unavailable routes.
        route_priority = {
            TransferRoute.SHARED_STORAGE: 0,
            TransferRoute.LOCAL_COPY: 1,
            TransferRoute.DIRECT: 2,
            TransferRoute.DIRECT_PULL: 3,
            TransferRoute.CONTROLLER_TO_CLUSTER: 4,
            TransferRoute.CLUSTER_TO_CONTROLLER: 4,
            TransferRoute.RELAY: 5,
        }
        viable: list[
            tuple[
                int,
                int,
                ArtifactLocation,
                ProviderEndpointTransport | EndpointTransport,
                TransferRoute,
                str,
            ]
        ] = []
        last_route_error: Exception | None = None
        for cand in candidates:
            try:
                cand_transport = self._transport_for(cand.endpoint)
                cand_route, cand_reason = self._select_route(
                    cand_transport,
                    dest_transport,
                    source_path=cand_transport.normalize_path(cand.path),
                    destination_path=dest_path_str,
                    allow_relay=allow_relay,
                )
            except (KeyError, ValueError) as exc:
                last_route_error = exc
                continue
            pref_rank = (
                0
                if (
                    preferred_source_endpoint is not None
                    and cand.endpoint == preferred_source_endpoint
                )
                else 1
            )
            viable.append(
                (
                    pref_rank,
                    route_priority.get(cand_route, 9),
                    cand,
                    cand_transport,
                    cand_route,
                    cand_reason,
                )
            )
        if not viable:
            if last_route_error is not None:
                raise last_route_error
            raise ValueError(
                f"No authorized route to {destination_endpoint!r} from any available replica."
            )
        viable.sort(key=lambda item: (item[0], item[1]))
        _pref, _prio, source, src_transport, route, reason = viable[0]

        # Shared storage with already-accessible exact content requires zero byte copy
        if route == TransferRoute.SHARED_STORAGE and dest_transport.exists(source.path):
            actual_hash = dest_transport.content_hash(source.path)
            if actual_hash == record.manifest.content_hash:
                return TransferPlan(
                    artifact_id=artifact_id,
                    content_hash=record.manifest.content_hash,
                    source_endpoint=source.endpoint,
                    source_path=source.path,
                    destination_endpoint=destination_endpoint,
                    destination_path=source.path,
                    route=TransferRoute.SHARED_STORAGE,
                    size_bytes=record.manifest.size_bytes,
                    requires_transfer=False,
                    reason=reason,
                    current_integrity_verified=True,
                )

        return TransferPlan(
            artifact_id=artifact_id,
            content_hash=record.manifest.content_hash,
            source_endpoint=source.endpoint,
            source_path=source.path,
            destination_endpoint=destination_endpoint,
            destination_path=dest_path_str,
            route=route,
            size_bytes=record.manifest.size_bytes,
            requires_transfer=True,
            reason=reason,
            current_integrity_verified=False,
        )

    def execute(
        self,
        plan: TransferPlan,
        *,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        max_retries: int = 2,
    ) -> TransferReceipt:
        """Execute a transfer plan through registered provider transports.

        Revalidates route capabilities and destination integrity at execution time.
        """
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative.")
        dest_transport = self._transport_for(plan.destination_endpoint)

        if not plan.requires_transfer:
            if not dest_transport.exists(plan.destination_path):
                raise FileNotFoundError(
                    f"Planned {plan.route.value} replica is now missing on "
                    f"{plan.destination_endpoint!r}: {plan.destination_path}"
                )
            actual = dest_transport.content_hash(plan.destination_path)
            if actual != plan.content_hash:
                raise ArtifactIntegrityError(
                    f"Replica at {plan.destination_path} was modified after planning: "
                    f"expected={plan.content_hash}, actual={actual}. "
                    "Stale transfer attestation rejected."
                )
            if plan.route == TransferRoute.SHARED_STORAGE:
                self.artifacts.add_location(
                    plan.artifact_id,
                    ArtifactLocation(
                        endpoint=plan.destination_endpoint,
                        path=plan.destination_path,
                        verified=True,
                    ),
                )
            return TransferReceipt(
                plan=plan,
                transferred_bytes=0,
                deduplicated=True,
                verified=True,
                attempts=1,
            )

        src_transport = self._transport_for(plan.source_endpoint)
        # Revalidate direct capabilities at execution time before moving bytes
        if plan.route == TransferRoute.DIRECT and not getattr(
            src_transport, "supports_direct_push", False
        ):
            raise RuntimeError(
                f"Direct push capability unavailable on {plan.source_endpoint!r}; "
                "refusing unauthorized controller relay."
            )
        if plan.route == TransferRoute.DIRECT_PULL and not getattr(
            dest_transport, "supports_direct_pull", False
        ):
            raise RuntimeError(
                f"Direct pull capability unavailable on {plan.destination_endpoint!r}; "
                "refusing unauthorized controller relay."
            )

        if not src_transport.exists(plan.source_path):
            raise FileNotFoundError(
                f"Transfer source missing on {plan.source_endpoint!r}: {plan.source_path}"
            )

        # Safe unambiguous metadata repair / deduplication if destination already has exact bytes
        if dest_transport.exists(plan.destination_path):
            actual_hash = dest_transport.content_hash(plan.destination_path)
            if actual_hash == plan.content_hash:
                self.artifacts.add_location(
                    plan.artifact_id,
                    ArtifactLocation(
                        endpoint=plan.destination_endpoint,
                        path=plan.destination_path,
                        verified=True,
                    ),
                )
                return TransferReceipt(
                    plan=plan,
                    transferred_bytes=0,
                    deduplicated=True,
                    verified=True,
                    attempts=1,
                    metadata_repaired=True,
                )
            raise ArtifactIntegrityError(
                f"Destination {plan.destination_path} already exists with conflicting content "
                f"hash {actual_hash} (expected {plan.content_hash}). "
                "Refusing destructive overwrite."
            )

        attempts = 0
        last_error: Exception | None = None
        transferred = 0
        while attempts <= max_retries:
            attempts += 1
            if cancel_check is not None and cancel_check():
                raise TransferCancelledError(
                    f"Transfer of {plan.artifact_id!r} cancelled before attempt {attempts}."
                )
            try:
                transferred = src_transport.transfer_to(
                    plan.source_path,
                    dest_transport,
                    plan.destination_path,
                    expected_hash=plan.content_hash,
                    route=plan.route,
                    progress_callback=progress_callback,
                    cancel_check=cancel_check,
                )
                last_error = None
                break
            except (ArtifactIntegrityError, TransferCancelledError):
                raise
            except (OSError, RuntimeError, TimeoutError) as exc:
                last_error = exc
                if attempts > max_retries:
                    raise
        if last_error is not None:
            raise last_error

        # Final destination attestation before registering location
        verified_hash = dest_transport.content_hash(plan.destination_path)
        if verified_hash != plan.content_hash:
            raise ArtifactIntegrityError(
                f"Post-transfer destination verification failed on {plan.destination_endpoint!r}: "
                f"expected={plan.content_hash}, actual={verified_hash}."
            )
        self.artifacts.add_location(
            plan.artifact_id,
            ArtifactLocation(
                endpoint=plan.destination_endpoint,
                path=plan.destination_path,
                verified=True,
            ),
        )
        return TransferReceipt(
            plan=plan,
            transferred_bytes=transferred,
            deduplicated=False,
            verified=True,
            attempts=attempts,
        )


__all__ = [
    "EndpointTransport",
    "LocalEndpointTransport",
    "ProviderEndpointTransport",
    "TransferCancelledError",
    "TransferPlan",
    "TransferReceipt",
    "TransferRoute",
    "TransferService",
    "normalize_endpoint_path",
]
