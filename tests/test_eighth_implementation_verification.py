"""Eighth-implementation verification tests:
1. End-to-end ControlPlane remote artifact placement, Job-scoped bindings (bundle untouched),
   and registry-free remote worker execution + tamper rejection.
2. Multi-replica source selection preferring direct routes over relay/unavailable replicas.
3. Local symbolic ancestor rejection and portable publication locking.
4. Standard PEP 508 disjunction marker evaluation (python_version >= '3.10' or extra == 'neural').
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from packaging.markers import default_environment

from lambdaforge.artifacts import (
    ArtifactIntegrityError,
    ArtifactKind,
    ArtifactLocation,
    ArtifactService,
    LocalEndpointTransport,
    ProviderEndpointTransport,
    TransferRoute,
    TransferService,
)
from lambdaforge.artifacts.transfers import _REMOTE_UNPACK_SCRIPT, _STREAM_COMMIT
from lambdaforge.controlplane.BinaryCommand import BinaryCommand, subprocess_stream
from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.CommandResult import CommandResult
from lambdaforge.controlplane.ControlPlane import ControlPlane
from lambdaforge.controlplane.CudaCompatibilityResolver import (
    UnresolvedDependencyMetadataError,
    project_requires_pytorch,
    target_requires_pytorch,
)
from lambdaforge.controlplane.JobService import JobService
from lambdaforge.controlplane.JobStore import JobStore
from lambdaforge.controlplane.LocalTransport import LocalTransport
from lambdaforge.controlplane.python_runtime import PythonRuntime
from lambdaforge.controlplane.Transport import Transport
from lambdaforge.ProjectContext import ProjectContext
from lambdaforge.work import WorkConfig, WorkRunner


class _RemoteNamespaceTransport(Transport):
    """Independently namespaced remote POSIX Transport for ControlPlane submission tests."""

    def __init__(self, backing_root: Path) -> None:
        self.backing_root = backing_root.resolve()
        self.backing_root.mkdir(parents=True, exist_ok=True)

    def map_remote(self, remote_path: str) -> Path:
        assert remote_path.startswith("/"), f"Expected absolute POSIX path, got {remote_path!r}"
        return self.backing_root / remote_path.lstrip("/")

    def _rewrite(self, command: Sequence[str]) -> list[str]:
        argv = list(command)
        # Rewrite absolute POSIX paths starting with /remote-ws/ into backing_root
        out: list[str] = []
        for token in argv:
            if isinstance(token, str) and token.startswith("/remote-ws"):
                out.append(str(self.map_remote(token)))
            else:
                out.append(token)
        return out

    def run(
        self,
        command: Sequence[str],
        *,
        cwd: str | Path | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        argv = self._rewrite(command)
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
        return CommandResult(proc.returncode, proc.stdout, proc.stderr)

    def put(self, source: str | Path, destination: str | Path) -> None:
        src = Path(source)
        dst = self.map_remote(str(destination))
        if dst.exists():
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

    @contextmanager
    def stream(self, command: Sequence[str]) -> Iterator[BinaryCommand]:
        argv = self._rewrite(command)
        with subprocess_stream(argv) as proc:
            yield proc


# ---------------------------------------------------------------------------
# 1. End-to-end ControlPlane remote artifact bindings + registry-free worker (§2 & §6)
# ---------------------------------------------------------------------------
def test_controlplane_remote_submit_stages_job_artifact_bindings_and_worker_runs_without_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A remote Work verifies artifacts using Job-scoped bindings without a registry."""
    controller_proj = tmp_path / "controller_proj"
    controller_proj.mkdir()
    (controller_proj / "pyproject.toml").write_text(
        '[project]\nname="remote-art-proj"\nversion="0.1.0"\n'
        '[tool.lambdaforge]\nproject_id="remote-art-proj"\n',
        encoding="utf-8",
    )
    (controller_proj / "remote_work.py").write_text(
        "import json\nfrom pathlib import Path\nfrom lambdaforge.work import Work\n\n"
        "class RemoteArtifactWork(Work):\n"
        "    def run(self, data: Path) -> dict:\n"
        "        payload = json.loads(data.read_text(encoding='utf-8'))\n"
        "        return {\n"
        "            'sum': sum(payload['nums']),\n"
        "            'kind': self.inputs['data'].kind,\n"
        "            'content_id': self.inputs['data'].content_id,\n"
        "        }\n",
        encoding="utf-8",
    )

    # Publish an immutable artifact in the controller's private .lambdaforge/artifacts registry
    artifacts = ArtifactService(controller_proj / ".lambdaforge" / "artifacts")
    raw_data = controller_proj / "raw_nums.json"
    raw_data.write_text(json.dumps({"nums": [11, 22, 33]}), encoding="utf-8")
    art_record = artifacts.publish(
        raw_data,
        kind=ArtifactKind.DATASET,
        owner="researcher",
        endpoint="local",
        artifact_id="remote-ds-v1",
    )

    cfg_path = controller_proj / "remote_study.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "remote-artifact-work",
                "run": "remote_work.RemoteArtifactWork",
                "with": {"data": {"artifact": "remote-ds-v1"}},
            }
        ),
        encoding="utf-8",
    )

    remote_backing = tmp_path / "remote_cluster_fs"
    remote_transport = _RemoteNamespaceTransport(remote_backing)
    remote_profile = ClusterProfile(
        name="remote-sim",
        transport="ssh",
        host="sim.internal",
        scheduler="local",
        environment="existing",
        python=sys.executable,
        workspace="/remote-ws",
    )
    local_profile = ClusterProfile(
        name="local",
        transport="local",
        scheduler="local",
        environment="existing",
        python=sys.executable,
        workspace=str(controller_proj),
    )
    project_ctx = ProjectContext.discover(controller_proj)
    catalog = ClusterCatalog(
        {"local": local_profile, "remote-sim": remote_profile},
        project=project_ctx,
    )

    submitted_commands: list[tuple[str, ...]] = []

    class _FakeScheduler:
        def submit(
            self, command: Sequence[str], resources: Any, work_dir: Any, **kwargs: Any
        ) -> Any:
            submitted_commands.append(tuple(command))
            from lambdaforge.controlplane.jobs import JobState
            from lambdaforge.controlplane.Scheduler import SchedulerSubmission

            return SchedulerSubmission(scheduler_id="sim-pid-1", state=JobState.RUNNING)

    class _FakeFactory:
        def transport(self, profile: ClusterProfile) -> Transport:
            if profile.transport == "local":
                from lambdaforge.controlplane.LocalTransport import LocalTransport

                return LocalTransport()
            return remote_transport

        def scheduler(self, profile: ClusterProfile, transport: Transport) -> Any:
            return _FakeScheduler()

        def environment_provider(self, profile: ClusterProfile) -> Any:
            from lambdaforge.controlplane.ExistingEnvironmentProvider import (
                ExistingEnvironmentProvider,
            )

            return ExistingEnvironmentProvider()

    factory = _FakeFactory()
    job_store = JobStore(controller_proj / ".lambdaforge" / "jobs")
    jobs = JobService(catalog, store=job_store, factory=factory)  # type: ignore[arg-type]
    cp = ControlPlane(catalog, jobs=jobs, factory=factory)  # type: ignore[arg-type]

    sys.path.insert(0, str(controller_proj))
    try:
        handle, bundle = cp.submit(cfg_path, cluster="remote-sim")
    finally:
        sys.path.remove(str(controller_proj))

    # 1. Job-specific bindings stay outside the sealed bundle.
    assert not (bundle.directory / "artifact-bindings.json").exists()

    # 2. Remote command MUST receive LAMBDAFORGE_ARTIFACT_BINDINGS_PATH pointing to Job dir!
    assert len(submitted_commands) == 1
    cmd = submitted_commands[0]
    env_arg = next(
        (tok for tok in cmd if tok.startswith("LAMBDAFORGE_ARTIFACT_BINDINGS_PATH=")),
        None,
    )
    assert env_arg is not None, f"Remote command missing LAMBDAFORGE_ARTIFACT_BINDINGS_PATH: {cmd}"
    remote_bindings_posix = env_arg.split("=", 1)[1]
    assert handle.job_id in remote_bindings_posix

    # 3. Map the staged binding to the fixture filesystem without a controller registry.
    staged_bindings_file = remote_transport.map_remote(remote_bindings_posix)
    assert staged_bindings_file.is_file()
    bindings_data = json.loads(staged_bindings_file.read_text(encoding="utf-8"))
    assert "remote-ds-v1" in bindings_data
    remote_art_posix = bindings_data["remote-ds-v1"]["path"]
    physical_remote_art = remote_transport.map_remote(remote_art_posix)
    assert physical_remote_art.is_file()

    # Create a completely isolated remote worker directory with NO .lambdaforge/artifacts registry!
    isolated_worker_dir = tmp_path / "isolated_remote_worker"
    isolated_worker_dir.mkdir()
    (isolated_worker_dir / "pyproject.toml").write_text(
        '[project]\nname="isolated-worker"\nversion="0.1.0"\n', encoding="utf-8"
    )
    shutil.copy2(controller_proj / "remote_work.py", isolated_worker_dir / "remote_work.py")
    shutil.copy2(cfg_path, isolated_worker_dir / "remote_study.yaml")
    worker_bindings_file = isolated_worker_dir / "artifact-bindings.json"
    worker_bindings_file.write_text(
        json.dumps(
            {
                "remote-ds-v1": {
                    **bindings_data["remote-ds-v1"],
                    "path": str(physical_remote_art),
                }
            }
        ),
        encoding="utf-8",
    )
    assert not (isolated_worker_dir / ".lambdaforge" / "artifacts").exists()

    monkeypatch.setenv("LAMBDAFORGE_ARTIFACT_BINDINGS_PATH", str(worker_bindings_file))
    sys.path.insert(0, str(isolated_worker_dir))
    try:
        # Remote worker resolves & verifies pinned artifact WITHOUT controller registry!
        res = WorkRunner(execution_root=isolated_worker_dir / "runs").run(
            WorkConfig.from_yaml(isolated_worker_dir / "remote_study.yaml")
        )
        assert res.status == "succeeded", res.runs[0].failure
        assert res.runs[0].primary_result == {
            "sum": 66,
            "kind": "artifact",
            "content_id": art_record.manifest.content_hash,
        }

        # Tampering with staged artifact MUST fail closed before scientific execution!
        physical_remote_art.write_text('{"nums": [999]}', encoding="utf-8")
        with pytest.raises(ValueError, match="failed integrity check"):
            WorkRunner(execution_root=isolated_worker_dir / "runs2").run(
                WorkConfig.from_yaml(isolated_worker_dir / "remote_study.yaml")
            )
    finally:
        sys.path.remove(str(isolated_worker_dir))


# ---------------------------------------------------------------------------
# 2. Multi-replica source selection preferring direct route (§3)
# ---------------------------------------------------------------------------
def test_multi_replica_selection_prefers_authorized_direct_source_over_relay(
    tmp_path: Path,
) -> None:
    """When multiple replicas exist, TransferService selects the replica with a direct route."""
    artifacts = ArtifactService(tmp_path / "registry")
    seed = tmp_path / "seed.bin"
    seed.write_bytes(b"multi-replica-payload")
    artifacts.publish(
        seed, kind=ArtifactKind.DATASET, owner="user", endpoint="local", artifact_id="mr1"
    )

    t_slow = _RemoteNamespaceTransport(tmp_path / "slow")
    t_fast = _RemoteNamespaceTransport(tmp_path / "fast")
    t_dst = _RemoteNamespaceTransport(tmp_path / "dst")
    for t in (t_slow, t_fast):
        f = t.map_remote("/remote-ws/mr1.bin")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"multi-replica-payload")

    # Add slow replica FIRST, fast replica SECOND
    artifacts.add_location(
        "mr1", ArtifactLocation(endpoint="cluster-slow", path="/remote-ws/mr1.bin", verified=True)
    )
    artifacts.add_location(
        "mr1", ArtifactLocation(endpoint="cluster-fast", path="/remote-ws/mr1.bin", verified=True)
    )

    ep_slow = ProviderEndpointTransport("cluster-slow", t_slow, is_local=False)
    ep_fast = ProviderEndpointTransport(
        "cluster-fast",
        t_fast,
        is_local=False,
        direct_push_handler=lambda s, d, dp, h: 0,
    )
    ep_dst = ProviderEndpointTransport("cluster-dst", t_dst, is_local=False)
    transfers = TransferService(
        artifacts,
        transports={"cluster-slow": ep_slow, "cluster-fast": ep_fast, "cluster-dst": ep_dst},
        direct_endpoints={("cluster-fast", "cluster-dst")},
    )
    # Without preferred_source_endpoint and with allow_relay=False, plan() MUST pick cluster-fast!
    plan = transfers.plan(
        "mr1",
        destination_endpoint="cluster-dst",
        destination_path="/remote-ws/out.bin",
        allow_relay=False,
    )
    assert plan.source_endpoint == "cluster-fast"
    assert plan.route == TransferRoute.DIRECT


# ---------------------------------------------------------------------------
# 3. LocalEndpointTransport symbolic ancestor rejection & portable lockfile (§4)
# ---------------------------------------------------------------------------
def test_local_endpoint_rejects_symbolic_ancestor_and_portable_lock_serializes_publish(
    tmp_path: Path,
) -> None:
    """Reject symbolic ancestors and serialize concurrent publication."""
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)

    ep = LocalEndpointTransport("local")
    with pytest.raises(ArtifactIntegrityError, match="Symbolic path or ancestor"):
        ep.normalize_path(sym_dir / "nested" / "target.bin")

    # Concurrent publication under portable O_CREAT | O_EXCL lockfile
    data = b"concurrent-immutable-content" * 32
    expected_hash = "sha256:" + hashlib.sha256(data).hexdigest()
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w|") as tar:
            info = tarfile.TarInfo(name="__file__")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    archive = buf.getvalue()

    dst = real_dir / "published.bin"
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(ep.stream_unpack_atomic, [archive], str(dst), expected_hash=expected_hash)
        f2 = pool.submit(ep.stream_unpack_atomic, [archive], str(dst), expected_hash=expected_hash)
        f1.result()
        f2.result()
    assert dst.read_bytes() == data
    assert not list(real_dir.glob("*.publish.lock"))
    assert not list(real_dir.glob("*.part"))


# ---------------------------------------------------------------------------
# 4. Standard PEP 508 disjunction marker regression (§5)
# ---------------------------------------------------------------------------
def test_pep508_disjunction_marker_evaluates_base_environment_accurately(tmp_path: Path) -> None:
    """A compatible Python marker satisfies the disjunction with no extras."""
    p = tmp_path / "disj_marker"
    p.mkdir()
    (p / "pyproject.toml").write_text(
        '[project]\nname="disj"\nversion="0.1.0"\n'
        "dependencies=[\"torch; python_version >= '3.10' or extra == 'neural'\"]\n",
        encoding="utf-8",
    )
    assert project_requires_pytorch(p, target_python_version="3.10.20") is True
    assert project_requires_pytorch(p, target_python_version="3.9.18") is False


@pytest.mark.skipif(os.name == "nt", reason="Uses a local POSIX SSH shim.")
@pytest.mark.parametrize(
    ("blocked", "expected"),
    [
        ("none", TransferRoute.DIRECT),
        ("push", TransferRoute.DIRECT_PULL),
        ("both", None),
    ],
)
def test_configured_peer_artifact_transfer_uses_probed_direction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blocked: str, expected: TransferRoute | None
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ssh = bin_dir / "ssh"
    ssh.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "origin = os.environ['LF_TEST_INITIATOR']\n"
        "blocked = os.environ['LF_TEST_BLOCKED']\n"
        "assert 'StrictHostKeyChecking=yes' in sys.argv and 'ForwardAgent=no' in sys.argv\n"
        "assert (origin, sys.argv[-3]) in {('east', 'west'), ('west', 'east')}\n"
        "if blocked == 'both' or (blocked == 'push' and origin == 'east'):\n"
        "    print('Permission denied (publickey).', file=sys.stderr)\n"
        "    sys.exit(255)\n"
        "os.execl('/bin/sh', 'sh', '-c', sys.argv[-1])\n",
        encoding="utf-8",
    )
    ssh.chmod(0o700)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("LF_TEST_BLOCKED", blocked)

    class SiteTransport(LocalTransport):
        def __init__(self, host: str) -> None:
            self.host = host

        def run(
            self,
            command: Sequence[str],
            *,
            cwd: str | Path | None = None,
            timeout: float | None = None,
        ) -> CommandResult:
            return super().run(
                ("env", f"LF_TEST_INITIATOR={self.host}", *command), cwd=cwd, timeout=timeout
            )

        def stream(self, command: Sequence[str]) -> Any:
            if blocked != "both":
                pytest.fail("A direct transfer streamed artifact bytes through the controller.")
            return super().stream(command)

    class Factory:
        def transport(self, profile: ClusterProfile) -> SiteTransport:
            return SiteTransport(profile.name)

    east, west = tmp_path / "east", tmp_path / "west"
    east.mkdir()
    west.mkdir()
    profiles = {}
    for name, root in (("east", east), ("west", west)):
        # Managed profiles can use their prepared interpreter even when the configured
        # bootstrap executable is unavailable on the execution host.
        managed = blocked == "none"
        profile = ClusterProfile(
            name,
            transport="ssh",
            host=name,
            workspace=str(root),
            environment="managed" if managed else "existing",
            python="/missing/bootstrap/python" if managed else sys.executable,
        )
        if managed:
            assert profile.storage is not None
            pointer = Path(profile.storage.state_root) / "active-environment"
            pointer.parent.mkdir(parents=True, exist_ok=True)
            pointer.write_text(sys.executable, encoding="utf-8")
        profiles[name] = profile
    catalog = ClusterCatalog(profiles)
    source, destination = east / "original", west / "replica"
    data = os.urandom(800_000)
    source.write_bytes(data)
    artifacts = ArtifactService(tmp_path / "registry")
    record = artifacts.publish(source, kind=ArtifactKind.DATASET, owner="test", endpoint="east")
    service = TransferService.from_cluster_catalog(artifacts, catalog, factory=Factory())
    options = {"destination_endpoint": "west", "destination_path": str(destination)}
    if expected is None:
        with pytest.raises(ValueError, match="No verified direct push/pull.*"):
            service.plan(record.manifest.artifact_id, **options)
        assert not destination.exists()
        plan = service.plan(record.manifest.artifact_id, allow_relay=True, **options)
        assert plan.route == TransferRoute.RELAY
    else:
        plan = service.plan(record.manifest.artifact_id, **options)
        assert plan.route == expected
        # If connectivity changes between planning and execution, the plan stays pinned.
        monkeypatch.setenv("LF_TEST_BLOCKED", "both")
        with pytest.raises(RuntimeError, match="Direct artifact transfer failed"):
            service.execute(plan, max_retries=0)
        assert not destination.exists()
        monkeypatch.setenv("LF_TEST_BLOCKED", blocked)
    receipt = service.execute(plan, max_retries=0)
    assert receipt.verified and receipt.transferred_bytes > 0
    assert destination.read_bytes() == data


def test_remote_publication_rejects_all_symbolic_ancestors_and_recovers_lock(
    tmp_path: Path,
) -> None:
    transport = _RemoteNamespaceTransport(tmp_path / "remote")
    endpoint = ProviderEndpointTransport("site", transport)
    real = transport.map_remote("/remote-ws/real")
    real.mkdir(parents=True)
    (real.parent / "alias").symlink_to(real, target_is_directory=True)
    source = tmp_path / "source.bin"
    data = b"immutable test evidence"
    source.write_bytes(data)
    digest = LocalEndpointTransport().content_hash(str(source))

    def chunks() -> Iterator[bytes]:
        return LocalEndpointTransport().iter_pack_chunks(str(source))

    symbolic = "/remote-ws/alias/missing/deeper/out.bin"
    with pytest.raises(ArtifactIntegrityError, match="Unsafe symbolic path or ancestor"):
        endpoint.stream_unpack_atomic(chunks(), symbolic, expected_hash=digest)
    assert not list(real.iterdir())

    def failed_sender() -> Iterator[bytes]:
        yield from chunks()
        raise RuntimeError("sender failed after writing the archive")

    with pytest.raises(RuntimeError, match="sender failed after writing"):
        endpoint.stream_unpack_atomic(
            failed_sender(), "/remote-ws/real/aborted.bin", expected_hash=digest
        )
    assert not (real / "aborted.bin").exists()

    direct_path = "/remote-ws/real/out.bin"
    interrupted = _REMOTE_UNPACK_SCRIPT.replace("os.rename(staging, dst)", "os._exit(73)")
    with transport.stream((sys.executable, "-c", interrupted, direct_path, digest)) as proc:
        for chunk in chunks():
            proc.stdin.write(chunk)
        proc.stdin.write(_STREAM_COMMIT)
        proc.finish_input()
        with pytest.raises(RuntimeError, match="exited with code 73"):
            proc.wait()
    published = real / "out.bin"
    assert not published.exists()
    assert (real / ".out.bin.publish.lock").is_file()
    endpoint.stream_unpack_atomic(chunks(), direct_path, expected_hash=digest)
    assert published.read_bytes() == data
    assert not (real / ".out.bin.publish.lock").exists()

    # Ambiguous legacy locks are preserved. A recognized stale lock can never replace bytes.
    lock = real / ".out.bin.publish.lock"
    lock.write_text("12345\n", encoding="ascii")
    with pytest.raises(RuntimeError, match="Unrecognized publication lock requires owner review"):
        endpoint.stream_unpack_atomic(chunks(), direct_path, expected_hash=digest)
    assert lock.read_text(encoding="ascii") == "12345\n"
    lock.write_text("LF_ARTIFACT_PUBLISH_V1\n", encoding="ascii")
    published.write_bytes(b"other owner's result")
    with pytest.raises(ArtifactIntegrityError, match="Immutable publication conflict"):
        endpoint.stream_unpack_atomic(chunks(), direct_path, expected_hash=digest)
    assert published.read_bytes() == b"other owner's result"


def test_target_marker_environment_and_inaccessible_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    pyproject = project / "pyproject.toml"
    pyproject.write_text(
        """[project]
name = "target-test"
version = "1"
dependencies = [
  "missing-test-dependency; platform_machine == 'x86_64'",
  "torch; (python_full_version >= '3.12.3' and platform_machine == 'aarch64')",
]
""",
        encoding="utf-8",
    )
    profile = ClusterProfile("profile", python=sys.executable)
    env = dict(default_environment())
    env.update(
        {
            "platform_machine": "aarch64",
            "python_version": "3.12",
            "python_full_version": "3.12.4",
        }
    )
    runtime = PythonRuntime(
        "target-id",
        sys.executable,
        "3.12.4",
        "CPython",
        "Linux",
        "aarch64",
        "existing",
        None,
        False,
        True,
        "reuse",
        marker_environment=env,
    )
    assert target_requires_pytorch(project, profile, LocalTransport(), runtime=runtime)

    inaccessible = tmp_path / "inaccessible"
    inaccessible.mkdir()
    iterdir = Path.iterdir

    def protected(path: Path) -> Iterator[Path]:
        if path == inaccessible:
            raise PermissionError("fixture metadata directory is inaccessible")
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", protected)
    env["platform_machine"] = "x86_64"
    with pytest.raises(UnresolvedDependencyMetadataError, match="missing-test-dependency"):
        target_requires_pytorch(
            project,
            replace(profile, wheelhouse=str(inaccessible)),
            LocalTransport(),
            runtime=runtime,
        )
    pyproject.write_text("[tool.lambdaforge]\npytorch = false\n", encoding="utf-8")
    assert not target_requires_pytorch(project, profile, LocalTransport(), runtime=runtime)
