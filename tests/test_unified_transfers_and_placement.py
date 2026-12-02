"""Independent-endpoint transfer and automatic data placement verification tests.

Uses isolated virtual-root ``Transport`` fixtures whose remote POSIX paths
(e.g. ``/cluster-a/...``, ``/cluster-b/...``) do NOT exist on the controller
filesystem, verifying that remote paths are never resolved locally and that
direct push/pull routes never relay bytes through the controller.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import yaml

from lambdaforge.artifacts import (
    ArtifactIntegrityError,
    ArtifactKind,
    ArtifactLocation,
    ArtifactService,
    DataPlacementService,
    LocalEndpointTransport,
    ProviderEndpointTransport,
    TransferCancelledError,
    TransferRoute,
    TransferService,
    normalize_endpoint_path,
)
from lambdaforge.controlplane.BinaryCommand import BinaryCommand, subprocess_stream
from lambdaforge.controlplane.CommandResult import CommandResult
from lambdaforge.controlplane.Transport import Transport
from lambdaforge.work import WorkConfig, WorkRunner


class _IsolatedRemoteTransport(Transport):
    """Simulated remote cluster Transport with an isolated POSIX root namespace.

    Every remote POSIX path ``/foo/bar`` maps strictly inside ``self.backing_root``
    when executing remote commands. The controller cannot access ``/foo/bar`` directly.
    """

    def __init__(self, name: str, backing_root: Path) -> None:
        self.name = name
        self.backing_root = backing_root.resolve()
        self.backing_root.mkdir(parents=True, exist_ok=True)
        self.stream_calls = 0
        self.fail_next_streams = 0

    def map_remote(self, remote_path: str) -> Path:
        assert remote_path.startswith("/"), f"Expected remote POSIX path, got {remote_path!r}"
        return self.backing_root / remote_path.lstrip("/")

    def _rewrite_argv(self, command: Sequence[str]) -> list[str]:
        """Rewrite remote POSIX path arguments (after the python -c script) to backing_root."""
        argv = list(command)
        # Our scripts are (python, "-c", script, path, ...)
        if len(argv) >= 4 and argv[1] == "-c":
            argv[3] = str(self.map_remote(argv[3]))
        return argv

    def run(
        self,
        command: Sequence[str],
        *,
        cwd: str | Path | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        argv = self._rewrite_argv(command)
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
        return CommandResult(proc.returncode, proc.stdout, proc.stderr)

    def put(self, source: str | Path, destination: str | Path) -> None:
        raise NotImplementedError

    @contextmanager
    def stream(self, command: Sequence[str]) -> Iterator[BinaryCommand]:
        self.stream_calls += 1
        if self.fail_next_streams > 0:
            self.fail_next_streams -= 1
            raise OSError(f"Simulated transient stream interruption on {self.name}")
        argv = self._rewrite_argv(command)
        with subprocess_stream(argv) as proc:
            yield proc


def test_remote_endpoint_path_normalization_never_uses_controller_fs() -> None:
    """Remote POSIX paths are validated in their own namespace without Path.resolve()."""
    assert normalize_endpoint_path("/cluster/scratch/ds-v1", is_local=False) == "/cluster/scratch/ds-v1"
    with pytest.raises(ValueError, match="absolute POSIX"):
        normalize_endpoint_path("relative/path", is_local=False)
    with pytest.raises(ValueError, match="'\\.\\.'"):
        normalize_endpoint_path("/cluster/../etc/passwd", is_local=False)


def test_direct_push_pull_relay_shared_storage_retry_cancel_and_integrity(tmp_path: Path) -> None:
    """Exercise all unified transfer routes over isolated remote endpoint transports."""
    artifacts = ArtifactService(tmp_path / "registry")

    # Isolated remote cluster backing roots (paths like /data/v1 do NOT exist on controller)
    t_a = _IsolatedRemoteTransport("cluster-a", tmp_path / "backing_a")
    t_b = _IsolatedRemoteTransport("cluster-b", tmp_path / "backing_b")
    t_c = _IsolatedRemoteTransport("cluster-c", tmp_path / "backing_c")

    # Seed an immutable file on cluster-a at remote path /data/sample.bin
    payload = b"scientific-matrix-payload-0123456789" * 64
    local_seed = tmp_path / "seed.bin"
    local_seed.write_bytes(payload)
    record = artifacts.publish(
        local_seed,
        kind=ArtifactKind.DATASET,
        owner="researcher",
        endpoint="local",
        artifact_id="ds-matrix-v1",
    )
    remote_a_file = t_a.map_remote("/data/sample.bin")
    remote_a_file.parent.mkdir(parents=True, exist_ok=True)
    remote_a_file.write_bytes(payload)
    artifacts.add_location(
        "ds-matrix-v1",
        ArtifactLocation(endpoint="cluster-a", path="/data/sample.bin", verified=True),
    )

    direct_push_events: list[tuple[str, str]] = []
    direct_pull_events: list[tuple[str, str]] = []

    def _direct_push(
        src_path: str, dst_ep: ProviderEndpointTransport, dst_path: str, expected_hash: str
    ) -> int:
        # Direct peer-to-peer push: copies directly from cluster-a backing to cluster-b backing
        # WITHOUT invoking controller stream_pack/stream_unpack!
        data = t_a.map_remote(src_path).read_bytes()
        dst_file = t_b.map_remote(dst_path)
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        dst_file.write_bytes(data)
        direct_push_events.append((src_path, dst_path))
        return len(data)

    def _direct_pull(
        src_ep: ProviderEndpointTransport, src_path: str, dst_path: str, expected_hash: str
    ) -> int:
        data = t_a.map_remote(src_path).read_bytes()
        dst_file = t_c.map_remote(dst_path)
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        dst_file.write_bytes(data)
        direct_pull_events.append((src_path, dst_path))
        return len(data)

    ep_a = ProviderEndpointTransport(
        "cluster-a", t_a, is_local=False, direct_push_handler=_direct_push
    )
    ep_b = ProviderEndpointTransport("cluster-b", t_b, is_local=False)
    ep_c = ProviderEndpointTransport(
        "cluster-c", t_c, is_local=False, direct_pull_handler=_direct_pull
    )
    ep_shared = ProviderEndpointTransport(
        "cluster-a-shared", t_a, is_local=False, storage_namespace="gpfs-01"
    )
    ep_a_ns = ProviderEndpointTransport(
        "cluster-a-ns", t_a, is_local=False, storage_namespace="gpfs-01"
    )

    transfers = TransferService(
        artifacts,
        transports={
            "local": LocalEndpointTransport("local"),
            "cluster-a": ep_a,
            "cluster-b": ep_b,
            "cluster-c": ep_c,
            "cluster-a-shared": ep_shared,
            "cluster-a-ns": ep_a_ns,
        },
        direct_endpoints={("cluster-a", "cluster-b")},
        pull_endpoints={("cluster-a", "cluster-c")},
    )

    # 1. Unknown unregistered endpoint MUST fail closed (never treated as local)
    with pytest.raises(KeyError, match="Unregistered endpoint"):
        transfers.plan("ds-matrix-v1", destination_endpoint="cluster-unknown", destination_path="/x")

    # 2. Direct push: cluster-a -> cluster-b (ZERO controller stream relay!)
    plan_push = transfers.plan(
        "ds-matrix-v1",
        destination_endpoint="cluster-b",
        destination_path="/scratch/matrix.bin",
        preferred_source_endpoint="cluster-a",
    )
    assert plan_push.route == TransferRoute.DIRECT
    assert plan_push.destination_path == "/scratch/matrix.bin"
    before_streams = t_a.stream_calls + t_b.stream_calls
    receipt_push = transfers.execute(plan_push)
    assert receipt_push.verified is True and receipt_push.deduplicated is False
    assert (t_a.stream_calls + t_b.stream_calls) == before_streams  # ZERO controller relay!
    assert len(direct_push_events) == 1

    # 3. Replica reuse on cluster-b + stale attestation rejection when mutated after plan()
    plan_reuse = transfers.plan(
        "ds-matrix-v1",
        destination_endpoint="cluster-b",
        destination_path="/scratch/matrix.bin",
    )
    assert plan_reuse.route == TransferRoute.ALREADY_PRESENT
    assert plan_reuse.requires_transfer is False
    receipt_reuse = transfers.execute(plan_reuse)
    assert receipt_reuse.deduplicated is True and receipt_reuse.transferred_bytes == 0

    # Corrupt bytes on cluster-b AFTER planning -> stale attestation MUST be rejected!
    t_b.map_remote("/scratch/matrix.bin").write_bytes(b"corrupted-after-plan")
    with pytest.raises(ArtifactIntegrityError, match="Stale transfer attestation"):
        transfers.execute(plan_reuse)
    # Restore valid bytes on cluster-b
    t_b.map_remote("/scratch/matrix.bin").write_bytes(payload)

    # 4. Destination-initiated pull: cluster-a -> cluster-c (ZERO controller stream relay!)
    plan_pull = transfers.plan(
        "ds-matrix-v1",
        destination_endpoint="cluster-c",
        destination_path="/pulled/matrix.bin",
        preferred_source_endpoint="cluster-a",
    )
    assert plan_pull.route == TransferRoute.DIRECT_PULL
    before_pull_streams = t_a.stream_calls + t_c.stream_calls
    receipt_pull = transfers.execute(plan_pull)
    assert receipt_pull.verified is True and receipt_pull.deduplicated is False
    assert (t_a.stream_calls + t_c.stream_calls) == before_pull_streams
    assert len(direct_pull_events) == 1

    # 5. Relay: rejected without allow_relay=True, succeeds with allow_relay=True + transient retry!
    t_d = _IsolatedRemoteTransport("cluster-d", tmp_path / "backing_d")
    ep_d = ProviderEndpointTransport("cluster-d", t_d, is_local=False)
    transfers.register_transport("cluster-d", ep_d)
    with pytest.raises(ValueError, match="relay fallback is disabled"):
        transfers.plan(
            "ds-matrix-v1",
            destination_endpoint="cluster-d",
            destination_path="/relayed/matrix.bin",
            preferred_source_endpoint="cluster-a",
            allow_relay=False,
        )
    plan_relay = transfers.plan(
        "ds-matrix-v1",
        destination_endpoint="cluster-d",
        destination_path="/relayed/matrix.bin",
        preferred_source_endpoint="cluster-a",
        allow_relay=True,
    )
    assert plan_relay.route == TransferRoute.RELAY
    # Inject 1 transient stream failure on cluster-d -> bounded retry recovers cleanly!
    t_d.fail_next_streams = 1
    receipt_relay = transfers.execute(plan_relay, max_retries=2)
    assert receipt_relay.verified is True
    assert receipt_relay.attempts == 2
    assert t_d.map_remote("/relayed/matrix.bin").read_bytes() == payload

    # 6. Cooperative cancellation leaves no partial file on destination
    t_e = _IsolatedRemoteTransport("cluster-e", tmp_path / "backing_e")
    transfers.register_transport("cluster-e", ProviderEndpointTransport("cluster-e", t_e, is_local=False))
    plan_cancel = transfers.plan(
        "ds-matrix-v1",
        destination_endpoint="cluster-e",
        destination_path="/cancelled/matrix.bin",
        preferred_source_endpoint="cluster-a",
        allow_relay=True,
    )
    with pytest.raises(TransferCancelledError):
        transfers.execute(plan_cancel, cancel_check=lambda: True)
    assert not t_e.map_remote("/cancelled/matrix.bin").exists()

    # 7. Compatible shared storage deduplicates with 0 bytes transferred
    artifacts.add_location(
        "ds-matrix-v1",
        ArtifactLocation(endpoint="cluster-a-ns", path="/data/sample.bin", verified=True),
    )
    plan_shared = transfers.plan(
        "ds-matrix-v1",
        destination_endpoint="cluster-a-shared",
        destination_path="/unused/path",
        preferred_source_endpoint="cluster-a-ns",
    )
    assert plan_shared.route == TransferRoute.SHARED_STORAGE
    assert plan_shared.requires_transfer is False
    receipt_shared = transfers.execute(plan_shared)
    assert receipt_shared.deduplicated is True and receipt_shared.transferred_bytes == 0


def test_automatic_data_placement_repairs_metadata_and_binds_into_work(tmp_path: Path) -> None:
    """DataPlacementService materializes artifacts, repairs safe metadata, and binds into Work."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="placement-work"\nversion="0.1.0"\n'
        '[tool.lambdaforge]\nproject_id="placement-work"\n',
        encoding="utf-8",
    )
    artifacts = ArtifactService(tmp_path / ".lambdaforge" / "artifacts")
    t_remote = _IsolatedRemoteTransport("remote-store", tmp_path / "remote_backing")
    data_bytes = b'{"values": [10, 20, 30]}\n'
    remote_file = t_remote.map_remote("/datasets/vals.json")
    remote_file.parent.mkdir(parents=True, exist_ok=True)
    remote_file.write_bytes(data_bytes)

    # Publish via local staging, add remote-store replica, then remove local seed
    staging_seed = tmp_path / "seed_vals.json"
    staging_seed.write_bytes(data_bytes)
    rec = artifacts.publish(
        staging_seed,
        kind=ArtifactKind.DATASET,
        owner="researcher",
        endpoint="local",
        artifact_id="vals-v1",
    )
    # Record remote path in artifact locations and remove local seed so remote-store is sole replica
    artifacts.add_location(
        "vals-v1",
        ArtifactLocation(endpoint="remote-store", path="/datasets/vals.json", verified=True),
    )
    staging_seed.unlink()

    ep_remote = ProviderEndpointTransport("remote-store", t_remote, is_local=False)
    transfers = TransferService(
        artifacts,
        transports={"local": LocalEndpointTransport("local"), "remote-store": ep_remote},
    )
    placement = DataPlacementService(artifacts, transfers)

    # Materialize automatically from remote-store -> local (CLUSTER_TO_CONTROLLER)
    target_root = tmp_path / "materialized"
    bindings = placement.ensure_placed(
        ["vals-v1"],
        target_endpoint="local",
        target_root=target_root,
        preferred_source_endpoint="remote-store",
    )
    assert len(bindings) == 1
    b = bindings[0]
    assert b.verified is True
    assert b.route == TransferRoute.CLUSTER_TO_CONTROLLER.value
    assert b.content_hash == rec.manifest.content_hash
    assert Path(b.path).is_file()

    # Execute a real Work consuming the automatically placed file
    (tmp_path / "sum_work.py").write_text(
        "import json\nfrom pathlib import Path\nfrom lambdaforge.work import Work\n\n"
        "class SumWork(Work):\n"
        "    def run(self, data: Path) -> dict:\n"
        "        vals = json.loads(data.read_text(encoding='utf-8'))['values']\n"
        "        return {'sum': sum(vals), 'sha256': self.inputs['data'].sha256}\n",
        encoding="utf-8",
    )
    cfg = tmp_path / "sum.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "name": "sum-placed",
                "run": "sum_work.SumWork",
                "with": {"data": {"file": b.path}},
            }
        ),
        encoding="utf-8",
    )
    sys.path.insert(0, str(tmp_path))
    try:
        res = WorkRunner(execution_root=tmp_path / "runs").run(WorkConfig.from_yaml(cfg))
        assert res.status == "succeeded"
        assert res.runs[0].primary_result["sum"] == 60
        assert Path(b.path).read_bytes() == data_bytes
        assert res.runs[0].primary_result["sha256"].startswith("sha256:")
    finally:
        sys.path.remove(str(tmp_path))
