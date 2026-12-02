"""Seventh-implementation verification tests:
1. Fail-closed directional transfer route authorization (no silent relay fallback).
2. Genuinely bounded incremental streaming (no full-artifact bytes buffering).
3. Safe TAR archive extraction (rejects absolute paths, traversal, symlinks, hardlinks, duplicates).
4. Race-protected atomic immutable publication under destination lock.
5. Configured ClusterCatalog provider integration in TransferService.
6. Automatic {artifact: "<id>"} data placement during ordinary Work execution/submission.
7. Packaging-based marker evaluation & wheel version-specifier matching for PyTorch detection.
8. Official LambdaTrainWork default checkpoint lifecycle recovery through WorkRunner.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import zipfile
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
    LocalEndpointTransport,
    ProviderEndpointTransport,
    TransferCancelledError,
    TransferRoute,
    TransferService,
)
from lambdaforge.controlplane.BinaryCommand import BinaryCommand, subprocess_stream
from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.CommandResult import CommandResult
from lambdaforge.controlplane.CudaCompatibilityResolver import project_requires_pytorch
from lambdaforge.controlplane.Transport import Transport
from lambdaforge.work import WorkConfig, WorkRunner


class _IsolatedTransport(Transport):
    """Isolated remote POSIX Transport for transfer correctness tests."""

    def __init__(self, name: str, backing_root: Path) -> None:
        self.name = name
        self.backing_root = backing_root.resolve()
        self.backing_root.mkdir(parents=True, exist_ok=True)
        self.stream_calls = 0

    def map_remote(self, remote_path: str) -> Path:
        assert remote_path.startswith("/")
        return self.backing_root / remote_path.lstrip("/")

    def _rewrite(self, command: Sequence[str]) -> list[str]:
        argv = list(command)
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
        argv = self._rewrite(command)
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
        return CommandResult(proc.returncode, proc.stdout, proc.stderr)

    def put(self, source: str | Path, destination: str | Path) -> None:
        raise NotImplementedError

    @contextmanager
    def stream(self, command: Sequence[str]) -> Iterator[BinaryCommand]:
        self.stream_calls += 1
        argv = self._rewrite(command)
        with subprocess_stream(argv) as proc:
            yield proc


def _make_tar_gz_bytes(members: list[tuple[tarfile.TarInfo, bytes | None]]) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w|") as tar:
            for info, data in members:
                if data is not None:
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
                else:
                    tar.addfile(info)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Fail-closed directional transfer route authorization (§2)
# ---------------------------------------------------------------------------
def test_direct_route_without_capability_fails_closed_never_relays(tmp_path: Path) -> None:
    """Missing direct push/pull capability NEVER falls back to unauthorized controller relay."""
    artifacts = ArtifactService(tmp_path / "registry")
    seed = tmp_path / "seed.bin"
    seed.write_bytes(b"payload-bytes")
    artifacts.publish(seed, kind=ArtifactKind.DATASET, owner="user", endpoint="local", artifact_id="a1")

    t_a = _IsolatedTransport("cluster-a", tmp_path / "a")
    t_b = _IsolatedTransport("cluster-b", tmp_path / "b")
    f_a = t_a.map_remote("/src/seed.bin")
    f_a.parent.mkdir(parents=True, exist_ok=True)
    f_a.write_bytes(b"payload-bytes")
    artifacts.add_location("a1", ArtifactLocation(endpoint="cluster-a", path="/src/seed.bin", verified=True))

    # Both transports lack direct push/pull handlers
    ep_a = ProviderEndpointTransport("cluster-a", t_a, is_local=False)
    ep_b = ProviderEndpointTransport("cluster-b", t_b, is_local=False)
    transfers = TransferService(
        artifacts,
        transports={"cluster-a": ep_a, "cluster-b": ep_b},
        direct_endpoints={("cluster-a", "cluster-b")},
    )

    # Plan MUST fail closed because cluster-a lacks direct push capability and allow_relay=False
    with pytest.raises(ValueError, match="push capability"):
        transfers.plan(
            "a1",
            destination_endpoint="cluster-b",
            destination_path="/dst/seed.bin",
            preferred_source_endpoint="cluster-a",
            allow_relay=False,
        )
    assert t_a.stream_calls == 0 and t_b.stream_calls == 0

    # Even if transfer_to is invoked directly with TransferRoute.DIRECT, it MUST fail closed!
    with pytest.raises(RuntimeError, match="refusing unauthorized controller relay"):
        ep_a.transfer_to(
            "/src/seed.bin",
            ep_b,
            "/dst/seed.bin",
            expected_hash=artifacts.get("a1").manifest.content_hash,  # type: ignore[union-attr]
            route=TransferRoute.DIRECT,
        )
    assert t_a.stream_calls == 0 and t_b.stream_calls == 0

    # Directional route (cluster-a -> cluster-b) MUST NOT authorize reverse (cluster-b -> cluster-a)!
    f_b = t_b.map_remote("/src/seed.bin")
    f_b.parent.mkdir(parents=True, exist_ok=True)
    f_b.write_bytes(b"payload-bytes")
    ep_a_with_push = ProviderEndpointTransport(
        "cluster-a",
        t_a,
        is_local=False,
        direct_push_handler=lambda s, d, dp, h: 0,
    )
    ep_b_with_push = ProviderEndpointTransport(
        "cluster-b",
        t_b,
        is_local=False,
        direct_push_handler=lambda s, d, dp, h: 0,
    )
    artifacts2 = ArtifactService(tmp_path / "registry2")
    seed2 = tmp_path / "seed2.bin"
    seed2.write_bytes(b"payload-bytes")
    artifacts2.publish(seed2, kind=ArtifactKind.DATASET, owner="user", endpoint="cluster-b", artifact_id="a2")
    artifacts2.add_location("a2", ArtifactLocation(endpoint="cluster-b", path="/src/seed.bin", verified=True))
    transfers_dir = TransferService(
        artifacts2,
        transports={"cluster-a": ep_a_with_push, "cluster-b": ep_b_with_push},
        direct_endpoints={("cluster-a", "cluster-b")},  # ONLY a -> b!
    )
    with pytest.raises(ValueError, match="No authorized direct push/pull route"):
        transfers_dir.plan(
            "a2",
            destination_endpoint="cluster-a",
            destination_path="/dst/seed.bin",
            preferred_source_endpoint="cluster-b",
            allow_relay=False,
        )


# ---------------------------------------------------------------------------
# 2. Genuinely bounded streaming (§3)
# ---------------------------------------------------------------------------
def test_bounded_incremental_streaming_without_full_artifact_buffering(tmp_path: Path) -> None:
    """iter_pack_chunks yields bounded chunks incrementally without loading the whole artifact."""
    src = tmp_path / "large.bin"
    # 1.5 MiB of incompressible pseudo-random bytes so gzip stream spans many 64 KiB chunks
    import os

    raw = os.urandom(1536 * 1024)
    src.write_bytes(raw)
    expected_hash = "sha256:" + hashlib.sha256(raw).hexdigest()

    ep = LocalEndpointTransport("local")
    chunk_sizes: list[int] = []
    for chunk in ep.iter_pack_chunks(str(src), chunk_size=64 * 1024):
        assert len(chunk) <= 64 * 1024
        chunk_sizes.append(len(chunk))
    assert len(chunk_sizes) >= 10, f"Expected incremental multi-chunk stream, got {len(chunk_sizes)}"

    # Full end-to-end bounded stream unpack with progress callback
    dst = tmp_path / "copied.bin"
    progress_calls: list[tuple[int, int]] = []
    ep.transfer_to(
        str(src),
        ep,
        str(dst),
        expected_hash=expected_hash,
        route=TransferRoute.LOCAL_COPY,
        progress_callback=lambda done, total: progress_calls.append((done, total)),
    )
    assert dst.read_bytes() == raw
    assert len(progress_calls) >= 2
    assert progress_calls[-1][0] > 0


# ---------------------------------------------------------------------------
# 3. Safe archive extraction security regressions (§4)
# ---------------------------------------------------------------------------
def test_safe_archive_extraction_rejects_absolute_traversal_links_and_duplicates(
    tmp_path: Path,
) -> None:
    """_REMOTE_UNPACK_SCRIPT rejects malicious TAR members without modifying unrelated files."""
    ep = LocalEndpointTransport("local")
    outside_target = tmp_path / "escaped_outside.txt"
    dst_dir = tmp_path / "dest_dir"

    # A. Absolute path TAR member
    abs_info = tarfile.TarInfo(name=str(outside_target))
    abs_archive = _make_tar_gz_bytes([(abs_info, b"pwned")])
    with pytest.raises(ArtifactIntegrityError, match="Unsafe absolute tar member"):
        ep.stream_unpack_atomic([abs_archive], str(dst_dir), expected_hash="sha256:0")
    assert not outside_target.exists()
    assert not dst_dir.exists()

    # B. Parent traversal TAR member (../escaped_outside.txt)
    trav_info = tarfile.TarInfo(name="../escaped_outside.txt")
    trav_archive = _make_tar_gz_bytes([(trav_info, b"pwned")])
    with pytest.raises(ArtifactIntegrityError, match="traversal"):
        ep.stream_unpack_atomic([trav_archive], str(dst_dir), expected_hash="sha256:0")
    assert not outside_target.exists()

    # C. Symlink TAR member
    sym_info = tarfile.TarInfo(name="evil_link")
    sym_info.type = tarfile.SYMTYPE
    sym_info.linkname = str(outside_target)
    sym_archive = _make_tar_gz_bytes([(sym_info, None)])
    with pytest.raises(ArtifactIntegrityError, match="Unsafe"):
        ep.stream_unpack_atomic([sym_archive], str(dst_dir), expected_hash="sha256:0")
    assert not dst_dir.exists()

    # D. Hard-link TAR member
    lnk_info = tarfile.TarInfo(name="evil_hardlink")
    lnk_info.type = tarfile.LNKTYPE
    lnk_info.linkname = str(outside_target)
    lnk_archive = _make_tar_gz_bytes([(lnk_info, None)])
    with pytest.raises(ArtifactIntegrityError, match="Unsafe"):
        ep.stream_unpack_atomic([lnk_archive], str(dst_dir), expected_hash="sha256:0")

    # E. Duplicate conflicting file entry
    f1 = tarfile.TarInfo(name="data.txt")
    f2 = tarfile.TarInfo(name="data.txt")
    dup_archive = _make_tar_gz_bytes([(f1, b"v1"), (f2, b"v2")])
    with pytest.raises(ArtifactIntegrityError, match="Duplicate"):
        ep.stream_unpack_atomic([dup_archive], str(dst_dir), expected_hash="sha256:0")
    assert not dst_dir.exists()


# ---------------------------------------------------------------------------
# 4. Race-protected atomic immutable publication (§5)
# ---------------------------------------------------------------------------
def test_atomic_publication_rejects_conflicting_destination_and_reuses_identical(
    tmp_path: Path,
) -> None:
    """Publication under destination lock never overwrites conflicting immutable content."""
    ep = LocalEndpointTransport("local")
    data = b"immutable-scientific-content"
    expected_hash = "sha256:" + hashlib.sha256(data).hexdigest()
    info = tarfile.TarInfo(name="__file__")
    archive = _make_tar_gz_bytes([(info, data)])

    # Pre-existing conflicting destination MUST NOT be overwritten
    conflict_dst = tmp_path / "conflict.bin"
    conflict_dst.write_bytes(b"different-existing-content")
    with pytest.raises(ArtifactIntegrityError, match="conflict"):
        ep.stream_unpack_atomic([archive], str(conflict_dst), expected_hash=expected_hash)
    assert conflict_dst.read_bytes() == b"different-existing-content"
    # No leftover .part staging files
    assert not list(tmp_path.glob("*.part"))

    # Pre-existing identical destination succeeds idempotently
    same_dst = tmp_path / "same.bin"
    same_dst.write_bytes(data)
    ep.stream_unpack_atomic([archive], str(same_dst), expected_hash=expected_hash)
    assert same_dst.read_bytes() == data
    assert not list(tmp_path.glob("*.part"))


# ---------------------------------------------------------------------------
# 5. Configured ClusterCatalog provider integration & Automatic placement in Work (§6 & §7)
# ---------------------------------------------------------------------------
def test_transfer_service_from_cluster_catalog_and_automatic_work_artifact_placement(
    tmp_path: Path,
) -> None:
    """TransferService.from_cluster_catalog registers clusters and Work auto-places {artifact: ...}."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="auto-place-proj"\nversion="0.1.0"\n'
        '[tool.lambdaforge]\nproject_id="auto-place-proj"\n',
        encoding="utf-8",
    )
    catalog = ClusterCatalog({"local": ClusterProfile("local", transport="local", scheduler="local")})
    artifacts = ArtifactService(tmp_path / ".lambdaforge" / "artifacts")
    transfers = TransferService.from_cluster_catalog(artifacts, catalog)
    assert "local" in transfers._transports

    # Publish an immutable artifact in the project registry
    raw_file = tmp_path / "source_matrix.json"
    raw_file.write_text(json.dumps({"nums": [3, 5, 7]}), encoding="utf-8")
    rec = artifacts.publish(
        raw_file,
        kind=ArtifactKind.DATASET,
        owner="researcher",
        endpoint="local",
        artifact_id="matrix-auto-v1",
    )

    # Researcher writes ordinary YAML referencing {artifact: "matrix-auto-v1"} (NO physical path!)
    (tmp_path / "consume_work.py").write_text(
        "import json\nfrom pathlib import Path\nfrom lambdaforge.work import Work\n\n"
        "class ConsumeArtifactWork(Work):\n"
        "    def run(self, data: Path) -> dict:\n"
        "        nums = json.loads(data.read_text(encoding='utf-8'))['nums']\n"
        "        return {\n"
        "            'total': sum(nums),\n"
        "            'kind': self.inputs['data'].kind,\n"
        "            'content_id': self.inputs['data'].content_id,\n"
        "        }\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "consume.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "auto-place-work",
                "run": "consume_work.ConsumeArtifactWork",
                "with": {"data": {"artifact": "matrix-auto-v1"}},
            }
        ),
        encoding="utf-8",
    )

    sys.path.insert(0, str(tmp_path))
    try:
        res = WorkRunner(execution_root=tmp_path / "runs").run(WorkConfig.from_yaml(cfg_path))
        assert res.status == "succeeded", res.runs[0].failure
        assert res.runs[0].primary_result == {
            "total": 15,
            "kind": "artifact",
            "content_id": rec.manifest.content_hash,
        }
    finally:
        sys.path.remove(str(tmp_path))


# ---------------------------------------------------------------------------
# 6. Packaging marker & wheel version-specifier backend resolution (§8)
# ---------------------------------------------------------------------------
def _make_simple_wheel(out_dir: Path, name: str, version: str, requires_dist: tuple[str, ...]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    dist = name.replace("-", "_")
    whl = out_dir / f"{dist}-{version}-py3-none-any.whl"
    di = f"{dist}-{version}.dist-info"
    meta = "\n".join(
        ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}", *[f"Requires-Dist: {r}" for r in requires_dist], ""]
    ).encode("utf-8")
    wheel_txt = b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    entries = {f"{di}/METADATA": meta, f"{di}/WHEEL": wheel_txt}
    rec = "\n".join(
        f"{p},sha256={base64.urlsafe_b64encode(hashlib.sha256(d).digest()).rstrip(b'=').decode()},{len(d)}"
        for p, d in entries.items()
    ) + f"\n{di}/RECORD,,\n"
    entries[f"{di}/RECORD"] = rec.encode("utf-8")
    with zipfile.ZipFile(whl, "w") as z:
        for k, v in entries.items():
            z.writestr(k, v)
    return whl


def test_packaging_marker_and_wheel_version_specifier_resolution(tmp_path: Path) -> None:
    """Impossible Python-version markers and mismatched wheel versions never trigger PyTorch."""
    # Impossible python_version marker MUST NOT trigger PyTorch
    p_impossible = tmp_path / "impossible_marker"
    p_impossible.mkdir()
    (p_impossible / "pyproject.toml").write_text(
        '[project]\nname="imp"\nversion="0.1.0"\n'
        'dependencies=["torch>=2.1; python_version < \'3.0\'"]\n',
        encoding="utf-8",
    )
    assert project_requires_pytorch(p_impossible, target_python_version="3.10.20") is False

    # Wheelhouse with v0.1.0 (requires torch) and v0.2.0 (no torch); project pins >=0.2.0
    wh = tmp_path / "wheelhouse"
    _make_simple_wheel(wh, "custom-solver", "0.1.0", ("torch>=2.1",))
    _make_simple_wheel(wh, "custom-solver", "0.2.0", ("numpy>=1.24",))

    p_v2 = tmp_path / "uses_v2"
    p_v2.mkdir()
    (p_v2 / "pyproject.toml").write_text(
        '[project]\nname="v2"\nversion="0.1.0"\ndependencies=["custom-solver>=0.2.0"]\n',
        encoding="utf-8",
    )
    assert project_requires_pytorch(p_v2, metadata_roots=(wh,)) is False

    p_v1 = tmp_path / "uses_v1"
    p_v1.mkdir()
    (p_v1 / "pyproject.toml").write_text(
        '[project]\nname="v1"\nversion="0.1.0"\ndependencies=["custom-solver<0.2.0"]\n',
        encoding="utf-8",
    )
    assert project_requires_pytorch(p_v1, metadata_roots=(wh,)) is True


# ---------------------------------------------------------------------------
# 7. Official LambdaTrainWork default checkpoint lifecycle recovery (§10)
# ---------------------------------------------------------------------------
def test_official_lambdatrain_work_default_checkpoint_lifecycle_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise official LambdaTrainWork.run() default checkpoint registration & Attempt-2 resume."""
    repo_root = Path(__file__).resolve().parents[1]
    lt_src = repo_root.parent / "LambdaTrain" / "src"
    if not lt_src.is_dir():
        pytest.skip("Sibling LambdaTrain repository not present.")
    if str(lt_src) not in sys.path:
        sys.path.insert(0, str(lt_src))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "none")

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="official-lt-work"\nversion="0.1.0"\n'
        '[tool.lambdaforge]\nproject_id="official-lt-work"\n',
        encoding="utf-8",
    )
    sentinel = tmp_path / "crash_attempt_1.flag"
    sentinel.write_text("1", encoding="utf-8")

    (tmp_path / "official_lt_subclass.py").write_text(
        "from pathlib import Path\n"
        "import torch\n"
        "from torch import nn\n"
        "from torch.utils.data import Dataset\n"
        "import lambdatrain as lt\n"
        "from lambdaforge.integrations.lambdatrain import LambdaTrainWork\n\n"
        "class _ToyDataset(Dataset):\n"
        "    _lambdatrain_content_id = 'sha256:toy-linear-v1'\n"
        "    def __len__(self) -> int:\n"
        "        return 12\n"
        "    def __getitem__(self, idx: int) -> dict:\n"
        "        x = torch.tensor([float(idx + 1), float(idx) * 0.25], dtype=torch.float32)\n"
        "        y = torch.tensor([2.0 * (idx + 1) + 0.5], dtype=torch.float32)\n"
        "        return {'inputs': x, 'targets': y}\n\n"
        "class OfficialRecoveryLearningWork(LambdaTrainWork):\n"
        "    def build_model(self, model_spec=None, **parameters):\n"
        "        torch.manual_seed(7)\n"
        "        return nn.Linear(2, 1)\n\n"
        "    def build_data(self, **parameters):\n"
        "        ds = _ToyDataset()\n"
        "        return {'train': ds, 'val': ds}\n\n"
        "    def run(self, sentinel_path: str, total_epochs: int = 4) -> dict:\n"
        "        import os\n"
        "        flag = Path(sentinel_path)\n"
        "        crash_first = flag.exists()\n"
        "        trainer_cfg = lt.TrainerConfig(\n"
        "            backend='torch',\n"
        "            max_epochs=total_epochs,\n"
        "            batch_size=4,\n"
        "            seed=7,\n"
        "            deterministic=True,\n"
        "            checkpointing=lt.CheckpointConfig(\n"
        "                save_latest=True,\n"
        "                save_best=True,\n"
        "                every_n_epochs=1,\n"
        "            ),\n"
        "        )\n"
        "        stop_file = flag.with_name('stop_after_epoch2.flag')\n"
        "        if crash_first:\n"
        "            os.environ['LAMBDAFORGE_STOP_REQUEST_PATH'] = str(stop_file)\n"
        "            orig_cb = self.checkpoints.save_json\n"
        "            calls = [0]\n"
        "            def _interrupt_after_two(*args, **kwargs):\n"
        "                res = orig_cb(*args, **kwargs)\n"
        "                calls[0] += 1\n"
        "                if calls[0] >= 2:\n"
        "                    stop_file.write_text('stop', encoding='utf-8')\n"
        "                return res\n"
        "            self.checkpoints.save_json = _interrupt_after_two\n"
        "        try:\n"
        "            outcome = super().run(\n"
        "                trainer=trainer_cfg,\n"
        "                loss=nn.MSELoss(),\n"
        "                accelerator='cpu',\n"
        "                resume=bool(self.resuming),\n"
        "            )\n"
        "        finally:\n"
        "            if crash_first:\n"
        "                os.environ.pop('LAMBDAFORGE_STOP_REQUEST_PATH', None)\n"
        "                stop_file.unlink(missing_ok=True)\n"
        "                flag.unlink(missing_ok=True)\n"
        "        return outcome\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "official_lt.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "official-lt-recovery",
                "run": "official_lt_subclass.OfficialRecoveryLearningWork",
                "with": {"sentinel_path": str(sentinel), "total_epochs": 4},
                "resources": {"cpu": 2, "gpu": 0},
            }
        ),
        encoding="utf-8",
    )

    sys.path.insert(0, str(tmp_path))
    try:
        runner = WorkRunner(execution_root=tmp_path / "runs")
        # Attempt 1: official LambdaTrainWork.run() commits checkpoints then crashes
        first = runner.run(WorkConfig.from_yaml(cfg_path))
        assert first.status == "failed"
        assert first.runs[0].attempt_number == 1

        # Attempt 2: official LambdaTrainWork.run(resume=True) discovers committed checkpoint and finishes
        second = runner.run(WorkConfig.from_yaml(cfg_path), resume_execution=first.execution_dir)
        assert second.status == "succeeded", second.runs[-1].failure
        assert second.execution_id == first.execution_id
        latest = second.runs[-1]
        assert latest.attempt_number == 2
        assert latest.resumed_from_checkpoint is True
        assert latest.primary_result["status"] == "completed"
        assert latest.primary_result["completed_cleanly"] is True
        assert latest.primary_result["completed_epochs"] == 4
        assert latest.primary_result["latest_checkpoint_id"] is not None
    finally:
        sys.path.remove(str(tmp_path))
