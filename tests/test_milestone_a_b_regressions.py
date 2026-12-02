"""Behavioral regression tests for Third Implementation Milestones A & B."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import venv
from pathlib import Path
from typing import Any

import pytest

from lambdaforge.api import (
    APITokenPolicy,
    ForgeAPIError,
    LambdaForgeAPI,
    LambdaForgeHTTPClient,
    LambdaForgeHTTPServer,
    StudyQuery,
)
from lambdaforge.artifacts import (
    ArtifactIntegrityError,
    ArtifactKind,
    ArtifactService,
    LocalEndpointTransport,
    TransferRoute,
    TransferService,
)
from lambdaforge.work.models import WorkResources

REPO_ROOT = Path(__file__).resolve().parents[1]
LAMBDATRAIN_SRC = REPO_ROOT.parent / "LambdaTrain" / "src"


def _ensure_lambdatrain() -> bool:
    if not LAMBDATRAIN_SRC.is_dir():
        return False
    if str(LAMBDATRAIN_SRC) not in sys.path:
        sys.path.insert(0, str(LAMBDATRAIN_SRC))
    return True


def test_effective_resource_grant_cannot_override_hidden_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA_VISIBLE_DEVICES='-1' MUST reject explicit granted_gpu_tokens=['2'] and cuda."""
    if not _ensure_lambdatrain():
        pytest.skip("Sibling LambdaTrain repository not present.")

    from lambdaforge.integrations.lambdatrain import (
        build_resource_grant,
        resolve_effective_resource_grant,
    )

    resources = WorkResources(
        cpu=2, memory=0, gpu=1, gpu_memory=0, time=None, storage=0, processes=1
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    with pytest.raises(ValueError, match="hides all GPUs"):
        build_resource_grant(resources, accelerator="cuda", granted_gpu_tokens=["2"])

    # Sub-selection within inherited visibility maps to exact local index (1,)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaa,GPU-bbb")
    eff = resolve_effective_resource_grant(
        resources, accelerator="cuda", granted_gpu_tokens=["GPU-bbb"]
    )
    assert eff.physical_tokens == ("GPU-bbb",)
    assert eff.local_indices == (1,)

    # Token outside inherited visibility MUST be rejected (no widening)
    with pytest.raises(ValueError, match="not visible in inherited"):
        resolve_effective_resource_grant(
            resources, accelerator="cuda", granted_gpu_tokens=["GPU-zzz"]
        )


def test_observation_identity_preserves_distinct_steps_and_bounds_ram(tmp_path: Path) -> None:
    """Epoch 1 step 2 and step 4 are BOTH preserved; in-memory history stays bounded."""
    if not _ensure_lambdatrain():
        pytest.skip("Sibling LambdaTrain repository not present.")

    from lambdatrain.telemetry.events import EventKind, LearningEvent

    from lambdaforge.integrations.lambdatrain import ForgeTelemetrySink

    stream = tmp_path / "telemetry.jsonl"
    checkpoints_seen: list[dict[str, Any]] = []
    sink = ForgeTelemetrySink(
        telemetry_path=stream,
        on_checkpoint_published=checkpoints_seen.append,
        max_in_memory_records=10,
    )

    # Confirmed reproduction: Epoch 1 step 2 (0.2) and Epoch 1 step 4 (0.4)
    sink.emit(
        LearningEvent(
            kind=EventKind.METRIC_OBSERVED,
            operation_id="op-1",
            population="validation",
            epoch=1,
            step=2,
            payload={"metric": "accuracy", "status": "computed", "scalar": 0.2, "window": "step"},
        )
    )
    sink.emit(
        LearningEvent(
            kind=EventKind.METRIC_OBSERVED,
            operation_id="op-1",
            population="validation",
            epoch=1,
            step=4,
            payload={"metric": "accuracy", "status": "computed", "scalar": 0.4, "window": "epoch"},
        )
    )
    # Summary EPOCH_COMPLETED for same epoch after window="epoch" must NOT duplicate
    sink.emit(
        LearningEvent(
            kind=EventKind.EPOCH_COMPLETED,
            operation_id="op-1",
            population="validation",
            epoch=1,
            step=4,
            payload={"metrics": {"accuracy": 0.4}},
        )
    )
    assert sink.observed_scalars["validation_accuracy"] == [(2, 0.2), (4, 0.4)]

    # Incremental checkpoint registration fires immediately on event
    sink.emit(
        LearningEvent(
            kind=EventKind.CHECKPOINT_PUBLISHED,
            operation_id="op-1",
            epoch=1,
            step=4,
            payload={"checkpoint_id": "gen_0001", "kind": "latest", "sha256": "deadbeef"},
        )
    )
    assert len(checkpoints_seen) == 1
    assert checkpoints_seen[0]["checkpoint_id"] == "gen_0001"

    # Bounded RAM check: emit 50 more events with max_in_memory_records=10
    for step_idx in range(10, 60):
        sink.emit(
            LearningEvent(
                kind=EventKind.METRIC_OBSERVED,
                operation_id="op-1",
                population="train",
                epoch=2,
                step=step_idx,
                payload={"metric": "loss", "status": "computed", "scalar": 1.0 / step_idx},
            )
        )
    assert len(sink.observed_records) == 10
    assert sink.event_count == 54
    assert len(stream.read_text(encoding="utf-8").splitlines()) == 54


def test_stale_transfer_attestation_unregistered_endpoint_and_immutable_manifest(
    tmp_path: Path,
) -> None:
    """Stale plan MUST fail on execute after modification; unknown remote endpoint fails."""
    artifacts = ArtifactService(tmp_path / "registry")
    t_a = LocalEndpointTransport("ep-a")
    t_b = LocalEndpointTransport("ep-b")
    transfers = TransferService(
        artifacts,
        transports={"ep-a": t_a, "ep-b": t_b},
        direct_endpoints={("ep-a", "ep-b")},
    )

    src = tmp_path / "ep-a" / "payload.txt"
    src.parent.mkdir(parents=True)
    src.write_text("good", encoding="utf-8")
    record = artifacts.publish(
        src,
        kind=ArtifactKind.OUTPUT,
        owner="study-1",
        endpoint="ep-a",
        artifact_id="art:1",
        provenance={"nested": {"key": "val"}},
    )

    # Deep immutability on ArtifactManifest.provenance
    with pytest.raises(TypeError):
        record.manifest.provenance["injected"] = True  # type: ignore[index]

    # Unregistered remote endpoint MUST fail explicitly (never silently local)
    with pytest.raises(KeyError, match="Unregistered endpoint transport"):
        transfers.plan(
            "art:1",
            destination_endpoint="unknown-remote-cluster",
            destination_path=tmp_path / "fake",
        )

    # Initial transfer succeeds
    dst = tmp_path / "ep-b" / "payload.txt"
    plan1 = transfers.plan("art:1", destination_endpoint="ep-b", destination_path=dst)
    assert transfers.execute(plan1).verified is True

    # Plan again while intact -> ALREADY_PRESENT + current_integrity_verified=True
    stale_plan = transfers.plan("art:1", destination_endpoint="ep-b", destination_path=dst)
    assert stale_plan.route == TransferRoute.ALREADY_PRESENT
    assert stale_plan.current_integrity_verified is True

    # Corrupt destination AFTER planning, BEFORE executing stale_plan!
    dst.write_text("corrupted-after-plan", encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="modified after planning"):
        transfers.execute(stale_plan)


def test_http_session_isolation_durable_subprocess_and_streaming_jsonl(tmp_path: Path) -> None:
    """Client B selecting project 2 MUST NOT mutate Client A's project; subprocess survives stop."""
    proj_1 = tmp_path / "proj_1"
    proj_2 = tmp_path / "proj_2"
    for p, pid in ((proj_1, "proj-1"), (proj_2, "proj-2")):
        p.mkdir()
        (p / "pyproject.toml").write_text(
            f'[project]\nname = "{pid}"\nversion = "0.1.0"\n'
            f'[tool.lambdaforge]\nproject_id = "{pid}"\n',
            encoding="utf-8",
        )

    (proj_1 / "work_mod.py").write_text(
        "import time\n"
        "from lambdaforge import Work\n"
        "class SlowWork(Work):\n"
        "    def run(self, val: float = 3.0) -> dict:\n"
        "        time.sleep(0.3)\n"
        "        self.metrics.log('m', val, step=1)\n"
        "        return {'m': val}\n",
        encoding="utf-8",
    )
    (proj_1 / "slow.yaml").write_text(
        "name: slow-calc\nrun: work_mod.SlowWork\nwith:\n  val: 5.0\n",
        encoding="utf-8",
    )

    # Create streaming JSONL study inside proj_1
    study_dir = proj_1 / "jsonl_study"
    study_dir.mkdir()
    with (study_dir / "runs_index.jsonl").open("w", encoding="utf-8") as fh:
        for i in range(200):
            fh.write(
                json.dumps(
                    {"run_id": f"r-{i:04d}", "status": "completed", "metrics": {"s": i / 200.0}}
                )
                + "\n"
            )

    policy = APITokenPolicy(
        {
            "client-a-read-token": {"READ"},
            "client-p-plan-token": {"READ", "PLAN"},
            "client-b-oper-token": {"READ", "PLAN", "OPERATE"},
        }
    )
    api = LambdaForgeAPI(project_root=proj_1)
    server = LambdaForgeHTTPServer(api, host="127.0.0.1", port=0, token_policy=policy)
    server.start()
    try:
        client_a = LambdaForgeHTTPClient(server.base_url, token="client-a-read-token")
        client_p = LambdaForgeHTTPClient(server.base_url, token="client-p-plan-token")
        client_b = LambdaForgeHTTPClient(server.base_url, token="client-b-oper-token")

        assert client_a.project_info()["project_id"] == "proj-1"
        assert client_b.project_info()["project_id"] == "proj-1"

        # PLAN token CANNOT invoke works/validate (imports consumer Python -> OPERATE required)
        with pytest.raises(ForgeAPIError) as exc_plan:
            client_p.validate_work_config(str(proj_1 / "slow.yaml"))
        assert exc_plan.value.status_code == 403

        # Client B switches to proj_2 -> Client A MUST still observe proj_1!
        assert client_b.select_project(str(proj_2))["project_id"] == "proj-2"
        assert client_a.project_info()["project_id"] == "proj-1"

        # Streaming JSONL unsorted query returns exact window
        page = api.query_study_runs(
            str(study_dir), StudyQuery(status="completed", offset=10, limit=5, fields=("run_id",))
        )
        assert page.total == 200
        assert [item["run_id"] for item in page.items] == [
            "r-0010",
            "r-0011",
            "r-0012",
            "r-0013",
            "r-0014",
        ]

        # Submit durable Job via authoritative JobService, then STOP server immediately!
        client_b.select_project(str(proj_1))
        submitted = client_b.submit_local_work(str(proj_1 / "slow.yaml"))
        op_id = submitted["operation_id"]
        assert submitted["result"].get("job_id") == op_id
    finally:
        server.stop()

    # Detached subprocess MUST finish independently even after HTTP server stopped!
    deadline = time.monotonic() + 15.0
    final_state = "running"
    while time.monotonic() < deadline:
        status = api.get_operation(op_id)
        final_state = status.state
        if final_state in {"succeeded", "failed"}:
            break
        time.sleep(0.1)
    assert final_state == "succeeded"


def test_real_controlled_local_wheel_install_into_disposable_venv(tmp_path: Path) -> None:
    """Build a tiny non-ML local wheel, install offline into a disposable venv, and execute."""
    pkg_dir = tmp_path / "tiny_calc"
    (pkg_dir / "tiny_calc").mkdir(parents=True)
    (pkg_dir / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "tiny-calc"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    (pkg_dir / "tiny_calc" / "__init__.py").write_text(
        "def energy(x: float) -> float:\n    return x * x + 1.0\n",
        encoding="utf-8",
    )
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()

    # Build wheel locally without network
    build_proc = subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--wheel", "--outdir", str(wheelhouse)],
        cwd=pkg_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert build_proc.returncode == 0, build_proc.stderr
    wheels = list(wheelhouse.glob("tiny_calc-*.whl"))
    assert len(wheels) == 1

    # Create disposable venv and install wheel offline (no pip network, no torch)
    env_dir = tmp_path / "disposable_env"
    venv.create(env_dir, symlinks=True, with_pip=False)
    venv_python = env_dir / "bin" / "python"
    site_packages = subprocess.check_output(
        [str(venv_python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        text=True,
    ).strip()
    install_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--find-links",
            str(wheelhouse),
            "--no-deps",
            "--target",
            site_packages,
            "tiny-calc==0.1.0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert install_proc.returncode == 0, install_proc.stderr

    # Verify execution in disposable venv with zero torch installed
    run_proc = subprocess.run(
        [
            str(venv_python),
            "-c",
            "import importlib.util, tiny_calc; "
            "assert importlib.util.find_spec('torch') is None; "
            "assert tiny_calc.energy(3.0) == 10.0; "
            "print('DISPOSABLE_VENV_OK')",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == 0, run_proc.stderr
    assert "DISPOSABLE_VENV_OK" in run_proc.stdout
