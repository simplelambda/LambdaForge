"""Fifth-implementation verification tests for execution core, resource authority, security, and learning."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from lambdaforge.api import (
    APITokenPolicy,
    LambdaForgeAPI,
    LambdaForgeHTTPClient,
    LambdaForgeHTTPServer,
)
from lambdaforge.api.errors import ForgeAPIError
from lambdaforge.controlplane.CudaCompatibilityResolver import project_requires_pytorch
from lambdaforge.runtime.EffectiveResourceGrant import (
    EffectiveResourceGrant,
    parse_visible_gpu_tokens,
    resolve_effective_resource_grant,
    restrict_effective_grant,
)
from lambdaforge.work import Work, WorkConfig, WorkRunner
from lambdaforge.work.adaptive_study import (
    AdaptiveBudgetTracker,
    AdaptiveControllerStateStore,
)
from lambdaforge.work.models import WorkResources
from lambdaforge.work.resource_scheduler import _visible_gpu_tokens


# ---------------------------------------------------------------------------
# 1. Decomposed adaptive study components (unit-testable without workers)
# ---------------------------------------------------------------------------
def test_adaptive_budget_tracker_and_state_store_without_workers(tmp_path: Path) -> None:
    """Budget accounting and controller state persistence work independently of worker processes."""
    now = [100.0]
    tracker = AdaptiveBudgetTracker(
        max_runs=5,
        max_time_seconds=10.0,
        started_monotonic=100.0,
        clock=lambda: now[0],
    )
    assert tracker.allowance(0) == 5
    assert tracker.allowance(3) == 2
    assert tracker.allowance(8) == 0
    assert tracker.within_time() is True
    assert tracker.remaining_time_seconds() == pytest.approx(10.0)

    now[0] = 107.5
    assert tracker.elapsed_seconds() == pytest.approx(7.5)
    assert tracker.within_time() is True
    assert tracker.remaining_time_seconds() == pytest.approx(2.5)

    now[0] = 110.5
    assert tracker.within_time() is False
    assert tracker.remaining_time_seconds() == 0.0

    store = AdaptiveControllerStateStore(tmp_path / "hpo-control", "execution-abc")
    assert store.load_restored_state(restart=False) == {}
    ev1 = store.record_decision("START_NEW", trial=1)
    ev2 = store.record_decision("ADD_SEED", trial=1, seed=7)
    assert ev1["decision"] == 1
    assert ev2["decision"] == 2
    store.write_state({"state_version": 5, "execution_id": "execution-abc", "completed_runs": 2})
    restored = store.load_restored_state(restart=False)
    assert restored["completed_runs"] == 2
    assert store.load_restored_state(restart=True) == {}

    # Re-opening store continues decision numbering monotonically
    reopened = AdaptiveControllerStateStore(tmp_path / "hpo-control", "execution-abc")
    assert reopened.decision_number == 2
    ev3 = reopened.record_decision("FINISH")
    assert ev3["decision"] == 3


# ---------------------------------------------------------------------------
# 2. Unified GPU visibility & effective resource policy
# ---------------------------------------------------------------------------
def test_unified_gpu_token_parsing_and_scheduler_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """parse_visible_gpu_tokens and resource_scheduler._visible_gpu_tokens share one policy."""
    assert parse_visible_gpu_tokens(None) is None
    assert parse_visible_gpu_tokens("") == ()
    assert parse_visible_gpu_tokens("-1") == ()
    assert parse_visible_gpu_tokens("none") == ()
    assert parse_visible_gpu_tokens("NONE") == ()
    assert parse_visible_gpu_tokens("NoDevFiles") == ()
    assert parse_visible_gpu_tokens("void") == ()
    assert parse_visible_gpu_tokens("GPU-a,GPU-b") == ("GPU-a", "GPU-b")

    with pytest.raises(ValueError, match="duplicate"):
        parse_visible_gpu_tokens("2,2")
    with pytest.raises(ValueError, match="duplicate"):
        parse_visible_gpu_tokens("GPU-a, GPU-b, GPU-a")

    # Alignment with resource_scheduler._visible_gpu_tokens
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "none")
    with pytest.raises(RuntimeError, match="empty/disabled"):
        _visible_gpu_tokens(1)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,2")
    with pytest.raises(RuntimeError, match="duplicate"):
        _visible_gpu_tokens(2)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-x,GPU-y")
    monkeypatch.setenv("LAMBDAFORGE_GPU_ACCESS_MODE", "scheduler")
    assert _visible_gpu_tokens(2) == ("GPU-x", "GPU-y")

    # Explicit granted_gpu_tokens cannot contain duplicates or override disabled CUDA_VISIBLE_DEVICES
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "none")
    with pytest.raises(ValueError, match="hides all GPUs"):
        resolve_effective_resource_grant(
            WorkResources(cpu=2, gpu=1, memory=0, gpu_memory=0, time=None, storage=0, processes=1),
            accelerator="cuda",
            granted_gpu_tokens=["0"],
        )


def test_restrict_effective_grant_never_broadens() -> None:
    """restrict_effective_grant may narrow a bound grant to CPU but never invent GPUs."""
    cpu_grant = EffectiveResourceGrant(
        accelerator="cpu",
        physical_tokens=(),
        local_indices=None,
        cpu_affinity=(0, 1, 2, 3),
        max_cpu_threads=2,
        max_dataloader_workers=1,
        memory_limit_mb=512,
        enforced=("cpu_affinity",),
        advisory=("cpu_threads", "memory_limit_mb"),
    )
    assert restrict_effective_grant(cpu_grant, accelerator="auto") == cpu_grant
    assert restrict_effective_grant(cpu_grant, accelerator="cpu") == cpu_grant
    with pytest.raises(ValueError, match="exposes 0 GPUs"):
        restrict_effective_grant(cpu_grant, accelerator="cuda")

    gpu_grant = EffectiveResourceGrant(
        accelerator="auto",
        physical_tokens=("GPU-a",),
        local_indices=(0,),
        cpu_affinity=(0, 1, 2, 3),
        max_cpu_threads=2,
        max_dataloader_workers=1,
        memory_limit_mb=1024,
        enforced=("cpu_affinity", "cuda_visible_devices"),
        advisory=("cpu_threads", "memory_limit_mb"),
    )
    narrowed = restrict_effective_grant(gpu_grant, accelerator="cpu")
    assert narrowed.accelerator == "cpu"
    assert narrowed.physical_tokens == ()
    assert narrowed.local_indices is None
    assert "cuda_visible_devices" not in narrowed.enforced

    pinned = restrict_effective_grant(gpu_grant, accelerator="cuda")
    assert pinned.accelerator == "cuda"
    assert pinned.physical_tokens == ("GPU-a",)
    assert pinned.local_indices == (0,)


# ---------------------------------------------------------------------------
# 3. LambdaTrain build_execution_context bound-Work invariant & end-to-end WorkRunner
# ---------------------------------------------------------------------------
def _ensure_sibling_libs() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for sibling in ("LambdaTrain", "LambdaModels"):
        src = repo_root.parent / sibling / "src"
        if src.is_dir() and str(src) not in sys.path:
            sys.path.insert(0, str(src))


def test_lambdatrain_build_execution_context_derives_from_bound_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bound Works always derive LambdaTrain ResourceGrant from work.resource_grant."""
    _ensure_sibling_libs()
    from lambdaforge.integrations.lambdatrain.bridge import build_execution_context

    # Hide GPUs in environment, request gpu=0 on Work
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "none")

    class _InspectWork(Work):
        def run(self) -> dict[str, Any]:
            # Explicit accelerator="cpu" narrows cleanly
            ctx_cpu, _, _ = build_execution_context(self, accelerator="cpu")
            assert ctx_cpu.resources.accelerator == "cpu"
            assert ctx_cpu.resources.device_ids is None

            # Explicit accelerator="cuda" MUST fail because bound grant has 0 GPUs
            rejected = False
            try:
                build_execution_context(self, accelerator="cuda")
            except ValueError:
                rejected = True
            assert rejected, "Bound 0-GPU Work must reject explicit accelerator='cuda'"
            return {"ok": True}

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="lt-grant-test"\nversion="0.1.0"\n'
        '[tool.lambdaforge]\nproject_id="lt-grant-test"\n'
    )
    work_file = tmp_path / "inspect_work.py"
    work_file.write_text(
        "from lambdaforge.work import Work\n"
        "from lambdaforge.integrations.lambdatrain.bridge import build_execution_context\n\n"
        "class InspectBoundGrantWork(Work):\n"
        "    def run(self):\n"
        "        ctx_cpu, _, _ = build_execution_context(self, accelerator='cpu')\n"
        "        assert ctx_cpu.resources.accelerator == 'cpu'\n"
        "        assert ctx_cpu.resources.visible_devices is None\n"
        "        rejected = False\n"
        "        try:\n"
        "            build_execution_context(self, accelerator='cuda')\n"
        "        except ValueError:\n"
        "            rejected = True\n"
        "        assert rejected\n"
        "        self.metrics.log('val', 1.0)\n"
        "        return {'checked': True, 'accelerator': ctx_cpu.resources.accelerator}\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "work.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "inspect-bound-grant",
                "run": "inspect_work.InspectBoundGrantWork",
                "resources": {"cpu": 2, "gpu": 0},
            }
        ),
        encoding="utf-8",
    )
    sys.path.insert(0, str(tmp_path))
    try:
        res = WorkRunner(execution_root=tmp_path / "runs").run(WorkConfig.from_yaml(cfg_path))
        assert res.status == "succeeded", res.runs[0].failure
        assert res.runs[0].primary_result == {"checked": True, "accelerator": "cpu"}
    finally:
        sys.path.remove(str(tmp_path))


def test_end_to_end_lambdatrain_work_through_workrunner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Execute a bound LambdaTrainWork end-to-end through WorkRunner with telemetry & checkpoints."""
    _ensure_sibling_libs()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "none")

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="lt-e2e-work"\nversion="0.1.0"\n'
        '[tool.lambdaforge]\nproject_id="lt-e2e-work"\n'
    )
    data_file = tmp_path / "samples.json"
    data_file.write_text(
        json.dumps([{"x": 1.0, "y": 2.0}, {"x": 2.0, "y": 4.0}, {"x": 3.0, "y": 6.0}]),
        encoding="utf-8",
    )

    work_file = tmp_path / "e2e_lt_work.py"
    work_file.write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from lambdaforge.integrations.lambdatrain import (\n"
        "    LambdaTrainWork,\n"
        "    ObjectiveBinding,\n"
        "    adapt_managed_dataset,\n"
        "    build_execution_context,\n"
        ")\n"
        "from lambdatrain.telemetry import EventKind, LearningEvent\n\n"
        "class E2ELearningWork(LambdaTrainWork):\n"
        "    def run(self, data: Path, epochs: int = 2) -> dict:\n"
        "        work_input = self.inputs['data']\n"
        "        raw = json.loads(data.read_text(encoding='utf-8'))\n"
        "        pop = adapt_managed_dataset(\n"
        "            work_input,\n"
        "            raw,\n"
        "            population='train',\n"
        "            sample_ids=('s0', 's1', 's2'),\n"
        "        )\n"
        "        ctx, sink, _cancel = build_execution_context(\n"
        "            self,\n"
        "            accelerator='cpu',\n"
        "            objective_bindings=(ObjectiveBinding(metric='val_loss', target_name='loss'),),\n"
        "        )\n"
        "        for epoch in range(1, epochs + 1):\n"
        "            sink.emit(\n"
        "                LearningEvent(\n"
        "                    kind=EventKind.METRIC_OBSERVED,\n"
        "                    operation_id=ctx.operation_id,\n"
        "                    epoch=epoch,\n"
        "                    step=epoch * 10,\n"
        "                    payload={\n"
        "                        'metric': 'val_loss',\n"
        "                        'status': 'computed',\n"
        "                        'scalar': 1.0 / epoch,\n"
        "                        'window': 'epoch',\n"
        "                    },\n"
        "                )\n"
        "            )\n"
        "        sink.emit(\n"
        "            LearningEvent(\n"
        "                kind=EventKind.CHECKPOINT_PUBLISHED,\n"
        "                operation_id=ctx.operation_id,\n"
        "                epoch=epochs,\n"
        "                step=epochs * 10,\n"
        "                payload={'checkpoint_id': 'ckpt-final', 'path': str(self.checkpoints.path('final'))},\n"
        "            )\n"
        "        )\n"
        "        return {\n"
        "            'source_id': pop.provenance.source_id,\n"
        "            'accelerator': ctx.resources.accelerator,\n"
        "            'telemetry_events': len(sink.events),\n"
        "            'checkpoints': len(sink.published_checkpoints),\n"
        "            'final_loss': self.metrics.latest.get('loss'),\n"
        "        }\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "e2e-lt-study",
                "run": "e2e_lt_work.E2ELearningWork",
                "with": {"data": {"file": "samples.json"}, "epochs": 2},
                "resources": {"cpu": 2, "gpu": 0},
            }
        ),
        encoding="utf-8",
    )
    sys.path.insert(0, str(tmp_path))
    try:
        res = WorkRunner(execution_root=tmp_path / "runs").run(WorkConfig.from_yaml(cfg_path))
        assert res.status == "succeeded", res.runs[0].failure
        run = res.runs[0]
        assert run.primary_result["accelerator"] == "cpu"
        assert run.primary_result["source_id"].startswith("sha256:")
        assert run.primary_result["telemetry_events"] == 3
        assert run.primary_result["checkpoints"] == 1
        assert run.primary_result["final_loss"] == pytest.approx(0.5)
        assert run.metrics["loss"] == pytest.approx(0.5)
        telemetry_file = run.run_dir / "artifacts" / "learning_telemetry.jsonl"
        assert telemetry_file.is_file()
        lines = [
            json.loads(line) for line in telemetry_file.read_text(encoding="utf-8").splitlines()
        ]
        assert len(lines) == 3
    finally:
        sys.path.remove(str(tmp_path))


# ---------------------------------------------------------------------------
# 4. HTTP project authorization fail-closed & authoritative submit_local_work
# ---------------------------------------------------------------------------
def test_http_restricted_token_cannot_read_default_project_before_selection(
    tmp_path: Path,
) -> None:
    """A token restricted to project B must NEVER read default project A on initial requests."""
    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    for p, name in ((proj_a, "project-a"), (proj_b, "project-b")):
        p.mkdir()
        (p / "pyproject.toml").write_text(
            f'[project]\nname="{name}"\nversion="0.1.0"\n[tool.lambdaforge]\nproject_id="{name}"\n',
            encoding="utf-8",
        )

    policy = APITokenPolicy(
        {
            "tok-only-b-1234": {"READ", "PLAN", "OPERATE"},
            "tok-empty-1234": {"READ", "PLAN", "OPERATE"},
        },
        allowed_projects={
            "tok-only-b-1234": {proj_b},
            "tok-empty-1234": set(),
        },
    )

    server = LambdaForgeHTTPServer(LambdaForgeAPI(project_root=proj_a), token_policy=policy)
    server.start()
    try:
        client_b = LambdaForgeHTTPClient(server.base_url, token="tok-only-b-1234")
        client_empty = LambdaForgeHTTPClient(server.base_url, token="tok-empty-1234")

        # Restricted token MUST fail closed with 403 on initial GET /api/v1/project (never leak proj_a!)
        with pytest.raises(ForgeAPIError) as exc_info:
            client_b.project_info()
        assert exc_info.value.status_code == 403

        # Restricted token MUST fail closed on GET /api/v1/datasets too
        with pytest.raises(ForgeAPIError) as exc_info:
            client_b.list_datasets()
        assert exc_info.value.status_code == 403

        # Empty allowed_projects MUST always fail closed with 403
        with pytest.raises(ForgeAPIError) as exc_info:
            client_empty.project_info()
        assert exc_info.value.status_code == 403

        # Selecting unauthorized proj_a MUST fail with 403
        with pytest.raises(ForgeAPIError) as exc_info:
            client_b.select_project(str(proj_a))
        assert exc_info.value.status_code == 403

        # Selecting authorized proj_b succeeds, and subsequent reads are scoped to proj_b
        selected = client_b.select_project(str(proj_b))
        assert selected["project_id"] == "project-b"
        assert client_b.project_info()["project_id"] == "project-b"

        # Inspecting environments for unauthorized proj_a via query parameter MUST fail with 403
        with pytest.raises(ForgeAPIError) as exc_info:
            client_b._request("GET", f"/api/v1/environments?project_root={proj_a}")
        assert exc_info.value.status_code == 403
    finally:
        server.stop()


def test_submit_local_work_resolves_resources_and_rejects_invalid_yaml(tmp_path: Path) -> None:
    """submit_local_work validates YAML and resolves ResourceRequest before submitting a Job."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="submit-res-test"\nversion="0.1.0"\n'
        '[tool.lambdaforge]\nproject_id="submit-res-test"\n',
        encoding="utf-8",
    )
    (tmp_path / "ok_work.py").write_text(
        "from lambdaforge.work import Work\n\n"
        "class OkWork(Work):\n"
        "    def run(self) -> dict:\n"
        "        return {'ok': True}\n",
        encoding="utf-8",
    )
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("name: broken\nrun: nonexistent.MissingWork\n", encoding="utf-8")

    good_yaml = tmp_path / "good.yaml"
    good_yaml.write_text(
        yaml.safe_dump(
            {
                "name": "good-work",
                "run": "ok_work.OkWork",
                "resources": {"cpu": 2, "gpu": 0},
            }
        ),
        encoding="utf-8",
    )

    api = LambdaForgeAPI(project_root=tmp_path)
    before_jobs = len(api.list_jobs())
    with pytest.raises(ForgeAPIError) as exc_info:
        api.submit_local_work(bad_yaml)
    assert exc_info.value.status_code == 400
    assert len(api.list_jobs()) == before_jobs

    op = api.submit_local_work(good_yaml)
    record = api.jobs.get(op.operation_id, refresh=False)
    assert record.metadata["resources"]["cpu_cores"] == 2
    assert record.metadata["resources"]["gpu_count"] == 0
    assert "-m" in record.command and "lambdaforge" in record.command

    deadline = time.monotonic() + 20.0
    final = api.get_operation(op.operation_id)
    while final.state not in {"succeeded", "failed", "cancelled"} and time.monotonic() < deadline:
        time.sleep(0.1)
        final = api.get_operation(op.operation_id)
    assert final.state == "succeeded"


# ---------------------------------------------------------------------------
# 5. Non-PyTorch GPU deployment decoupling
# ---------------------------------------------------------------------------
def test_project_requires_pytorch_distinguishes_declared_dependencies(tmp_path: Path) -> None:
    """GPU requests alone do not imply PyTorch; only declared PyTorch dependencies do."""
    non_ml = tmp_path / "non_ml"
    non_ml.mkdir()
    (non_ml / "pyproject.toml").write_text(
        '[project]\nname="num-sim"\nversion="0.1.0"\ndependencies=["numpy>=1.24", "scipy"]\n',
        encoding="utf-8",
    )
    assert project_requires_pytorch(non_ml) is False

    torch_proj = tmp_path / "torch_proj"
    torch_proj.mkdir()
    (torch_proj / "pyproject.toml").write_text(
        '[project]\nname="dl-sim"\nversion="0.1.0"\ndependencies=["torch>=2.1", "numpy"]\n',
        encoding="utf-8",
    )
    assert project_requires_pytorch(torch_proj) is True

    explicit_off = tmp_path / "explicit_off"
    explicit_off.mkdir()
    (explicit_off / "pyproject.toml").write_text(
        '[project]\nname="override"\nversion="0.1.0"\ndependencies=["torch>=2.1"]\n'
        "[tool.lambdaforge]\npytorch=false\n",
        encoding="utf-8",
    )
    assert project_requires_pytorch(explicit_off) is False
