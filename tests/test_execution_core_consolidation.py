"""Targeted verification tests for Fourth Implementation: Execution Core Consolidation."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from lambdaforge.api import (
    APITokenPolicy,
    ForgeAPIError,
    LambdaForgeAPI,
    LambdaForgeHTTPClient,
    LambdaForgeHTTPServer,
)
from lambdaforge.runtime.EffectiveResourceGrant import resolve_effective_resource_grant
from lambdaforge.work.config import WorkConfig
from lambdaforge.work.models import WorkResources
from lambdaforge.work.runner import WorkRunner

REPO_ROOT = Path(__file__).resolve().parents[1]
LAMBDATRAIN_SRC = REPO_ROOT.parent / "LambdaTrain" / "src"


def _ensure_lambdatrain() -> bool:
    if not LAMBDATRAIN_SRC.is_dir():
        return False
    if str(LAMBDATRAIN_SRC) not in sys.path:
        sys.path.insert(0, str(LAMBDATRAIN_SRC))
    return True


def test_effective_grant_caps_cpu_affinity_and_never_invents_gpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirmed reproduction: cpu=999, gpu=2, unset CUDA_VISIBLE_DEVICES, 5 CPUs -> cpu=5, no GPUs."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    req = WorkResources(
        cpu=999, memory=0, gpu=2, gpu_memory=0, time=None, storage=0, processes=1
    )
    grant = resolve_effective_resource_grant(
        req,
        accelerator="auto",
        available_cpu_ids=(0, 1, 2, 3, 4),
    )
    assert grant.accelerator == "cpu"
    assert grant.local_indices is None
    assert grant.physical_tokens == ()
    assert grant.max_cpu_threads == 5
    assert grant.cpu_affinity == (0, 1, 2, 3, 4)
    assert "cpu_affinity" in grant.enforced
    assert "cpu_threads" in grant.advisory

    # Explicit CUDA with unset CUDA_VISIBLE_DEVICES and no provider grant MUST fail
    with pytest.raises(ValueError, match="no verified provider GPU allocation"):
        resolve_effective_resource_grant(
            req, accelerator="cuda", available_cpu_ids=(0, 1, 2, 3, 4)
        )

    # Strict mode rejects cpu=999 > 5 CPUs
    with pytest.raises(ValueError, match="Strict resource policy rejected cpu=999"):
        resolve_effective_resource_grant(
            WorkResources(cpu=999, memory=0, gpu=0, gpu_memory=0, time=None, storage=0, processes=1),
            accelerator="cpu",
            available_cpu_ids=(0, 1, 2, 3, 4),
            strict=True,
        )


def test_work_runtime_exposes_effective_resource_grant(tmp_path: Path) -> None:
    """Every Work executed via WorkRunner receives an authoritative bound Work.resource_grant."""
    project = tmp_path / "grant_proj"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "grant-proj"\nversion = "0.1.0"\n'
        '[tool.lambdaforge]\nproject_id = "grant-proj"\n',
        encoding="utf-8",
    )
    (project / "check_grant.py").write_text(
        "from lambdaforge import Work\n"
        "class GrantCheckWork(Work):\n"
        "    def run(self) -> dict:\n"
        "        g = self.resource_grant\n"
        "        self.outputs.value('grant', g.to_dict())\n"
        "        return {'cpus': g.max_cpu_threads, 'acc': g.accelerator}\n",
        encoding="utf-8",
    )
    (project / "check.yaml").write_text(
        "name: grant-check\nrun: check_grant.GrantCheckWork\nresources:\n  cpu: 2\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(project))
    try:
        res = WorkRunner(execution_root=tmp_path / "exec").run(
            WorkConfig.from_yaml(project / "check.yaml")
        )
        assert res.status == "succeeded"
        grant_dict = res.outputs["grant-check"]["grant"]
        assert grant_dict["max_cpu_threads"] >= 1
        assert len(grant_dict["cpu_affinity"]) >= 1
    finally:
        sys.path.remove(str(project))


def test_step_window_does_not_suppress_epoch_completed_evaluation() -> None:
    """Confirmed reproduction: Epoch 1 step 2 (window=step, 0.2) + EPOCH_COMPLETED (0.8) keeps BOTH."""
    if not _ensure_lambdatrain():
        pytest.skip("Sibling LambdaTrain repository not present.")

    from lambdatrain.telemetry.events import EventKind, LearningEvent

    from lambdaforge.integrations.lambdatrain import ForgeTelemetrySink

    sink = ForgeTelemetrySink()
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
            kind=EventKind.EPOCH_COMPLETED,
            operation_id="op-1",
            population="validation",
            epoch=1,
            step=4,
            payload={"metrics": {"accuracy": 0.8}},
        )
    )
    assert sink.observed_scalars["validation_accuracy"] == [(2, 0.2), (4, 0.8)]


def test_required_learning_recovery_refuses_silent_fresh_restart(tmp_path: Path) -> None:
    """When resume=True and checkpoint receipt is missing, LambdaTrainWork MUST raise."""
    if not _ensure_lambdatrain():
        pytest.skip("Sibling LambdaTrain repository not present.")

    import torch

    from lambdaforge.integrations.lambdatrain import LambdaTrainWork

    work = LambdaTrainWork()
    with pytest.raises(RuntimeError, match="Required learning recovery failed"):
        work.run(
            trainer={"backend": "torch", "max_epochs": 1, "batch_size": 4, "seed": 1},
            model=torch.nn.Linear(2, 2),
            objective={"loss": {"type": "cross_entropy"}},
            resume=True,
            accelerator="cpu",
        )


def test_http_job_ownership_rerun_and_project_restricted_sessions(tmp_path: Path) -> None:
    """HTTP submit uses authoritative JobService/JobStore, preserves rerun, enforces allowed_projects."""
    proj_1 = tmp_path / "p1"
    proj_2 = tmp_path / "p2"
    for p, pid in ((proj_1, "p1"), (proj_2, "p2")):
        p.mkdir()
        (p / "pyproject.toml").write_text(
            f'[project]\nname = "{pid}"\nversion = "0.1.0"\n'
            f'[tool.lambdaforge]\nproject_id = "{pid}"\n',
            encoding="utf-8",
        )
    (proj_1 / "job_work.py").write_text(
        "from lambdaforge import Work\n"
        "class QuickWork(Work):\n"
        "    def run(self, k: int = 1) -> dict:\n"
        "        self.metrics.log('v', float(k), step=1)\n"
        "        return {'v': float(k)}\n",
        encoding="utf-8",
    )
    (proj_1 / "quick.yaml").write_text(
        "name: quick-job\nrun: job_work.QuickWork\nwith:\n  k: 7\n",
        encoding="utf-8",
    )

    policy = APITokenPolicy(
        {
            "restricted-oper-token": {"READ", "PLAN", "OPERATE"},
            "global-admin-token": {"READ", "PLAN", "OPERATE"},
        },
        allowed_projects={
            "restricted-oper-token": {proj_1},
            "global-admin-token": None,
        },
    )
    api = LambdaForgeAPI(project_root=proj_1)
    with LambdaForgeHTTPServer(api, host="127.0.0.1", port=0, token_policy=policy) as server:
        restricted = LambdaForgeHTTPClient(server.base_url, token="restricted-oper-token")
        admin = LambdaForgeHTTPClient(server.base_url, token="global-admin-token")

        # Restricted session CANNOT switch to unauthorized proj_2
        with pytest.raises(ForgeAPIError) as exc_403:
            restricted.select_project(str(proj_2))
        assert exc_403.value.status_code == 403

        # Global admin CAN switch to proj_2
        assert admin.select_project(str(proj_2))["project_id"] == "p2"

        # Submit through authoritative JobService preserving rerun=True
        submitted = restricted.submit_local_work(str(proj_1 / "quick.yaml"), rerun=True)
        job_id = submitted["operation_id"]
        assert submitted["result"]["rerun"] is True
        assert submitted["result"]["job_id"] == job_id

        deadline = time.monotonic() + 15.0
        final = submitted
        while time.monotonic() < deadline:
            final = restricted.get_operation(job_id)
            if final["state"] in {"succeeded", "failed", "cancelled"}:
                break
            time.sleep(0.1)
        assert final["state"] == "succeeded"
