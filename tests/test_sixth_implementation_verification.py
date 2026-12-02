"""Sixth-implementation verification tests:
1. Failed/cancelled/timeout/unknown/interrupted Job API diagnostics (HTTP & Python API).
2. Strict resource guarantees (RAM, GPU memory, storage, authorized/enforced/observed/advisory).
3. Authoritative transitive backend dependency detection (lambdatrain[neural], requirements.txt).
4. Real ExecutionBundleBuilder + ProjectWheelBuilder deployment identity, reuse & invalidation.
5. Real LambdaTrain Trainer interrupted learning recovery through WorkRunner.
"""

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
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.CudaCompatibilityResolver import project_requires_pytorch
from lambdaforge.controlplane.ExecutionBundleBuilder import ExecutionBundleBuilder
from lambdaforge.controlplane.jobs import JobRecord, JobState
from lambdaforge.controlplane.ProjectWheelBuilder import ProjectWheelBuilder
from lambdaforge.runtime.EffectiveResourceGrant import resolve_effective_resource_grant
from lambdaforge.work import WorkConfig, WorkRunner
from lambdaforge.work.models import WorkResources


def _ensure_sibling_libs() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for sibling in ("LambdaTrain", "LambdaModels"):
        src = repo_root.parent / sibling / "src"
        if src.is_dir() and str(src) not in sys.path:
            sys.path.insert(0, str(src))


# ---------------------------------------------------------------------------
# 1. Failed / cancelled / timeout / unknown / interrupted Job API diagnostics
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("state", "expected_code"),
    [
        (JobState.SUCCEEDED, None),
        (JobState.FAILED, "JOB_FAILED"),
        (JobState.CANCELLED, "JOB_CANCELLED"),
        (JobState.TIMEOUT, "JOB_TIMEOUT"),
        (JobState.UNKNOWN, "JOB_STATE_UNKNOWN"),
    ],
)
def test_job_record_to_operation_handles_all_states_without_exit_code_attribute(
    state: JobState, expected_code: str | None
) -> None:
    """_job_record_to_operation uses JobRecord + OperationalHealth contracts (never record.exit_code)."""
    record = JobRecord(
        job_id=f"job-{state.value}",
        cluster="local",
        scheduler="local",
        scheduler_id="pid-999",
        state=state,
        command=("python", "-m", "lambdaforge", "run", "w.yaml"),
        work_dir="/tmp",
        resources={"cpu_cores": 1},
        created_at_utc="2026-01-01T00:00:00Z",
        updated_at_utc="2026-01-01T00:00:05Z",
        stderr="RuntimeError: synthetic worker boom\n" if state == JobState.FAILED else "",
        metadata={
            "exit_code": 1 if state == JobState.FAILED else 0,
            "interrupted": state == JobState.UNKNOWN,
        },
    )
    op = LambdaForgeAPI._job_record_to_operation(record)
    assert op.state == state.value
    assert op.result is not None
    assert "operational" in op.result
    if expected_code is None:
        assert op.error is None
    else:
        assert op.error is not None
        assert op.error["code"] == expected_code
        assert op.error["message"]


def test_http_failed_work_returns_structured_diagnostics_not_500(tmp_path: Path) -> None:
    """Submitting a failing Work over HTTP returns structured JOB_FAILED diagnostics, not HTTP 500."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="fail-http-test"\nversion="0.1.0"\n'
        '[tool.lambdaforge]\nproject_id="fail-http-test"\n',
        encoding="utf-8",
    )
    (tmp_path / "failing_work.py").write_text(
        "from lambdaforge.work import Work\n\n"
        "class AlwaysFailWork(Work):\n"
        "    def run(self) -> dict:\n"
        "        raise RuntimeError('intentional scientific failure')\n",
        encoding="utf-8",
    )
    cfg = tmp_path / "fail.yaml"
    cfg.write_text(
        yaml.safe_dump({"name": "always-fail", "run": "failing_work.AlwaysFailWork"}),
        encoding="utf-8",
    )
    policy = APITokenPolicy(
        {"tok-admin-1234": {"READ", "PLAN", "OPERATE"}},
        allowed_projects={"tok-admin-1234": {tmp_path.resolve()}},
    )
    server = LambdaForgeHTTPServer(LambdaForgeAPI(project_root=tmp_path), token_policy=policy)
    server.start()
    try:
        client = LambdaForgeHTTPClient(server.base_url, token="tok-admin-1234")
        submitted = client.submit_local_work(str(cfg))
        op_id = submitted["operation_id"]
        deadline = time.monotonic() + 20.0
        status = client.get_operation(op_id)
        while status["state"] not in {"succeeded", "failed", "cancelled", "timeout"} and time.monotonic() < deadline:
            time.sleep(0.15)
            status = client.get_operation(op_id)
        assert status["state"] == "failed"
        assert status["error"] is not None
        assert status["error"]["code"] == "JOB_FAILED"
        assert "operational" in status["result"]
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# 2. Strict resource guarantees
# ---------------------------------------------------------------------------
def test_strict_resource_policy_rejects_unverified_memory_gpu_memory_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """strict=True never silently downgrades unverified RAM/GPU-mem/storage into advisory budgets."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "none")
    for label, kw in (
        ("memory", {"memory": 512 * 1024**2}),
        ("gpu_memory", {"gpu_memory": 1024**3}),
        ("storage", {"storage": 1024**3}),
    ):
        req = WorkResources(
            cpu=1,
            gpu=0,
            memory=kw.get("memory", 0),
            gpu_memory=kw.get("gpu_memory", 0),
            time=None,
            storage=kw.get("storage", 0),
            processes=1,
        )
        # Non-strict marks them explicitly as advisory
        soft = resolve_effective_resource_grant(req, strict=False)
        assert any(label in item for item in soft.advisory)
        assert not any(label in item for item in soft.enforced)

        # Strict rejects unverified requirements
        with pytest.raises(ValueError, match="Strict resource policy rejected"):
            resolve_effective_resource_grant(req, strict=True)

    # Strict SUCCEEDS when verified enforced limits are explicitly provided
    req_all = WorkResources(
        cpu=1,
        gpu=0,
        memory=512 * 1024**2,
        gpu_memory=0,
        time=None,
        storage=256 * 1024**2,
        processes=1,
    )
    verified = resolve_effective_resource_grant(
        req_all,
        strict=True,
        enforced_memory_bytes=1024**3,
        enforced_storage_bytes=1024**3,
        observed_resources={"host_free_bytes": 1024**3},
    )
    assert "memory_limit_mb" in verified.enforced
    assert "storage_bytes" in verified.enforced
    assert "memory_limit_mb" in verified.authorized
    assert verified.observed["host_free_bytes"] == 1024**3


# ---------------------------------------------------------------------------
# 3. Transitive backend dependency requirements (lambdatrain[neural], requirements.txt)
# ---------------------------------------------------------------------------
def test_project_requires_pytorch_resolves_extras_and_requirements_txt(tmp_path: Path) -> None:
    """Authoritative PEP 508 + metadata resolution handles extras and requirements.txt alongside pyproject.toml."""
    p_plain = tmp_path / "lt_plain"
    p_plain.mkdir()
    (p_plain / "pyproject.toml").write_text(
        '[project]\nname="lt-plain"\nversion="0.1.0"\ndependencies=["lambdatrain>=0.1"]\n',
        encoding="utf-8",
    )
    assert project_requires_pytorch(p_plain) is False

    p_neural = tmp_path / "lt_neural"
    p_neural.mkdir()
    (p_neural / "pyproject.toml").write_text(
        '[project]\nname="lt-neural"\nversion="0.1.0"\ndependencies=["lambdatrain[neural]>=0.1"]\n',
        encoding="utf-8",
    )
    assert project_requires_pytorch(p_neural) is True

    p_both = tmp_path / "both_files"
    p_both.mkdir()
    (p_both / "pyproject.toml").write_text(
        '[project]\nname="both"\nversion="0.1.0"\ndependencies=["numpy"]\n',
        encoding="utf-8",
    )
    (p_both / "requirements.txt").write_text("torch>=2.1\n", encoding="utf-8")
    assert project_requires_pytorch(p_both) is True


# ---------------------------------------------------------------------------
# 4. Real ExecutionBundleBuilder + ProjectWheelBuilder deployment identities
# ---------------------------------------------------------------------------
def test_real_bundle_and_wheel_builder_identity_reuse_and_invalidation(tmp_path: Path) -> None:
    """Real ExecutionBundleBuilder computes deployment identities for reuse vs code/dep invalidation."""
    proj = tmp_path / "consumer_proj"
    pkg = proj / "src" / "consumer_proj"
    pkg.mkdir(parents=True)
    (proj / "pyproject.toml").write_text(
        '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n'
        '[project]\nname="consumer-proj"\nversion="0.1.0"\n'
        'dependencies=["PyYAML>=6.0"]\n'
        '[tool.setuptools.packages.find]\nwhere=["src"]\n'
        '[tool.lambdaforge]\nproject_id="consumer-proj"\n',
        encoding="utf-8",
    )
    (pkg / "__init__.py").write_text(
        "from lambdaforge.work import Work\n\n"
        "class ScaleWork(Work):\n"
        "    def run(self, scale: float = 2.0) -> dict:\n"
        "        return {'value': 10.0 * scale}\n",
        encoding="utf-8",
    )
    cfg_a = proj / "run_a.yaml"
    cfg_a.write_text(
        yaml.safe_dump({"name": "scale-a", "run": "consumer_proj.ScaleWork", "with": {"scale": 2.0}}),
        encoding="utf-8",
    )
    cfg_b = proj / "run_b.yaml"
    cfg_b.write_text(
        yaml.safe_dump({"name": "scale-b", "run": "consumer_proj.ScaleWork", "with": {"scale": 5.0}}),
        encoding="utf-8",
    )

    # Real ProjectWheelBuilder builds an actual installable wheel from the consumer project
    wheel_builder = ProjectWheelBuilder(tmp_path / "wheel-cache")
    built_wheel = wheel_builder.build(proj)
    assert built_wheel.is_file() and built_wheel.suffix == ".whl"

    profile = ClusterProfile(
        name="local-bundle-test",
        transport="local",
        scheduler="local",
        environment="managed",
        python=sys.executable,
        workspace=str(tmp_path / "ws"),
    )
    builder = ExecutionBundleBuilder(tmp_path / "bundles")
    sys.path.insert(0, str(proj / "src"))
    try:
        b1 = builder.build(cfg_a, profile)
        b2 = builder.build(cfg_b, profile)
        # Parameter-only change keeps the exact same environment_id!
        assert b1.environment_id is not None
        assert b1.environment_id == b2.environment_id

        # Dependency change in pyproject.toml invalidates environment_id and bundle_id
        (proj / "pyproject.toml").write_text(
            '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n'
            '[project]\nname="consumer-proj"\nversion="0.1.0"\n'
            'dependencies=["PyYAML>=6.0", "jsonschema>=4.0"]\n'
            '[tool.setuptools.packages.find]\nwhere=["src"]\n'
            '[tool.lambdaforge]\nproject_id="consumer-proj"\n',
            encoding="utf-8",
        )
        b3 = builder.build(cfg_a, profile)
        assert b3.environment_id != b1.environment_id
        assert b3.bundle_id != b1.bundle_id
    finally:
        sys.path.remove(str(proj / "src"))


# ---------------------------------------------------------------------------
# 5. Real LambdaTrain Trainer interrupted learning recovery through WorkRunner
# ---------------------------------------------------------------------------
def test_real_lambdatrain_trainer_interrupted_recovery_through_workrunner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real LambdaTrain.Trainer optimization, checkpointing, interruption, and Attempt-2 recovery."""
    _ensure_sibling_libs()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "none")

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="lt-real-recovery"\nversion="0.1.0"\n'
        '[tool.lambdaforge]\nproject_id="lt-real-recovery"\n',
        encoding="utf-8",
    )
    data_file = tmp_path / "linear_data.json"
    rows = [{"x": [float(i), float(i) * 0.5], "y": [2.0 * i + 1.0]} for i in range(1, 17)]
    data_file.write_text(json.dumps(rows), encoding="utf-8")

    # Sentinel file controls deterministic interruption on Attempt 1 ONLY
    sentinel = tmp_path / "interrupt_once.flag"
    sentinel.write_text("1", encoding="utf-8")

    work_file = tmp_path / "real_lt_recovery_work.py"
    work_file.write_text(
        "import json\n"
        "from pathlib import Path\n"
        "import torch\n"
        "from torch import nn\n"
        "from torch.utils.data import Dataset\n"
        "import lambdatrain as lt\n"
        "from lambdaforge.integrations.lambdatrain import (\n"
        "    LambdaTrainWork,\n"
        "    ObjectiveBinding,\n"
        "    adapt_managed_dataset,\n"
        "    build_execution_context,\n"
        ")\n\n"
        "class _LinearDataset(Dataset):\n"
        "    def __init__(self, records):\n"
        "        self.records = records\n"
        "    def __len__(self):\n"
        "        return len(self.records)\n"
        "    def __getitem__(self, idx):\n"
        "        r = self.records[idx]\n"
        "        return {\n"
        "            'inputs': torch.tensor(r['x'], dtype=torch.float32),\n"
        "            'targets': torch.tensor(r['y'], dtype=torch.float32),\n"
        "        }\n\n"
        "class RealLinearRecoveryWork(LambdaTrainWork):\n"
        "    def run(self, data: Path, sentinel_path: str, target_epochs: int = 4) -> dict:\n"
        "        raw = json.loads(data.read_text(encoding='utf-8'))\n"
        "        pop = adapt_managed_dataset(\n"
        "            self.inputs['data'],\n"
        "            raw,\n"
        "            population='train',\n"
        "            sample_ids=tuple(f's{i}' for i in range(len(raw))),\n"
        "        )\n"
        "        ds = _LinearDataset(raw)\n"
        "        ds._lambdatrain_content_id = pop.provenance.source_id\n"
        "        torch.manual_seed(42)\n"
        "        model = nn.Linear(2, 1)\n"
        "        flag = Path(sentinel_path)\n"
        "        interrupt_now = flag.exists()\n"
        "        receipt_file = self.checkpoints.path('lambdatrain_resume_receipt.json')\n"
        "        cancel_holder = {}\n"
        "        def _on_ckpt(entry):\n"
        "            if entry.get('checkpoint_id'):\n"
        "                receipt_file.write_text(\n"
        "                    json.dumps({'checkpoint_id': entry['checkpoint_id']}), encoding='utf-8'\n"
        "                )\n"
        "            if interrupt_now and entry.get('epoch') == 2 and flag.exists():\n"
        "                flag.unlink()\n"
        "                cancel_holder['bridge'].token.cancel('Simulated interruption after epoch 2')\n"
        "        ctx, sink, cancel = build_execution_context(\n"
        "            self,\n"
        "            accelerator='cpu',\n"
        "            seed=42,\n"
        "            objective_bindings=(ObjectiveBinding(metric='val_loss', target_name='val_loss'),),\n"
        "            on_checkpoint_published=_on_ckpt,\n"
        "        )\n"
        "        cancel_holder['bridge'] = cancel\n"
        "        resume_from = None\n"
        "        if self.resuming:\n"
        "            assert receipt_file.is_file(), 'Expected persisted checkpoint receipt on resume'\n"
        "            resume_from = json.loads(receipt_file.read_text(encoding='utf-8'))['checkpoint_id']\n"
        "            assert ctx.checkpoint_store.exists(resume_from), 'Checkpoint missing in store'\n"
        "        trainer = lt.Trainer(\n"
        "            lt.TrainerConfig(\n"
        "                backend='torch',\n"
        "                max_epochs=target_epochs,\n"
        "                batch_size=4,\n"
        "                seed=42,\n"
        "                deterministic=True,\n"
        "                checkpointing=lt.CheckpointConfig(\n"
        "                    save_latest=True,\n"
        "                    save_best=True,\n"
        "                    every_n_epochs=1,\n"
        "                ),\n"
        "            )\n"
        "        )\n"
        "        result = trainer.fit(\n"
        "            model=model,\n"
        "            train_data=ds,\n"
        "            val_data=ds,\n"
        "            loss=nn.MSELoss(),\n"
        "            context=ctx,\n"
        "            resume_from=resume_from,\n"
        "        )\n"
        "        if interrupt_now:\n"
        "            raise RuntimeError('Simulated crash after epoch 2 checkpoint publication')\n"
        "        return {\n"
        "            'source_id': pop.provenance.source_id,\n"
        "            'resumed_from': resume_from,\n"
        "            'epochs_completed': result.completed_epochs,\n"
        "            'checkpoints_published': len(sink.published_checkpoints),\n"
        "            'accelerator': ctx.resources.accelerator,\n"
        "            'train_history_len': len(result.train_history),\n"
        "        }\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "recover_train.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "real-lt-recovery",
                "run": "real_lt_recovery_work.RealLinearRecoveryWork",
                "with": {
                    "data": {"file": "linear_data.json"},
                    "sentinel_path": str(sentinel),
                    "target_epochs": 4,
                },
                "resources": {"cpu": 2, "gpu": 0},
            }
        ),
        encoding="utf-8",
    )

    sys.path.insert(0, str(tmp_path))
    try:
        runner = WorkRunner(execution_root=tmp_path / "runs")
        # Attempt 1: runs epochs 1-2 with real Trainer, publishes real checkpoints, then crashes
        first = runner.run(WorkConfig.from_yaml(cfg_path))
        assert first.status == "failed"
        assert first.runs[0].attempt_number == 1
        assert "Simulated crash after epoch 2" in str(first.runs[0].failure)

        # Attempt 2: resumes same Execution, restores real LambdaTrain checkpoint, finishes epoch 4!
        second = runner.run(WorkConfig.from_yaml(cfg_path), resume_execution=first.execution_dir)
        assert second.status == "succeeded", second.runs[-1].failure
        assert second.execution_id == first.execution_id
        latest_run = second.runs[-1]
        assert latest_run.attempt_number == 2
        assert latest_run.primary_result["resumed_from"] is not None
        assert latest_run.primary_result["epochs_completed"] == 4
        assert latest_run.primary_result["accelerator"] == "cpu"
        assert latest_run.primary_result["source_id"].startswith("sha256:")
        assert latest_run.primary_result["checkpoints_published"] >= 2
    finally:
        sys.path.remove(str(tmp_path))
