"""Acceptance & correctness verification suite covering LambdaForge Reform Scenarios A–I."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lambdaforge.api import (
    APITokenPolicy,
    AuthorizationError,
    ConflictError,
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
    RetentionPolicy,
    TransferRoute,
    TransferService,
)
from lambdaforge.work.config import WorkConfig
from lambdaforge.work.models import WorkInput, WorkResources
from lambdaforge.work.runner import WorkRunner

REPO_ROOT = Path(__file__).resolve().parents[1]
LAMBDATRAIN_SRC = REPO_ROOT.parent / "LambdaTrain" / "src"
LAMBDAMODELS_SRC = REPO_ROOT.parent / "LambdaModels" / "src"


def _ensure_sibling_libs() -> bool:
    if not (LAMBDATRAIN_SRC.is_dir() and LAMBDAMODELS_SRC.is_dir()):
        return False
    for path in (str(LAMBDATRAIN_SRC), str(LAMBDAMODELS_SRC)):
        if path not in sys.path:
            sys.path.insert(0, path)
    return True


# ---------------------------------------------------------------------------
# Scenario A: Lightweight non-ML research (zero torch/lightning/textual)
# ---------------------------------------------------------------------------
def test_acceptance_a_lightweight_non_ml_research(tmp_path: Path) -> None:
    """Ordinary scientific sweep executes with torch/lightning/textual blocked."""
    project = tmp_path / "sim_project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "sim-project"\nversion = "0.1.0"\n'
        '[tool.lambdaforge]\nproject_id = "sim-project"\n',
        encoding="utf-8",
    )
    (project / "oscillator.py").write_text(
        """
from lambdaforge import Work

class DampedOscillatorWork(Work):
    \"\"\"Pure-Python numerical simulation Work requiring zero ML libraries.\"\"\"

    def run(self, damping: float = 0.2, frequency: float = 2.0) -> dict:
        energy_ratio = 1.0 / (1.0 + (damping - 0.35) ** 2 + 0.1 * (frequency - 2.0) ** 2)
        self.metrics.log("stability", float(energy_ratio), step=1)
        self.outputs.value("parameters_used", {"damping": damping, "frequency": frequency})
        report = self.run_dir / "simulation.json"
        report.write_text(f'{{"energy_ratio": {energy_ratio:.6f}}}\\n', encoding="utf-8")
        self.outputs.artifact("simulation_report", report, role="report")
        return {"stability": float(energy_ratio)}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    (project / "sweep.yaml").write_text(
        """
name: oscillator-sweep
run: oscillator.DampedOscillatorWork
with:
  frequency: 2.0
search:
  strategy: exhaustive
  damping: {values: [0.1, 0.35, 0.7]}
""".strip()
        + "\n",
        encoding="utf-8",
    )

    script = f"""
import sys
for blocked in (
    "torch", "lightning", "pytorch_lightning", "torchmetrics",
    "textual", "textual_plot", "lambdatrain", "lambdamodels"
):
    sys.modules[blocked] = None

sys.path.insert(0, {str(project)!r})
from pathlib import Path
from lambdaforge.api import LambdaForgeAPI
from lambdaforge.work.config import WorkConfig
from lambdaforge.work.runner import WorkRunner

config = WorkConfig.from_yaml(Path({str(project / "sweep.yaml")!r}))
runner = WorkRunner(execution_root=Path({str(tmp_path / "exec")!r}))
result = runner.run(config)
assert result.status == "succeeded"
assert len(result.runs) == 3

api = LambdaForgeAPI(project_root=Path({str(project)!r}))
assert api.capabilities()["features"]["tui"] is False
assert api.capabilities()["integrations"]["lambdatrain"] is False
works = api.discover_works()
assert any(w["class_name"] == "DampedOscillatorWork" for w in works)
print("SCENARIO_A_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SCENARIO_A_OK" in proc.stdout


# ---------------------------------------------------------------------------
# Scenario B: Transparent learning integration + real telemetry & WorkInput ID
# ---------------------------------------------------------------------------
def test_acceptance_b_transparent_learning_telemetry_and_dataset_identity(tmp_path: Path) -> None:
    """Verify real METRIC_OBSERVED capture, exact WorkInput identity, and WorkRunner execution."""
    if not _ensure_sibling_libs():
        pytest.skip("Sibling LambdaTrain / LambdaModels repositories not present.")

    from lambdatrain.data import ArrayDataAdapter, DataBundle
    from lambdatrain.telemetry.events import EventKind, LearningEvent

    from lambdaforge.integrations.lambdamodels import LambdaModelsCatalog
    from lambdaforge.integrations.lambdatrain import (
        ForgeTelemetrySink,
        LambdaTrainWork,
        ObjectiveBinding,
        adapt_managed_dataset,
        validate_learning_spec,
    )

    assert LambdaModelsCatalog.is_available()

    # 1. Exact WorkInput identity preservation (never falls back to display name "data")
    work_input = WorkInput(
        name="data",
        kind="dataset",
        logical_source="clinical-cohort@2",
        path=tmp_path / "cohort",
        sha256="ab" * 32,
        content_id="ds-content-exact-001",
    )
    rng = np.random.default_rng(123)
    X = rng.normal(size=(64, 6)).astype(np.float32)
    y = ((X[:, 0] + 0.5 * X[:, 1]) > 0).astype(np.int64)
    train_pop = adapt_managed_dataset(
        work_input, ArrayDataAdapter(X[:48], y[:48]), population="train"
    )
    assert train_pop.provenance.source_id == "ds-content-exact-001"
    assert train_pop.provenance.source_id != "data"

    # Missing exact identity must fail explicitly rather than inventing "data"
    bad_input = WorkInput(name="data", kind="dataset", logical_source="x", path=tmp_path)
    with pytest.raises(ValueError, match="exact immutable identity"):
        adapt_managed_dataset(bad_input, ArrayDataAdapter(X[:4], y[:4]), population="train")

    # 2. Real LambdaTrain METRIC_OBSERVED payload capture, deduplication & incremental streaming
    stream_path = tmp_path / "telemetry.jsonl"
    logged: list[tuple[str, float, int | None, str | None]] = []

    class _MockMetrics:
        def log(
            self, name: str, value: float, *, step: int | None = None, split: str | None = None
        ) -> None:
            logged.append((name, float(value), step, split))

    class _MockWork:
        metrics = _MockMetrics()
        stop_requested = False

        def log(self, msg: object, *, level: str = "info") -> None:
            del msg, level

    sink = ForgeTelemetrySink(
        _MockWork(),  # type: ignore[arg-type]
        telemetry_path=stream_path,
        objective_bindings=(
            ObjectiveBinding(metric="accuracy", target_name="hpo_acc", population="validation"),
        ),
    )
    # Real LambdaTrain METRIC_OBSERVED payload format
    sink.emit(
        LearningEvent(
            kind=EventKind.METRIC_OBSERVED,
            operation_id="op-1",
            population="validation",
            epoch=1,
            step=10,
            payload={
                "metric": "accuracy",
                "status": "computed",
                "scalar": 0.9,
                "valid_support": 10,
                "total_support": 10,
                "window": "epoch",
            },
        )
    )
    # Duplicate in EPOCH_COMPLETED must NOT double-count
    sink.emit(
        LearningEvent(
            kind=EventKind.EPOCH_COMPLETED,
            operation_id="op-1",
            population="validation",
            epoch=1,
            step=10,
            payload={"metrics": {"accuracy": 0.9}},
        )
    )
    # Undefined metric must NOT be logged as a valid scalar
    sink.emit(
        LearningEvent(
            kind=EventKind.METRIC_OBSERVED,
            operation_id="op-1",
            population="validation",
            epoch=1,
            step=10,
            payload={
                "metric": "auroc",
                "status": "undefined",
                "scalar": None,
                "undefined_reason": "single_class",
                "valid_support": 0,
                "total_support": 10,
            },
        )
    )
    assert ("accuracy", 0.9, 10, "validation") in logged
    assert ("hpo_acc", 0.9, 10, None) in logged
    assert sum(1 for item in logged if item[0] == "accuracy") == 1  # deduplicated
    assert not any(item[0] == "auroc" for item in logged)  # undefined rejected
    assert len(stream_path.read_text(encoding="utf-8").splitlines()) == 3  # streamed incrementally

    # 3. Declarative learning spec validation + execution via LambdaTrainWork
    spec = {
        "trainer": {
            "backend": "torch",
            "max_epochs": 2,
            "batch_size": 16,
            "seed": 11,
            "early_stopping": {"monitor": "val.loss", "mode": "min", "patience": 2},
            "checkpointing": {"save_latest": True, "save_best": True, "monitor": "val.loss"},
        },
        "model": {"type": "mlp", "params": {"in_features": 6, "out_features": 2, "hidden": [12]}},
        "objective": {"loss": {"type": "cross_entropy"}},
        "metrics": [
            {"name": "accuracy", "type": "multiclass.accuracy", "params": {"num_classes": 2}},
            {"name": "f1", "type": "multiclass.f1", "params": {"num_classes": 2}},
        ],
    }
    validated = validate_learning_spec(spec)
    assert validated["validated"] is True
    val_pop = adapt_managed_dataset(
        work_input, ArrayDataAdapter(X[48:], y[48:]), population="validation"
    )
    bundle = DataBundle(train=train_pop, val=val_pop)

    summary = LambdaTrainWork().run(
        trainer=spec["trainer"],
        model=spec["model"],
        objective=spec["objective"],
        metrics=spec["metrics"],
        data=bundle,
        accelerator="cpu",
    )
    assert summary["mode"] == "trainer"
    assert summary["completed_cleanly"] is True
    assert "accuracy" in summary["final_scalars"]
    assert "f1" in summary["final_scalars"]


# ---------------------------------------------------------------------------
# Scenario C: Complex multi-stage scientific learning procedure
# ---------------------------------------------------------------------------
def test_acceptance_c_complex_scientific_learning_procedure(tmp_path: Path) -> None:
    """Multi-stage LearningProcedure (pretrain -> custom -> finetune -> eval) + leakage guard."""
    if not _ensure_sibling_libs():
        pytest.skip("Sibling LambdaTrain / LambdaModels repositories not present.")

    import torch
    from lambdatrain.config import TrainerConfig
    from lambdatrain.core import LeakageError
    from lambdatrain.data import ArrayDataAdapter
    from lambdatrain.objectives import SupervisedObjective
    from lambdatrain.procedures import CustomStage, EvaluateStage, FitStage, LearningProcedure

    from lambdaforge.integrations.lambdatrain import LambdaTrainWork, adapt_managed_dataset

    rng = np.random.default_rng(99)
    X_pre = rng.normal(size=(32, 4)).astype(np.float32)
    y_pre = (X_pre[:, 0] > 0).astype(np.int64)
    X_ft = rng.normal(size=(32, 4)).astype(np.float32)
    y_ft = (X_ft[:, 1] > 0).astype(np.int64)
    X_test = rng.normal(size=(16, 4)).astype(np.float32)
    y_test = (X_test[:, 1] > 0).astype(np.int64)

    pre_in = WorkInput(
        name="pre", kind="dataset", logical_source="pre@1", path=tmp_path, content_id="cid-pre"
    )
    ft_in = WorkInput(
        name="ft", kind="dataset", logical_source="ft@1", path=tmp_path, content_id="cid-ft"
    )

    pretrain_pop = adapt_managed_dataset(pre_in, ArrayDataAdapter(X_pre, y_pre), population="train")
    ft_train_pop = adapt_managed_dataset(
        ft_in, ArrayDataAdapter(X_ft[:24], y_ft[:24]), population="train"
    )
    ft_val_pop = adapt_managed_dataset(
        ft_in, ArrayDataAdapter(X_ft[24:], y_ft[24:]), population="validation"
    )
    test_pop = adapt_managed_dataset(ft_in, ArrayDataAdapter(X_test, y_test), population="test")

    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
    objective = SupervisedObjective(loss=torch.nn.CrossEntropyLoss())

    def derive_stage(state: Any, context: Any) -> dict[str, Any]:
        del context
        return {"derived_threshold": 0.5, "has_model": "model" in state.artifacts}

    procedure = LearningProcedure(
        stages=[
            FitStage(
                stage_id="pretrain",
                config=TrainerConfig(backend="torch", max_epochs=1, batch_size=16, seed=1),
                model_key="model",
                train_data_key="pretrain_data",
                objective=objective,
                population="train",
            ),
            CustomStage(stage_id="derive_supervision", fn=derive_stage),
            FitStage(
                stage_id="finetune",
                config=TrainerConfig(backend="torch", max_epochs=2, batch_size=16, seed=2),
                model_key="model",
                train_data_key="ft_train",
                val_data_key="ft_val",
                objective=objective,
            ),
            EvaluateStage(
                stage_id="final_eval",
                model_key="model",
                data_key="test_data",
                population="test",
            ),
        ],
        procedure_id="multistage-scientific-procedure",
    )

    work = LambdaTrainWork()
    summary = work.run(
        procedure=procedure,
        initial_artifacts={
            "model": model,
            "pretrain_data": pretrain_pop,
            "ft_train": ft_train_pop,
            "ft_val": ft_val_pop,
            "test_data": test_pop,
        },
        accelerator="cpu",
    )
    assert summary["mode"] == "procedure"
    assert summary["completed_cleanly"] is True
    assert [s["stage_id"] for s in summary["stages"]] == [
        "pretrain",
        "derive_supervision",
        "finetune",
        "final_eval",
    ]

    bad_procedure = LearningProcedure(
        stages=[
            FitStage(
                stage_id="bad_fit",
                config=TrainerConfig(backend="torch", max_epochs=1, batch_size=8, seed=1),
                model_key="model",
                train_data_key="test_data",
                objective=objective,
            )
        ],
        procedure_id="leakage-check",
    )
    with pytest.raises(LeakageError):
        work.run(
            procedure=bad_procedure,
            initial_artifacts={"model": model, "test_data": test_pop},
            accelerator="cpu",
        )


# ---------------------------------------------------------------------------
# Scenario D: Environment identity + PyTorch-free ManagedEnvironmentProvider
# ---------------------------------------------------------------------------
def test_acceptance_d_environment_identity_and_no_torch_verify() -> None:
    """Separate environment identities and verification of a PyTorch-free environment."""
    from lambdaforge.controlplane.ClusterProfile import ClusterProfile
    from lambdaforge.controlplane.CommandResult import CommandResult
    from lambdaforge.controlplane.EnvironmentIdentity import EnvironmentIdentity
    from lambdaforge.controlplane.ManagedEnvironmentProvider import ManagedEnvironmentProvider

    w1 = {"name": "numpy-2.2.1.whl", "sha256": "a" * 64, "size_bytes": 1000}
    w2 = {"name": "pyyaml-6.0.3.whl", "sha256": "b" * 64, "size_bytes": 500}
    w3 = {"name": "scipy-1.15.3.whl", "sha256": "c" * 64, "size_bytes": 2000}

    env_a = EnvironmentIdentity.create([w1, w2], python_requirement=">=3.10", offline=True)
    env_a_repeat = EnvironmentIdentity.create([w2, w1], python_requirement=">=3.10", offline=True)
    env_b = EnvironmentIdentity.create([w1, w2, w3], python_requirement=">=3.10", offline=True)
    assert env_a.environment_id == env_a_repeat.environment_id
    assert env_a.environment_id != env_b.environment_id

    # Verify ManagedEnvironmentProvider._verify does NOT import torch when plan=None
    captured_commands: list[tuple[str, ...]] = []

    class _SpyTransport:
        def run(self, command: Any, **_kwargs: Any) -> CommandResult:
            captured_commands.append(tuple(command))
            return CommandResult(0, "0.19.0 no-torch None False\n", "")

    profile = ClusterProfile.from_mapping("local-test", {"transport": "local", "workspace": "/tmp"})
    res = ManagedEnvironmentProvider._verify(
        profile,
        _SpyTransport(),  # type: ignore[arg-type]
        "python3",
        plan=None,
    )
    assert res.returncode == 0
    assert captured_commands
    verify_script = captured_commands[0][-1]
    assert "import torch" not in verify_script
    assert ",torch" not in verify_script


# ---------------------------------------------------------------------------
# Scenario E: Replica corruption detection, symlinks, relay refusal & transports
# ---------------------------------------------------------------------------
def test_acceptance_e_artifacts_corruption_and_endpoint_transports(tmp_path: Path) -> None:
    """Reject corrupt replicas, symbolic paths and unauthorized relays."""
    artifacts = ArtifactService(tmp_path / "registry")
    t_a = LocalEndpointTransport("cluster-a")
    t_b = LocalEndpointTransport("cluster-b")
    t_c = LocalEndpointTransport("cluster-c")
    transfers = TransferService(
        artifacts,
        transports={"cluster-a": t_a, "cluster-b": t_b, "cluster-c": t_c},
        direct_endpoints={("cluster-a", "cluster-b")},
    )

    ds_dir = tmp_path / "cluster-a" / "dataset-v1"
    ds_dir.mkdir(parents=True)
    (ds_dir / "samples.csv").write_text("good\n", encoding="utf-8")

    # Symlink rejection
    link_path = tmp_path / "cluster-a" / "link.csv"
    link_path.symlink_to(ds_dir / "samples.csv")
    with pytest.raises(ArtifactIntegrityError, match="Symbolic link"):
        artifacts.publish(link_path, kind=ArtifactKind.DATASET, owner="s1", endpoint="cluster-a")

    # Missing dependency rejection
    with pytest.raises(KeyError, match="dependency"):
        artifacts.publish(
            ds_dir,
            kind=ArtifactKind.DATASET,
            owner="s1",
            endpoint="cluster-a",
            dependencies=("missing:dep",),
        )

    artifacts.publish(
        ds_dir,
        kind=ArtifactKind.DATASET,
        owner="study-1",
        endpoint="cluster-a",
        artifact_id="ds:exp-v1",
        retention=RetentionPolicy.DURABLE,
    )

    # Unauthorized cross-endpoint route without relay must fail explicitly
    with pytest.raises(ValueError, match="relay fallback is disabled"):
        transfers.plan(
            "ds:exp-v1",
            destination_endpoint="cluster-c",
            destination_path=tmp_path / "cluster-c" / "dataset-v1",
            allow_relay=False,
        )

    # Authorized direct transfer to cluster-b
    dest_dir = tmp_path / "cluster-b" / "dataset-v1"
    plan = transfers.plan("ds:exp-v1", destination_endpoint="cluster-b", destination_path=dest_dir)
    assert plan.route == TransferRoute.DIRECT
    receipt = transfers.execute(plan)
    assert receipt.verified is True

    # Repeat transfer with intact bytes -> ALREADY_PRESENT & current_integrity_verified=True
    plan2 = transfers.plan("ds:exp-v1", destination_endpoint="cluster-b", destination_path=dest_dir)
    assert plan2.route == TransferRoute.ALREADY_PRESENT
    assert plan2.current_integrity_verified is True

    # CONFIRMED DEFECT REGRESSION: corrupt destination bytes -> MUST raise ArtifactIntegrityError!
    (dest_dir / "samples.csv").write_text("corrupt\n", encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="corrupt or modified"):
        transfers.plan("ds:exp-v1", destination_endpoint="cluster-b", destination_path=dest_dir)


# ---------------------------------------------------------------------------
# Scenario F & G: Multi-run Study, sibling failure isolation & composition
# ---------------------------------------------------------------------------
def test_acceptance_f_g_composition_and_sibling_isolation(tmp_path: Path) -> None:
    """Sequential composition + sibling failure survival."""
    project = tmp_path / "comp_project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "comp-project"\nversion = "0.1.0"\n'
        '[tool.lambdaforge]\nproject_id = "comp-project"\n',
        encoding="utf-8",
    )
    counter_file = tmp_path / "stage1_calls.txt"
    (project / "pipeline.py").write_text(
        f"""
from pathlib import Path
from lambdaforge import Work

class PrepareWork(Work):
    def run(self, scale: float = 2.0) -> dict:
        p = Path({str(counter_file)!r})
        prev = int(p.read_text()) if p.exists() else 0
        p.write_text(str(prev + 1))
        self.outputs.value("scale_factor", scale * 10.0)
        return {{"scale_factor": scale * 10.0}}

class EvaluateWork(Work):
    def run(self, x: int = 1) -> dict:
        if x < 0:
            raise ValueError("Intentional sibling failure")
        self.metrics.log("score", float(x * 2), step=1)
        return {{"score": float(x * 2)}}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    (project / "seq.yaml").write_text(
        """
name: composed-study
steps:
  - name: prepare
    run: pipeline.PrepareWork
    with:
      scale: 3.0
  - name: evaluate
    run: pipeline.EvaluateWork
    search:
      strategy: exhaustive
      x: {values: [-1, 2, 4]}
""".strip()
        + "\n",
        encoding="utf-8",
    )

    sys.path.insert(0, str(project))
    try:
        config = WorkConfig.from_yaml(project / "seq.yaml")
        runner = WorkRunner(execution_root=tmp_path / "exec_root")
        result = runner.run(config)
        eval_runs = [r for r in result.runs if r.name == "evaluate"]
        assert any(r.status == "failed" for r in eval_runs)
        assert len([r for r in eval_runs if r.status == "succeeded"]) == 2
        assert counter_file.read_text() == "1"
    finally:
        sys.path.remove(str(project))


# ---------------------------------------------------------------------------
# Scenario H: Local visible GPU indices, strict CUDA grant checks & cancellation
# ---------------------------------------------------------------------------
def test_acceptance_h_resource_grant_local_indices_and_negative_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA_VISIBLE_DEVICES='2' maps to local index (0,); rejects explicit cuda with 0 GPUs."""
    if not _ensure_sibling_libs():
        pytest.skip("Sibling LambdaTrain repository not present.")

    from lambdaforge.integrations.lambdatrain import ForgeCancellationBridge, build_resource_grant

    # Single physical GPU token "2" -> process-local visible index MUST be (0,)!
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    grant = build_resource_grant(
        WorkResources(
            cpu=4, memory=1024 * 1024 * 512, gpu=1, gpu_memory=0, time=None, storage=0, processes=1
        ),
        accelerator="auto",
    )
    assert grant.visible_devices == (0,)
    assert grant.max_cpu_threads == 4

    # Opaque UUID / MIG tokens -> local indices (0, 1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1111,MIG-2222")
    uuid_grant = build_resource_grant(
        WorkResources(cpu=2, memory=0, gpu=2, gpu_memory=0, time=None, storage=0, processes=1),
        accelerator="cuda",
    )
    assert uuid_grant.visible_devices == (0, 1)

    # Requesting more GPUs than granted MUST fail
    with pytest.raises(ValueError, match="exceeds effective grant"):
        build_resource_grant(
            WorkResources(cpu=2, memory=0, gpu=3, gpu_memory=0, time=None, storage=0, processes=1),
            accelerator="cuda",
        )

    # Explicit accelerator="cuda" with WorkResources(gpu=0) MUST fail!
    with pytest.raises(ValueError, match="0 GPUs"):
        build_resource_grant(
            WorkResources(cpu=2, memory=0, gpu=0, gpu_memory=0, time=None, storage=0, processes=1),
            accelerator="cuda",
        )

    # Empty CUDA_VISIBLE_DEVICES with auto -> cpu; with explicit cuda -> error
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    cpu_grant = build_resource_grant(accelerator="auto")
    assert cpu_grant.accelerator == "cpu"
    assert cpu_grant.visible_devices is None
    with pytest.raises(ValueError, match="0 visible GPUs"):
        build_resource_grant(accelerator="cuda")

    class _FakeWork:
        stop_requested = True

    bridge = ForgeCancellationBridge(_FakeWork())  # type: ignore[arg-type]
    assert bridge.sync() is True
    assert bridge.token.is_cancelled is True


# ---------------------------------------------------------------------------
# Scenario I: Project isolation, HTTP auth/scopes, durable ops & bounded queries
# ---------------------------------------------------------------------------
def test_acceptance_i_project_isolation_security_and_durable_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify strict multi-project isolation, 401/403 HTTP auth, path containment & durable ops."""
    unrelated_cwd = tmp_path / "unrelated_cwd"
    unrelated_cwd.mkdir()
    monkeypatch.chdir(unrelated_cwd)

    proj_a = tmp_path / "project_a"
    proj_b = tmp_path / "project_b"
    for p, pid in ((proj_a, "project-a"), (proj_b, "project-b")):
        p.mkdir()
        (p / "pyproject.toml").write_text(
            f'[project]\nname = "{pid}"\nversion = "0.1.0"\n'
            f'[tool.lambdaforge]\nproject_id = "{pid}"\n',
            encoding="utf-8",
        )

    (proj_a / "demo_work.py").write_text(
        """
from lambdaforge import Work

class SimpleCalcWork(Work):
    def run(self, alpha: float = 1.0) -> dict:
        self.metrics.log("objective", alpha * 2.0, step=1)
        return {"objective": alpha * 2.0}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    (proj_a / "calc.yaml").write_text(
        "name: simple-calc\nrun: demo_work.SimpleCalcWork\nwith:\n  alpha: 2.5\n",
        encoding="utf-8",
    )

    # 1. Concurrent project isolation without os.chdir
    api_a = LambdaForgeAPI(project_root=proj_a)
    api_b = LambdaForgeAPI(project_root=proj_b)
    assert api_a.results.root == proj_a / ".lambdaforge" / "runs"
    assert api_b.results.root == proj_b / ".lambdaforge" / "runs"
    assert api_a.dataset_registry.path == proj_a / ".lambdaforge" / "datasets.json"
    assert api_b.dataset_registry.path == proj_b / ".lambdaforge" / "datasets.json"
    assert api_a.artifacts.root != api_b.artifacts.root

    # Cross-project path escape MUST be rejected
    with pytest.raises(AuthorizationError):
        api_b.validate_work_config(proj_a / "calc.yaml")

    # select_project must rebuild ALL project-scoped services
    api_b.select_project(proj_a)
    assert api_b.results.root == proj_a / ".lambdaforge" / "runs"
    assert api_b.dataset_registry.path == proj_a / ".lambdaforge" / "datasets.json"
    assert api_b.artifacts.root == proj_a / ".lambdaforge" / "artifacts"

    # Non-loopback bind without explicit flag MUST be rejected
    with pytest.raises(ValueError, match="non-loopback"):
        LambdaForgeHTTPServer(api_a, host="0.0.0.0", port=0)

    # Synthetic study inside proj_a (contained within project root)
    synth_study = proj_a / "large_study"
    synth_study.mkdir()
    runs_index = [
        {
            "run_id": f"run-{i:04d}",
            "trial": i,
            "status": "completed" if i % 5 != 0 else "failed",
            "metrics": {"score": round(i / 250.0, 4)},
        }
        for i in range(250)
    ]
    (synth_study / "runs_index.json").write_text(json.dumps(runs_index), encoding="utf-8")

    # 2. HTTP authentication & READ/PLAN/OPERATE capability scopes
    policy = APITokenPolicy(
        {
            "read-token-12345": {"READ"},
            "plan-token-12345": {"READ", "PLAN"},
            "oper-token-12345": {"READ", "PLAN", "OPERATE"},
        }
    )
    with LambdaForgeHTTPServer(api_a, host="127.0.0.1", port=0, token_policy=policy) as server:
        unauth = LambdaForgeHTTPClient(server.base_url)
        reader = LambdaForgeHTTPClient(server.base_url, token="read-token-12345")
        planner = LambdaForgeHTTPClient(server.base_url, token="plan-token-12345")
        operator = LambdaForgeHTTPClient(server.base_url, token="oper-token-12345")

        # Unauthenticated -> 401
        with pytest.raises(ForgeAPIError) as exc_401:
            unauth.capabilities()
        assert exc_401.value.status_code == 401

        # READ token can read capabilities & bounded queries, but CANNOT select_project or execute
        assert reader.capabilities()["features"]["http_auth"] is True
        with pytest.raises(ForgeAPIError) as exc_403_select:
            reader.select_project(str(proj_b))
        assert exc_403_select.value.status_code == 403
        with pytest.raises(ForgeAPIError) as exc_403_exec:
            reader.execute_local_work(str(proj_a / "calc.yaml"))
        assert exc_403_exec.value.status_code == 403

        # PLAN token CANNOT validate consumer Python code (requires OPERATE) or submit
        sys.path.insert(0, str(proj_a))
        try:
            with pytest.raises(ForgeAPIError) as exc_403_val:
                planner.validate_work_config(str(proj_a / "calc.yaml"))
            assert exc_403_val.value.status_code == 403
            assert operator.validate_work_config(str(proj_a / "calc.yaml"))["valid"] is True
            with pytest.raises(ForgeAPIError) as exc_403_plan:
                planner.submit_local_work(str(proj_a / "calc.yaml"))
            assert exc_403_plan.value.status_code == 403

            # OPERATE token submits durable async operation & polls until succeeded
            submitted = operator.submit_local_work(str(proj_a / "calc.yaml"))
            op_id = submitted["operation_id"]
            deadline = time.monotonic() + 15.0
            final = submitted
            while time.monotonic() < deadline:
                final = reader.get_operation(op_id)
                if final["state"] in {"succeeded", "failed"}:
                    break
                time.sleep(0.1)
            assert final["state"] == "succeeded"
        finally:
            sys.path.remove(str(proj_a))

        # Bounded query + ETag unchanged response
        page1 = reader.query_study_runs(
            str(synth_study),
            status="completed",
            metric="score",
            min_metric=0.5,
            sort_by="score",
            descending=True,
            offset=0,
            limit=10,
            fields=("run_id", "status", "metrics"),
        )
        assert len(page1["items"]) == 10
        assert page1["unchanged"] is False
        cached = reader.query_study_runs(
            str(synth_study),
            status="completed",
            metric="score",
            min_metric=0.5,
            sort_by="score",
            descending=True,
            offset=0,
            limit=10,
            fields=("run_id", "status", "metrics"),
            if_none_match=page1["fingerprint"],
        )
        assert cached["unchanged"] is True
        assert cached["items"] == []

        # Verify conflict error envelope on duplicate ID with different content
        f1 = proj_a / "a.txt"
        f2 = proj_a / "b.txt"
        f1.write_text("one", encoding="utf-8")
        f2.write_text("two", encoding="utf-8")
        api_a.publish_artifact(f1, artifact_id="fixed-id")
        with pytest.raises(ConflictError):
            api_a.publish_artifact(f2, artifact_id="fixed-id")
        query = StudyQuery(status="failed", limit=5)
        assert api_a.query_study_runs(str(synth_study), query).total == 50
