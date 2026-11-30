"""Synthetic epoch boundaries and iterative JTT transitions use native Work checkpoints."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest
import torch

from lambdaforge.training import TorchCheckpoint
from lambdaforge.training.orchestration import iterative_jtt
from lambdaforge.work.checkpoints import CheckpointCollection


def test_cpu_epoch_resume_is_identical_and_best_is_independent(tmp_path):
    def loop(root, until, *, reset_seed):
        random.seed(reset_seed)
        np.random.seed(reset_seed)
        torch.manual_seed(reset_seed)
        model = torch.nn.Sequential(
            torch.nn.Linear(1, 3), torch.nn.Dropout(0.3), torch.nn.Linear(3, 1)
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.7)
        amp = torch.amp.GradScaler("cpu", init_scale=32, growth_interval=2)
        sampler = torch.Generator().manual_seed(reset_seed)
        state = TorchCheckpoint(CheckpointCollection(root))
        components = dict(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            amp=amp,
            generators={"shuffle": sampler},
        )
        recovered = state.restore_latest(**components)
        epochs = [] if recovered is None else list(recovered.application["epochs"])
        trace = [] if recovered is None else list(recovered.application["trace"])
        start = 0 if recovered is None else recovered.completed_epochs
        for epoch in range(start, until):
            epochs.append(epoch)
            optimizer.zero_grad()
            x = torch.randperm(12, generator=sampler).float().reshape(-1, 1) / 12
            y = x * (random.random() + np.random.rand())
            loss = (model(x) - y).square().mean()
            amp.scale(loss).backward()
            amp.step(optimizer)
            amp.update()
            scheduler.step()
            trace.append(loss.item())
            if epoch == 0:
                state.save_best(epoch + 1, model=model)
            state.save_latest(
                epoch + 1, **components, application={"epochs": epochs, "trace": trace}
            )
        values = [p.detach().clone() for p in model.parameters()]
        before = torch.get_rng_state().clone()
        assert state.restore_best(model=model) == 1
        assert torch.equal(before, torch.get_rng_state())
        if until > 1:
            assert any(
                not torch.equal(first, after)
                for first, after in zip(values, model.parameters(), strict=True)
            )
        return values, trace, epochs, state

    continuous = loop(tmp_path / "control", 5, reset_seed=7)
    loop(tmp_path / "resume", 2, reset_seed=7)
    resumed = loop(tmp_path / "resume", 5, reset_seed=666)
    assert continuous[1] == resumed[1] and resumed[2] == list(range(5))
    assert all(torch.equal(a, b) for a, b in zip(continuous[0], resumed[0], strict=True))
    collection = resumed[3].checkpoints
    ref = collection.head_reference("torch-training/latest")
    collection.path(ref["key"]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="missing or altered"):
        resumed[3].restore_latest(model=torch.nn.Linear(1, 1), optimizer=object())


def test_failed_head_commit_keeps_previous_epoch_and_rejects_arbitrary_state(tmp_path, monkeypatch):
    checkpoints = CheckpointCollection(tmp_path)
    state = TorchCheckpoint(checkpoints)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    state.save_latest(1, model=model, optimizer=optimizer)
    with pytest.raises(TypeError, match="Unsupported"):
        state.save_latest(2, model=model, optimizer=optimizer, application=object())

    def interrupted(*args, **kwargs):
        raise InterruptedError("payload written, head not published")

    with monkeypatch.context() as scoped:
        scoped.setattr(checkpoints, "commit_head", interrupted)
        with pytest.raises(InterruptedError):
            state.save_latest(2, model=model, optimizer=optimizer)
    recovered = state.restore_latest(model=model, optimizer=optimizer)
    assert recovered is not None and recovered.completed_epochs == 1
    state.save_latest(2, model=model, optimizer=optimizer)


@pytest.mark.parametrize(
    "start_from,starts",
    [
        ("initial", [0, 0, 0]),
        ("best", [0, 1, 2]),
    ],
)
def test_iterative_rounds_rescan_and_retain_accepted_model(tmp_path, start_from, starts):
    checkpoints = CheckpointCollection(tmp_path)
    checkpoints.save_json("initial.json", 0)
    seen, scans, weights = [], [], []

    def fit(context):
        seen.append(json.loads(context.source.path.read_text()))
        weights.append(dict(context.weights))
        checkpoints.save_json(context.checkpoint_key, context.number)

    def scan(model, ids):
        round_number = json.loads(model.path.read_text())
        scans.append((round_number, ids))
        return {"a": round_number == 1, "b": round_number == 2, "c": None}

    args = dict(
        protocol_id="synthetic/validation-v1",
        initial_checkpoint="initial.json",
        fit=fit,
        scan=scan,
        evaluate=lambda model: {1: 0.2, 2: 0.4, 3: 0.39}[json.loads(model.path.read_text())],
        max_rounds=4,
        start_from=start_from,
        minimum_improvement=0.05,
    )
    result = iterative_jtt(checkpoints, ("c", "a", "b"), **args)
    assert seen == starts
    assert scans == [(1, ("a", "b", "c")), (2, ("a", "b", "c"))]
    assert weights == [
        {"a": 1.0, "b": 1.0, "c": 1.0},
        {"a": 1.5, "b": 0.5, "c": 1.0},
        {"a": 0.5, "b": 1.5, "c": 1.0},
    ]
    assert result.stop_reason == "rejected" and result.score == 0.4
    assert result.history[2]["accepted"] is False
    assert json.loads(result.checkpoint.path.read_text()) == 2
    assert iterative_jtt(CheckpointCollection(tmp_path), ("a", "b", "c"), **args) == result
    assert seen == starts


def test_resume_jtt_after_candidate_saved_without_retraining(tmp_path):
    checkpoints = CheckpointCollection(tmp_path)
    checkpoints.save_json("initial.json", 0)
    fits, evaluations = [], []

    def fit(context):
        fits.append(context.number)
        checkpoints.save_json(context.checkpoint_key, context.number)

    def evaluate(candidate):
        number = json.loads(candidate.path.read_text())
        evaluations.append(number)
        if evaluations == [1, 2]:
            raise InterruptedError
        return -number

    args = dict(
        protocol_id="fixture",
        initial_checkpoint="initial.json",
        fit=fit,
        scan=lambda _, ids: {key: key == "a" for key in ids},
        evaluate=evaluate,
        max_rounds=2,
        mode="min",
        start_from="best",
    )
    with pytest.raises(InterruptedError):
        iterative_jtt(checkpoints, ("a", "b"), **args)
    result = iterative_jtt(CheckpointCollection(tmp_path), ("a", "b"), **args)
    assert fits == [1, 2] and evaluations == [1, 2, 2]
    assert result.stop_reason == "max_rounds" and result.score == -2
    with pytest.raises(ValueError, match="differs from its plan"):
        iterative_jtt(checkpoints, ("a", "outsider"), **args)


@pytest.mark.parametrize("observation", [None, False, True])
def test_uniform_population_does_not_schedule_next_round(tmp_path, observation):
    checkpoints = CheckpointCollection(tmp_path)
    checkpoints.save_json("initial.json", 0)

    def fit(context):
        assert context.number == 1
        checkpoints.save_json(context.checkpoint_key, context.number)

    result = iterative_jtt(
        checkpoints,
        ("a", "b"),
        protocol_id="initial-fit",
        initial_checkpoint="initial.json",
        fit=fit,
        scan=lambda _, ids: dict.fromkeys(ids, observation),
        evaluate=lambda _: 0.0,
        max_rounds=5,
    )
    assert result.stop_reason == "uniform_weights" and len(result.history) == 1


def test_example_exercises_all_four_apis_inside_native_work(tmp_path):
    from pathlib import Path

    from lambdaforge.work import WorkConfig, WorkRunner

    root = Path(__file__).resolve().parents[1]
    config = WorkConfig.from_yaml(root / "examples/reusable-training.yaml")
    execution = WorkRunner(execution_root=tmp_path).run(config)
    assert execution.status == "succeeded", execution.runs[0].failure
    run = execution.runs[0]
    assert run.primary_result["completed_epochs"] == 3
    assert {artifact.name for artifact in run.artifacts} == {
        "jtt-history",
        "group-report",
        "merge-tree",
    }
