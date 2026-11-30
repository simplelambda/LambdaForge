"""Disposable contracts for stable split, exact OOF, masking and JTT."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from lambdaforge.data.index import DatasetIndex, DatasetMember
from lambdaforge.evaluation import FoldPlan, cross_validate, multilabel_metrics, plan_folds
from lambdaforge.nn.losses import BinaryCrossEntropyWithLogitsLoss, MeanSquaredErrorLoss
from lambdaforge.training.orchestration import just_train_twice, multilabel_errors


def test_transitive_groups_and_frozen_dataset_index(tmp_path):
    ids = list("abcdefgh")
    plan = plan_folds(
        ids, n_splits=3, seed=14, groups={"a": "one", "b": "one"}, must_link=[("c", "b")]
    )
    other = plan_folds(
        reversed(ids), n_splits=3, seed=14, groups={"b": "one", "a": "one"}, must_link=[("b", "c")]
    )
    assert plan.identity == other.identity
    assert plan.assignment["a"] == plan.assignment["b"] == plan.assignment["c"]
    rows = [DatasetMember(key, {"split": "development"}, {"map": [0.5, 0.9]}) for key in ids]
    index = DatasetIndex.write(tmp_path / "index.jsonl", plan.annotate(rows))
    restored = FoldPlan.from_members(index, group_key="cv_group")
    assert restored.assignment == plan.assignment
    assert restored.groups == plan.groups
    numeric_strings = [
        DatasetMember(key, {"fold": str(plan.assignment[key]), "leakage_group": plan.groups[key]})
        for key in ids
    ]
    assert FoldPlan.from_members(numeric_strings, group_key="leakage_group").assignment == (
        plan.assignment
    )
    assert next(iter(index)).targets == {"map": [0.5, 0.9]}
    path = tmp_path / "cv.json"
    path.write_text(json.dumps(plan.to_dict()), encoding="utf-8")
    assert FoldPlan.read(path, expected_members=ids).identity == plan.identity
    with pytest.raises(ValueError, match="current dataset"):
        FoldPlan.read(path, expected_members=ids[:-1])
    invalid = plan.to_dict()
    invalid["provenance"]["seed"] = 20
    with pytest.raises(ValueError, match="identity differs"):
        FoldPlan.from_dict(invalid)
    with pytest.raises(ValueError, match="spans evaluation folds"):
        FoldPlan({"a": 0, "b": 1}, {"a": "x", "b": "x"}, 2, {})
    with pytest.raises(ValueError, match="Conflicting"):
        plan.annotate([DatasetMember(key, {"fold": 100}) for key in ids])


def test_exact_sparse_multilabel_strata_and_unavoidable_missing_class():
    pytest.importorskip("scipy")
    ids = tuple(str(index) for index in range(12))
    groups = {key: str(int(key) // 2) for key in ids}
    labels = {
        key: {
            "multi_a": int(key) % 2,
            "multi_b": None if int(key) > 7 else int(int(key) >= 6),
            "category": "class-" + str(int(key) % 2),
        }
        for key in ids
    }
    plan = plan_folds(ids, n_splits=3, groups=groups, strata=labels, size_slack=0)
    assert plan.provenance["minimum_missing_class_folds"] == 2
    for fold in range(3):
        split = plan.fold(fold)
        assert len(split.evaluation) == 4
        assert not {groups[key] for key in split.train} & {groups[key] for key in split.evaluation}
        assert all(
            row["evaluation"] > 0
            for row in plan.provenance["support"][fold]
            if row["channel"] == "multi_a"
        )
    with pytest.raises(ValueError, match="coverage"):
        plan_folds(ids, n_splits=3, groups=groups, strata=labels, require_coverage=True)
    with pytest.raises(ValueError, match="bin continuous"):
        plan_folds(ids, n_splits=3, strata={key: {"x": 0.1} for key in ids})


def test_cross_validation_keeps_inner_training_isolated_and_exact_oof():
    ids = tuple(str(i) for i in range(12))
    plan = plan_folds(ids, groups={key: str(int(key) // 2) for key in ids}, n_splits=3)
    calls = []

    def fit(context):
        calls.append(context)
        assert tuple(sorted(context.inner.assignment)) == context.training_members
        for i in range(context.inner.n_splits):
            inner = context.inner.fold(i)
            assert not set(inner.train) & set(inner.evaluation)
            assert set(inner.train) | set(inner.evaluation) == set(context.training_members)
        return context.training_members

    def predict(model, members):
        assert not set(model) & set(members)
        return {member: float(member) for member in members}

    def score(rows):
        return {"sum": sum(rows.values()), "undefined": None}

    output = cross_validate(plan, fit=fit, predict=predict, score=score, inner_splits=2)
    assert output.complete and set(output.predictions) == set(ids)
    assert output.pooled_metrics == {"sum": 66.0, "undefined": None}
    assert output.fold_summary["sum"]["support"] == 3
    assert output.fold_summary["undefined"] == {"mean": None, "sample_sd": None, "support": 0}
    frozen = {item.fold: item.inner for item in output.fit_contexts}
    reused = cross_validate(plan, fit=fit, predict=predict, score=score, inner_plans=frozen)
    assert reused.fit_contexts == output.fit_contexts
    bad = {**frozen, 0: plan}
    with pytest.raises(ValueError, match="outer training"):
        cross_validate(plan, fit=fit, predict=predict, inner_plans=bad)
    split_groups = {
        **frozen,
        0: plan_folds(plan.fold(0).train, n_splits=len(plan.fold(0).train)),
    }
    with pytest.raises(ValueError, match="splits an outer leakage group"):
        cross_validate(plan, fit=fit, predict=predict, inner_plans=split_groups)
    partial = cross_validate(plan, fit=fit, predict=predict, score=score, inner_splits=2, folds=[0])
    assert not partial.complete and partial.pooled_metrics is None
    assert calls[0].seed == calls[-1].seed
    with pytest.raises(ValueError, match="exact evaluation IDs"):
        cross_validate(plan, fit=fit, predict=lambda _, ids: {"unknown": 1}, inner_splits=2)


def test_masked_multilabel_agrees_with_reference_and_reports_support():
    sk = pytest.importorskip("sklearn.metrics")
    probabilities = [[0.8, 0.6, np.nan], [0.6, 0.5, 0.9], [0.6, 0.1, 0.8], [0.1, 0.2, 0.5]]
    targets = [[1, 1, np.nan], [0, 1, 1], [1, 0, 1], [0, 0, 1]]
    mask = np.isfinite(targets)
    result = multilabel_metrics(
        probabilities, targets, labels=["a", "b", "c"], mask=mask, threshold=[0.5, 0.5, 0.5]
    )
    result_a = result["labels"]["a"]
    assert result_a["auroc"] == pytest.approx(sk.roc_auc_score([1, 0, 1, 0], [0.8, 0.6, 0.6, 0.1]))
    assert result_a["average_precision"] == pytest.approx(
        sk.average_precision_score([1, 0, 1, 0], [0.8, 0.6, 0.6, 0.1])
    )
    assert result["labels"]["c"]["auroc"] is None
    assert result["macro"]["auroc"]["labels"] == 2
    assert result["observations"] == 11 and result["fully_observed_samples"] == 3
    assert result["exact_match_ratio"] == pytest.approx(2 / 3)
    assert multilabel_errors(probabilities, targets, mask=mask) == (False, True, False, False)
    assert multilabel_errors([[np.nan]], [[np.nan]], mask=[[False]]) == (None,)


def test_masked_dense_objectives_have_zero_gradient_for_absent_labels():
    logits = torch.tensor([[0.0, float("nan")], [0.0, 0.0]], requires_grad=True)
    target = torch.tensor([[1.0, -999.0], [0.0, 1.0]])
    batch = {
        "target": target,
        "known": torch.tensor([[True, False], [True, True]]),
        "weights": torch.tensor([2.0, 0.5]),
    }
    loss = BinaryCrossEntropyWithLogitsLoss(mask_key="known", sample_weight_key="weights")
    answer = loss({"logits": logits}, batch)
    assert answer.item() == pytest.approx(float(np.log(2)))
    answer.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[0, 1] == 0
    mse = MeanSquaredErrorLoss(mask_key="known", sample_weight_key="weights", empty="zero")
    assert mse({"prediction": logits}, batch).item() == pytest.approx(2.5 / 3)
    batch["known"] = torch.zeros_like(batch["known"])
    with pytest.raises(ValueError, match="no observed"):
        loss({"logits": logits}, batch)
    assert mse({"prediction": logits}, batch).item() == 0


def test_jtt_inside_cv_uses_only_train_and_fixed_population_weights():
    plan = plan_folds("abcdefgh", n_splits=2)
    initial = object()
    calls = []

    def fit(context):
        def phase(weights):
            calls.append((context.training_members, dict(weights)))
            return (initial, object())

        def scan(model, ids):
            assert model[0] is initial and set(ids) == set(context.training_members)
            return {member: index == 0 if index < 3 else None for index, member in enumerate(ids)}

        result = just_train_twice(context.training_members, fit=phase, scan=scan, error_weight=4)
        assert result.second_fit and len(result.error_members) == 1
        return result.model

    result = cross_validate(plan, fit=fit, predict=lambda model, ids: dict.fromkeys(ids, 1))
    assert result.complete
    for ids, final in calls[1::2]:
        assert set(ids) == final.keys()
        assert final[ids[0]] / final[ids[1]] == 4
        assert sum(final[key] for key in ids[:3]) / 3 == pytest.approx(1)
        assert final[ids[3]] == 1
    with pytest.raises(ValueError, match="exact TRAIN ID"):
        just_train_twice(
            ["a"], fit=lambda _: object(), scan=lambda *_: {"outer": True}, error_weight=3
        )


def test_cv_example_runs_through_native_work(tmp_path):
    from pathlib import Path

    from lambdaforge.work import WorkConfig, WorkRunner

    pytest.importorskip("scipy")
    root = Path(__file__).resolve().parents[1]
    config = WorkConfig.from_yaml(root / "examples/cross-validation.yaml")
    execution = WorkRunner(execution_root=tmp_path / "results").run(config)
    assert execution.status == "succeeded"
    run = execution.runs[0]
    artifacts = {artifact.name: run.run_dir / artifact.path for artifact in run.artifacts}
    plan = FoldPlan.read(artifacts["fold-plan"])
    predictions = json.loads(artifacts["out-of-fold"].read_text())
    assert len(predictions) == 12 and plan.assignment.keys() == predictions.keys()
    assert run.primary_result["macro_average_precision"] is not None
