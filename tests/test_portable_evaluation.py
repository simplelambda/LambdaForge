"""Group membership diagnostics and portable tree queries use supplied evidence only."""

import json

import numpy as np
import pytest

from lambdaforge.evaluation import GroupAssignment, group_diagnostics, multilabel_metrics
from lambdaforge.topology import MergeTree, SuperlevelMergeTree


def test_group_reports_keep_noise_weak_missing_and_class_support():
    ids = ["empty-labels", "b", "a", "noise", "weak", "missing"]
    predictions = [[0.7], [0.4], [0.8], [0.2], [np.nan], [0.7]]
    labels = [[np.nan], [0], [1], [0], [1], [1]]
    observed = [[False], [True], [True], [True], [True], [True]]
    assignments = {
        "a": GroupAssignment("assigned", "treatment"),
        "b": GroupAssignment("assigned", "treatment"),
        "empty-labels": GroupAssignment("assigned", "unlabeled"),
        "noise": GroupAssignment("noise"),
        "weak": GroupAssignment("weak", "treatment", 0.1),
    }
    result = group_diagnostics(
        ids,
        predictions,
        labels,
        mask=observed,
        assignments=assignments,
        score=lambda p, y, mask: multilabel_metrics(p, y, labels=["target"], mask=mask),
        expected_groups=["absent"],
    )
    assert result["assignment_counts"] == {"assigned": 3, "noise": 1, "weak": 1, "missing": 1}
    assert result["groups"]["treatment"]["metrics"]["labels"]["target"]["auroc"] == 1
    assert result["groups"]["absent"]["metrics"] is None
    assert result["groups"]["unlabeled"]["predictions"]["median"] == 0.7
    assert result["groups"]["unlabeled"]["metrics"] is None
    assert result["excluded"]["weak"]["missing_predictions_on_labeled_entries"] == 1
    assert result["assignments"]["weak"]["group"] == "treatment"
    assert result["excluded"]["noise"]["metrics"]["labels"]["target"]["auroc"] is None
    assert result["population"]["paired_observations"] == 4
    with pytest.raises(ValueError, match="unknown IDs"):
        group_diagnostics(
            ids,
            predictions,
            labels,
            assignments={
                **assignments,
                "other": GroupAssignment("missing"),
            },
        )


def test_roundtrip_retains_portable_vertex_order_and_plateau_ties(tmp_path, monkeypatch):
    field = np.array([6.0, 4.0, 6.0, 4.0, 6.0, 6.0, 1.0, 5.0, 5.0])
    weights = np.array([1.0, 2.0, 1.0, 0.0, 3.0, 1.0, 4.0, 0.5, 1.0])
    edges = np.array([[0, 1], [2, 1], [1, 3], [3, 6], [4, 5], [7, 8]])
    original = SuperlevelMergeTree().fit(field, edges, weights)
    path = tmp_path / "tree.json"
    original.save(path)
    monkeypatch.setattr(SuperlevelMergeTree, "fit", lambda *_: pytest.fail("must not refit"))
    restored = MergeTree.load(path)
    assert original.branches == restored.branches and original.events == restored.events
    assert original.roots == restored.roots and len(restored.roots) == 3
    assert restored.values.tolist() == field.tolist()
    assert restored.vertex_weights.tolist() == weights.tolist()
    for level in [7.0, 6.0, 5.0, 4.0, 1.0, 0.0]:
        assert [x.tolist() for x in original.components_at(level)] == [
            x.tolist() for x in restored.components_at(level)
        ]
    for branch in original.branches:
        assert np.array_equal(original.mass_curve(branch.id), restored.mass_curve(branch.id))
    corrupt = json.loads(path.read_text())
    corrupt["events"][-1]["children"] = [len(corrupt["events"]) - 1]
    with pytest.raises(ValueError, match="index outside"):
        MergeTree.from_dict(corrupt)
