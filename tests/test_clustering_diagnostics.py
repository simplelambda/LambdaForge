from __future__ import annotations

import numpy as np
import pytest

from lambdaforge.clustering import cluster_medoids, neighborhood_agreement


def test_cluster_medoids_are_actual_members_and_noise_is_explicit():
    pytest.importorskip("scipy")
    values = np.array([[0.0], [2.0], [6.0], [9.0], [11.0]])
    ids, labels = ["b", "a", "c", "e", "d"], [0, 0, -1, 1, 1]
    distances = np.abs(values - values.T)
    for matrix, metric in ((values, "euclidean"), (distances, "precomputed")):
        assert cluster_medoids(matrix, labels, ids, distance=metric, max_block_bytes=16) == {
            0: "a",
            1: "d",
        }
    with pytest.raises(ValueError, match="cannot fit"):
        cluster_medoids(values, labels, ids, max_block_bytes=8)


def test_neighborhood_comparison_aligns_ids_and_reports_tied_support():
    pytest.importorskip("scipy")
    first = {"a": [0.0], "b": [1.0], "c": [3.0], "d": [7.0], "left-only": [100.0]}
    second = {"d": [70.0, 0.0], "c": [30.0, 0.0], "b": [10.0, 0.0], "a": [0.0, 0.0]}
    report = neighborhood_agreement(first, second, neighbors=1)
    assert report.common_members == report.support == 4 and report.shared_fraction == 1
    tied = dict.fromkeys("abcd", [1.0])
    report = neighborhood_agreement(first, tied, neighbors=1)
    assert report.support == 0 and report.shared_fraction is None
    assert neighborhood_agreement(first, second, neighbors=3).shared_fraction == 1
