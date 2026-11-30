"""Representatives and agreement of resolved neighborhoods, independent of the model."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from lambdaforge.clustering._types import ArrayInput
from lambdaforge.clustering.backend import clustering_array


def cluster_medoids(
    features: ArrayInput,
    labels: ArrayLike,
    identifiers: Sequence[str],
    *,
    distance: str = "euclidean",
    noise_label: int | None = -1,
    max_block_bytes: int = 8 * 1024**2,
    max_pairwise_bytes: int | None = 512 * 1024**2,
) -> dict[int, str]:
    """Pick actual members minimizing total within-cluster distance, breaking ties by ID.

    Supports Euclidean vectors, or a validated precomputed dissimilarity (including FGW).
    Computation is exact and quadratic within each cluster; temporary distance blocks are bounded.
    """
    ids = tuple(identifiers)
    assignments = np.asarray(labels)
    if (
        assignments.shape != (len(ids),)
        or assignments.dtype.kind not in "iu"
        or any(not isinstance(key, str) or not key.strip() for key in ids)
        or len(ids) != len(set(ids))
        or distance not in {"euclidean", "precomputed"}
        or type(max_block_bytes) is not int
        or max_block_bytes < 8
    ):
        raise ValueError(
            "Medoids need aligned integer labels, unique IDs and a valid block budget."
        )
    values = clustering_array(features, distance, max_pairwise_bytes)
    if values.shape[0] != len(ids):
        raise ValueError("Medoid features must align with the member IDs.")
    if distance == "euclidean":
        try:
            from scipy.spatial.distance import cdist
        except ImportError as error:
            raise ImportError("Euclidean medoids require lambdaforge[clustering].") from error
    result = {}
    for label in np.unique(assignments):
        if label == noise_label:
            continue
        positions = np.flatnonzero(assignments == label)
        if positions.size * 8 > max_block_bytes:
            raise ValueError("The medoid block budget cannot fit one distance row.")
        block = max_block_bytes // (positions.size * 8)
        vectors = values[positions] if distance == "euclidean" else None
        best = (math.inf, "")
        for start in range(0, len(positions), block):
            selected = positions[start : start + block]
            if vectors is None:
                distances = values[np.ix_(selected, positions)]
            else:
                distances = cdist(vectors[start : start + block], vectors)
            for value, idx in zip(distances.sum(axis=1), selected, strict=True):
                best = min(best, (float(value), ids[idx]))
        if not math.isfinite(best[0]):
            raise ValueError("Medoid distances overflowed; rescale the features.")
        result[int(label)] = best[1]
    return result


@dataclass(frozen=True, slots=True)
class NeighborhoodAgreement:
    common_members: int
    neighbors: int
    support: int
    shared_fraction: float | None


def neighborhood_agreement(
    first: Mapping[str, ArrayLike],
    second: Mapping[str, ArrayLike],
    *,
    neighbors: int = 5,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> NeighborhoodAgreement:
    """Compare Euclidean k-neighbor sets on common IDs; skip unresolved boundary ties."""
    if (
        type(neighbors) is not int
        or neighbors < 1
        or not all(math.isfinite(value) and value >= 0 for value in (rtol, atol))
    ):
        raise ValueError("Provide positive neighbors and finite, nonnegative tie tolerances.")
    try:
        from scipy.spatial import cKDTree
    except ImportError as error:
        raise ImportError("Neighborhood comparison requires lambdaforge[clustering].") from error
    common = sorted(first.keys() & second.keys())
    if len(common) <= neighbors:
        return NeighborhoodAgreement(len(common), neighbors, 0, None)

    def sets(view: Mapping[str, ArrayLike]) -> list[set[int]]:
        values = clustering_array(np.asarray([view[key] for key in common]), "euclidean", None)
        queried = min(neighbors + 2, len(common))
        distance, indices = cKDTree(values).query(values, k=queried)
        results = []
        for i, (scores, peers) in enumerate(zip(distance, indices, strict=True)):
            other = peers != i
            scores, peers = scores[other], peers[other]
            tied = len(scores) > neighbors and np.isclose(
                scores[neighbors - 1], scores[neighbors], rtol=rtol, atol=atol
            )
            results.append(set() if tied else set(peers[:neighbors].tolist()))
        return results

    fractions = [
        len(left & right) / neighbors
        for left, right in zip(sets(first), sets(second), strict=True)
        if left and right
    ]
    return NeighborhoodAgreement(
        len(common),
        neighbors,
        len(fractions),
        sum(fractions) / len(fractions) if fractions else None,
    )
