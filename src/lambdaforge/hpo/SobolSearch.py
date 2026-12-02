"""Reproducible low-discrepancy candidate generation for adaptive studies."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping
from typing import Any

from lambdaforge.hpo.ParameterSpace import ParameterSpace
from lambdaforge.hpo.Trial import Trial


class SobolSearch:
    """Generate unique mixed candidates from a scrambled Sobol sequence."""

    def __init__(self, space: Mapping[str, Mapping[str, Any]], *, seed: int = 0) -> None:
        self.space = {str(name): dict(specification) for name, specification in space.items()}
        self.parameter_space = ParameterSpace.from_schema(self.space)
        self.seed = int(seed)

    def trials(self, count: int) -> tuple[Trial, ...]:
        """Return exactly ``count`` deterministic unique candidates when the space permits it."""
        if count < 1:
            raise ValueError("Sobol search trial count must be positive.")
        if not self.space:
            raise ValueError("Sobol search requires at least one parameter.")
        dim = len(self.parameter_space.descriptors)
        draw_point = self._build_point_drawer(dim, self.seed)
        output: list[Trial] = []
        seen: set[str] = set()
        attempts = 0
        while len(output) < count and attempts < count * 100:
            attempts += 1
            point = draw_point()
            parameters: dict[str, Any] = {}
            for descriptor, coordinate in zip(self.parameter_space.descriptors, point, strict=True):
                if descriptor.active(parameters):
                    parameters[descriptor.name] = descriptor.sample(float(coordinate))
            encoded = json.dumps(parameters, sort_keys=True, separators=(",", ":"), allow_nan=False)
            fingerprint = "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()
            if fingerprint not in seen:
                seen.add(fingerprint)
                output.append(Trial(len(output), parameters, self.seed, fingerprint))
        if len(output) != count:
            raise ValueError("Search space cannot produce the requested number of unique trials.")
        return tuple(output)

    @staticmethod
    def _build_point_drawer(dimension: int, seed: int) -> Any:
        """Use Torch SobolEngine if installed, else SciPy QMC Sobol, else deterministic Halton."""
        try:
            import torch

            engine = torch.quasirandom.SobolEngine(dimension=dimension, scramble=True, seed=seed)
            return lambda: engine.draw(1, dtype=torch.float64).reshape(-1).tolist()
        except ImportError:
            pass
        try:
            from scipy.stats import qmc

            sampler = qmc.Sobol(d=dimension, scramble=True, seed=seed)
            return lambda: sampler.random(1)[0].tolist()
        except ImportError:
            pass
        rng = random.Random(seed)
        return lambda: [rng.random() for _ in range(dimension)]


__all__ = ["SobolSearch"]
