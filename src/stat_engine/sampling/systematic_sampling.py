"""Systematic sampling along a fixed population order."""

from __future__ import annotations

import random

from stat_engine.core._rng import require_sample_size, resolve_generator
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.sampling._population import require_population, selected_values
from stat_engine.sampling._result import sampling_result


class SystematicSampling(Algorithm[object, AnalysisResult]):
    """Select every ``k``-th unit after a random start.

    The caller's population order is the sampling frame. ``k`` is
    ``floor(N / sample_size)``. The sample may be smaller than
    ``sample_size`` when ``N`` is not divisible.
    """

    name = "systematic_sampling"

    def __init__(
        self,
        sample_size: int,
        *,
        generator: random.Random | None = None,
        seed: int | None = None,
    ) -> None:
        self.sample_size = require_sample_size(sample_size)
        self.generator = generator
        self.seed = seed

    def validate(self, data: object) -> None:
        require_population(data)

    def execute(self, data: object) -> AnalysisResult:
        population, population_size = require_population(data)
        rng, seeded, seed = resolve_generator(
            generator=self.generator,
            seed=self.seed,
        )
        warnings: list[str] = []
        if not seeded:
            warnings.append(
                "No seed or generator was supplied. The sample is not reproducible.",
            )
        step = max(1, population_size // self.sample_size)
        start = rng.randrange(step)
        indices = list(range(start, population_size, step))
        return sampling_result(
            self.name,
            population_size=population_size,
            sample_size=len(indices),
            selected_indices=indices,
            seeded=seeded,
            seed=seed,
            method="systematic",
            assumptions=(
                "The population list order matches the sampling frame.",
                "Periodic structure in the frame can bias systematic samples.",
            ),
            warnings=tuple(warnings),
            evidence={
                "step": step,
                "start_index": start,
                "selected_values": selected_values(population, indices),
            },
        )
