"""Simple random sample without replacement by default."""

from __future__ import annotations

import random

from stat_engine.core._rng import require_sample_size, resolve_generator
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.sampling._population import require_population, selected_values
from stat_engine.sampling._result import sampling_result


class SimpleRandomSampling(Algorithm[object, AnalysisResult]):
    """Draw ``sample_size`` distinct units uniformly from a finite population.

    Supported ``population`` values are any non-empty sequence. Pass ``seed``
    or ``generator`` for reproducibility. Without either, the draw is
    unseeded and the result warns.
    """

    name = "simple_random_sampling"

    def __init__(
        self,
        sample_size: int,
        *,
        replace: bool = False,
        generator: random.Random | None = None,
        seed: int | None = None,
    ) -> None:
        self.sample_size = require_sample_size(sample_size)
        self.replace = replace
        self.generator = generator
        self.seed = seed

    def validate(self, data: object) -> None:
        population, population_size = require_population(data)
        if not self.replace and self.sample_size > population_size:
            raise ValidationError(
                "sample_size cannot exceed population size without replacement",
                field="sample_size",
            )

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
        if self.replace:
            indices = [rng.randrange(population_size) for _ in range(self.sample_size)]
        else:
            indices = rng.sample(range(population_size), self.sample_size)
        assumptions = (
            "Each population unit has equal selection probability.",
            "Without replacement, units cannot repeat in the sample.",
        )
        if self.replace:
            assumptions = (
                "Each draw is independent with equal probability 1/N.",
                "With replacement, units may repeat in the sample.",
            )
        return sampling_result(
            self.name,
            population_size=population_size,
            sample_size=len(indices),
            selected_indices=indices,
            seeded=seeded,
            seed=seed,
            method="simple_random",
            assumptions=assumptions,
            warnings=tuple(warnings),
            evidence={
                "replace": self.replace,
                "selected_values": selected_values(population, indices),
            },
        )
