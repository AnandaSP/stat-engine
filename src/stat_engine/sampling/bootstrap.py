"""Nonparametric bootstrap resampling."""

from __future__ import annotations

import random
from collections.abc import Callable

from stat_engine.core._rng import require_sample_size, resolve_generator
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.estimation._sample import require_numeric_sample


class Bootstrap(Algorithm[object, AnalysisResult]):
    """Draw ``n_resamples`` bootstrap samples with replacement.

    Each resample has the same size as the observed sample. ``statistic`` is
    applied to every resample. Supported ``data`` is a one-dimensional numeric
    sequence.
    """

    name = "bootstrap"

    def __init__(
        self,
        *,
        n_resamples: int = 1000,
        statistic: Callable[[list[float]], float] | None = None,
        generator: random.Random | None = None,
        seed: int | None = None,
    ) -> None:
        self.n_resamples = require_sample_size(n_resamples, field="n_resamples")
        self.statistic = statistic or _mean
        self.generator = generator
        self.seed = seed

    def validate(self, data: object) -> None:
        require_numeric_sample(data, min_size=1)

    def execute(self, data: object) -> AnalysisResult:
        sample, missing = require_numeric_sample(data, min_size=1)
        rng, seeded, seed = resolve_generator(
            generator=self.generator,
            seed=self.seed,
        )
        warnings: list[str] = []
        if not seeded:
            warnings.append(
                "No seed or generator was supplied. Resamples are not reproducible.",
            )
        if missing:
            warnings.append(f"Omitted {missing} missing values before resampling.")
        n = len(sample)
        replicates: list[float] = []
        for _ in range(self.n_resamples):
            draw = [sample[rng.randrange(n)] for _ in range(n)]
            replicates.append(float(self.statistic(draw)))
        observed = float(self.statistic(sample))
        return AnalysisResult(
            algorithm_name=self.name,
            warnings=tuple(warnings),
            metadata={
                "evidence": {
                    "sample_size": n,
                    "population_size": n,
                    "n_resamples": self.n_resamples,
                    "seeded": seeded,
                    "seed": seed,
                    "observed_statistic": observed,
                    "bootstrap_replicates": tuple(replicates),
                    "assumptions": (
                        "The observed sample is treated as the population "
                        "for resampling.",
                        "Resamples are independent and drawn with replacement.",
                    ),
                },
            },
        )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)
