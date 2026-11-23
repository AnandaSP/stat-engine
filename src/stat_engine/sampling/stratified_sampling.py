"""Stratified random sampling within fixed strata."""

from __future__ import annotations

import random
from collections import defaultdict

from stat_engine.core._rng import require_sample_size, resolve_generator
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.sampling._population import (
    require_labels,
    require_population,
    selected_values,
)
from stat_engine.sampling._result import sampling_result


class StratifiedSampling(Algorithm[tuple[object, object], AnalysisResult]):
    """Sample a fixed number from each stratum without replacement.

    ``data`` is ``(population, labels)`` with equal length. ``sample_size``
    is the total target; units are allocated proportionally to stratum size,
    with any remainder assigned one at a time to the largest strata.
    """

    name = "stratified_sampling"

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

    def validate(self, data: tuple[object, object]) -> None:
        population, labels = data
        _, population_size = require_population(population)
        require_labels(labels, population_size=population_size)
        if self.sample_size > population_size:
            raise ValidationError(
                "sample_size cannot exceed population size",
                field="sample_size",
            )

    def execute(self, data: tuple[object, object]) -> AnalysisResult:
        population, labels = data
        units, population_size = require_population(population)
        label_tuple = require_labels(labels, population_size=population_size)
        rng, seeded, seed = resolve_generator(
            generator=self.generator,
            seed=self.seed,
        )
        warnings: list[str] = []
        if not seeded:
            warnings.append(
                "No seed or generator was supplied. The sample is not reproducible.",
            )
        buckets: dict[object, list[int]] = defaultdict(list)
        for index, label in enumerate(label_tuple):
            buckets[label].append(index)
        allocation = _allocate(self.sample_size, buckets)
        indices: list[int] = []
        stratum_sizes: dict[str, int] = {}
        for label, count in allocation.items():
            pool = buckets[label]
            stratum_sizes[str(label)] = count
            indices.extend(rng.sample(pool, count))
        indices.sort()
        return sampling_result(
            self.name,
            population_size=population_size,
            sample_size=len(indices),
            selected_indices=indices,
            seeded=seeded,
            seed=seed,
            method="stratified_random",
            assumptions=(
                "Selection within each stratum is simple random without replacement.",
                "Stratum sample sizes follow proportional allocation with remainder "
                "assigned to larger strata.",
            ),
            warnings=tuple(warnings),
            evidence={
                "stratum_sample_sizes": stratum_sizes,
                "selected_values": selected_values(units, indices),
            },
        )


def _allocate(
    total: int,
    buckets: dict[object, list[int]],
) -> dict[object, int]:
    population_size = sum(len(indices) for indices in buckets.values())
    remaining = total
    allocation: dict[object, int] = {}
    fractional: list[tuple[float, object]] = []
    for label, indices in buckets.items():
        exact = total * len(indices) / population_size
        base = int(exact)
        allocation[label] = min(base, len(indices))
        remaining -= allocation[label]
        fractional.append((exact - base, label))
    fractional.sort(reverse=True)
    index = 0
    while remaining > 0 and index < len(fractional):
        _fraction, label = fractional[index]
        if allocation[label] < len(buckets[label]):
            allocation[label] += 1
            remaining -= 1
        index += 1
    return allocation
