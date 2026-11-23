"""Two-stage cluster sampling."""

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


class ClusterSampling(Algorithm[tuple[object, object], AnalysisResult]):
    """Sample clusters, then include every unit in each chosen cluster.

    ``data`` is ``(population, cluster_ids)``. ``n_clusters`` clusters are
    chosen uniformly without replacement. All population units in those
    clusters form the sample.
    """

    name = "cluster_sampling"

    def __init__(
        self,
        n_clusters: int,
        *,
        generator: random.Random | None = None,
        seed: int | None = None,
    ) -> None:
        self.n_clusters = require_sample_size(n_clusters, field="n_clusters")
        self.generator = generator
        self.seed = seed

    def validate(self, data: tuple[object, object]) -> None:
        population, cluster_ids = data
        _, population_size = require_population(population)
        labels = require_labels(cluster_ids, population_size=population_size)
        if self.n_clusters > len({*labels}):
            raise ValidationError(
                "n_clusters cannot exceed the number of distinct clusters",
                field="n_clusters",
            )

    def execute(self, data: tuple[object, object]) -> AnalysisResult:
        population, cluster_ids = data
        units, population_size = require_population(population)
        labels = require_labels(cluster_ids, population_size=population_size)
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
        for index, label in enumerate(labels):
            buckets[label].append(index)
        chosen = rng.sample(list(buckets.keys()), self.n_clusters)
        indices: list[int] = []
        for label in chosen:
            indices.extend(buckets[label])
        indices.sort()
        return sampling_result(
            self.name,
            population_size=population_size,
            sample_size=len(indices),
            selected_indices=indices,
            seeded=seeded,
            seed=seed,
            method="cluster",
            assumptions=(
                "Clusters are selected with equal probability without replacement.",
                "All units within a selected cluster are included.",
                "Cluster sampling treats clusters as the primary sampling units.",
            ),
            warnings=tuple(warnings),
            evidence={
                "selected_clusters": tuple(str(label) for label in chosen),
                "n_clusters_selected": len(chosen),
                "selected_values": selected_values(units, indices),
            },
        )
