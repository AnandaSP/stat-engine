"""Permutation null for distance correlation."""

from __future__ import annotations

import random

from stat_engine.correlation._core import distance_correlation


def distance_correlation_permutation_p(
    x: list[float],
    y: list[float],
    observed: float,
    *,
    replicates: int = 999,
    seed: int = 2025,
) -> float:
    generator = random.Random(seed)
    n = len(x)
    if n < 3 or replicates < 1:
        return float("nan")
    exceed = 0
    for _ in range(replicates):
        shuffled = list(y)
        generator.shuffle(shuffled)
        statistic = distance_correlation(x, shuffled)
        if statistic is not None and statistic >= observed - 1e-15:
            exceed += 1
    return (exceed + 1) / (replicates + 1)