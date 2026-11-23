"""Monte Carlo survival probabilities for the studentized range."""

from __future__ import annotations

import math
import random

from stat_engine.distributions.continuous.chi_square import ChiSquare


def studentized_range_sf(
    statistic: float,
    groups: int,
    df: float,
    *,
    replicates: int = 60_000,
    seed: int = 2024,
) -> float:
    """Estimate ``P(Q >= statistic)`` under the equal-variance normal model."""
    if statistic < 0.0 or groups < 2 or df <= 0.0:
        return 1.0
    generator = random.Random(seed)
    chi = ChiSquare(df)
    exceed = 0
    for _ in range(replicates):
        variance_draw = chi.sample(1, generator=generator)[0]
        scale = variance_draw / df
        if scale <= 0.0:
            continue
        values = [generator.gauss(0.0, 1.0) for _ in range(groups)]
        observed = (max(values) - min(values)) / math.sqrt(scale)
        if observed + 1e-12 >= statistic:
            exceed += 1
    return exceed / replicates