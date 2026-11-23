"""Exact null distribution of the Mann-Whitney U statistic."""

from __future__ import annotations

import math


def mann_whitney_exact_sf(u: int, n1: int, n2: int) -> float:
    """Return ``P(U >= u)`` under the null with no ties (exact, SciPy convention)."""
    maximum = n1 * n2
    observation = int(u)
    if observation < 0:
        return 1.0
    if observation > maximum:
        return 0.0
    n_small, n_large = (n1, n2) if n1 <= n2 else (n2, n1)
    pmf = _mann_whitney_pmf(maximum // 2, n_small, n_large)
    complement = maximum - observation
    if observation < complement:
        cumulative = sum(pmf[: observation + 1])
        return max(0.0, min(1.0, 1.0 - cumulative + pmf[observation]))
    cumulative = sum(pmf[: complement + 1])
    return max(0.0, min(1.0, cumulative))


def _mann_whitney_pmf(max_u: int, n1: int, n2: int) -> list[float]:
    """Probability mass for ``U = 0..max_u`` (``n1 <= n2``)."""
    total = math.comb(n1 + n2, n1)
    sigma = _sigma_array(max_u, n1, n2)
    configurations: list[float] = [0.0] * (max_u + 1)
    configurations[0] = 1.0
    for u in range(1, max_u + 1):
        coefficients = sigma[u - 1 :: -1]
        weighted = sum(
            configurations[index] * coefficients[index] for index in range(u)
        )
        configurations[u] = weighted / u
    return [value / total for value in configurations]


def _sigma_array(limit: int, n1: int, n2: int) -> list[int]:
    values = [0] * (limit + 1)
    for divisor in range(1, n1 + 1):
        index = divisor
        while index <= limit:
            values[index] += divisor
            index += divisor
    for divisor in range(n2 + 1, n1 + n2 + 1):
        index = divisor
        while index <= limit:
            values[index] -= divisor
            index += divisor
    return values[1:]