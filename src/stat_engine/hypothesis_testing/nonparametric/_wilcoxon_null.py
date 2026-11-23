"""Exact null distribution of the Wilcoxon signed-rank statistic."""

from __future__ import annotations

import math


def wilcoxon_signed_rank_pmf(n: int) -> list[float]:
    """Return probabilities for ``R+ = 0, ..., n(n+1)/2`` under the exact null."""
    if n <= 0:
        return [1.0]
    distribution = [1.0]
    for size in range(1, n + 1):
        previous = distribution
        upper = size * (size + 1) // 2
        distribution = [0.0] * (upper + 1)
        for index, mass in enumerate(previous):
            if mass == 0.0:
                continue
            half = 0.5 * mass
            distribution[index] += half
            distribution[index + size] += half
    return distribution


def wilcoxon_exact_cdf(k: int, n: int) -> float:
    """Cumulative probability ``P(R+ <= k)``."""
    pmf = wilcoxon_signed_rank_pmf(n)
    mean = n * (n + 1) / 4
    if k < 0:
        return 0.0
    if k <= mean:
        return sum(pmf[: k + 1])
    return 1.0 - _wilcoxon_tail_high(k + 1, pmf)


def wilcoxon_exact_sf(k: int, n: int) -> float:
    """Survival probability ``P(R+ >= k)``."""
    pmf = wilcoxon_signed_rank_pmf(n)
    mean = n * (n + 1) / 4
    if k < 0:
        return 1.0
    if k <= mean:
        return _wilcoxon_tail_high(k, pmf)
    return 1.0 - sum(pmf[: k])


def _wilcoxon_tail_high(k: int, pmf: list[float]) -> float:
    if k >= len(pmf):
        return 0.0
    return sum(pmf[k:])


def wilcoxon_exact_p_value(
    r_plus: float,
    n: int,
    *,
    alternative: str,
) -> float:
    """Return an exact p-value; non-integer ranks use conservative rounding."""
    if alternative == "greater":
        return wilcoxon_exact_sf(math.floor(r_plus), n)
    if alternative == "less":
        return wilcoxon_exact_cdf(math.ceil(r_plus), n)
    low_tail = wilcoxon_exact_sf(math.floor(r_plus), n)
    high_tail = wilcoxon_exact_cdf(math.ceil(r_plus), n)
    return min(1.0, 2.0 * min(low_tail, high_tail))