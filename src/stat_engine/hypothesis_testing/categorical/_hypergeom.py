"""Hypergeometric probabilities for Fisher's exact test."""

from __future__ import annotations

import math


def hypergeom_pmf(k: int, total: int, draws: int, successes: int) -> float:
    """Return ``P(X = k)`` for ``X ~ Hypergeom(total, successes, draws)``."""
    low = max(0, successes + draws - total)
    high = min(successes, draws)
    if k < low or k > high:
        return 0.0
    return math.exp(
        _log_comb(successes, k)
        + _log_comb(total - successes, draws - k)
        - _log_comb(total, draws),
    )


def hypergeom_cdf(k: int, total: int, draws: int, successes: int) -> float:
    """Return ``P(X <= k)``."""
    low = max(0, successes + draws - total)
    high = min(successes, draws)
    if k < low:
        return 0.0
    if k >= high:
        return 1.0
    cumulative = 0.0
    for value in range(low, k + 1):
        cumulative += hypergeom_pmf(value, total, draws, successes)
    return min(1.0, cumulative)


def hypergeom_sf(k: int, total: int, draws: int, successes: int) -> float:
    """Return ``P(X >= k)``."""
    return 1.0 - hypergeom_cdf(k - 1, total, draws, successes)


def _log_comb(total: int, choose: int) -> float:
    if choose < 0 or choose > total or total < 0:
        return float("-inf")
    if choose == 0 or choose == total:
        return 0.0
    return (
        math.lgamma(total + 1)
        - math.lgamma(choose + 1)
        - math.lgamma(total - choose + 1)
    )