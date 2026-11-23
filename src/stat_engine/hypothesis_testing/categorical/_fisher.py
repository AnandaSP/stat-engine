"""Fisher two-sided p-value for a 2x2 table."""

from __future__ import annotations

from stat_engine.hypothesis_testing.categorical._hypergeom import (
    hypergeom_cdf,
    hypergeom_pmf,
)


def fisher_exact_p_value(table: list[list[float]], *, alternative: str) -> float:
    """Return the Fisher exact p-value (2x2, SciPy-compatible)."""
    a, b = int(table[0][0]), int(table[0][1])
    c, d = int(table[1][0]), int(table[1][1])
    row_one = a + b
    col_one = a + c
    total = a + b + c + d

    if alternative == "less":
        return hypergeom_cdf(a, total, row_one, col_one)

    if alternative == "greater":
        return hypergeom_cdf(b, total, row_one, b + d)

    return _fisher_two_sided(a, row_one, col_one, total)


def fisher_odds_ratio(table: list[list[float]]) -> float:
    a, b, c, d = table[0][0], table[0][1], table[1][0], table[1][1]
    if c > 0 and b > 0:
        return a * d / (c * b)
    return float("inf")


def _fisher_two_sided(a: int, row_one: int, col_one: int, total: int) -> float:
    observed = hypergeom_pmf(a, total, row_one, col_one)
    low = max(0, col_one + row_one - total)
    high = min(col_one, row_one)
    cumulative = 0.0
    for value in range(low, high + 1):
        probability = hypergeom_pmf(value, total, row_one, col_one)
        if probability <= observed + 1e-12:
            cumulative += probability
    return min(1.0, cumulative)