"""Pooled and single-group variance helpers for standardized mean differences."""

from __future__ import annotations

import math

from stat_engine.descriptive._numeric import arithmetic_mean, sum_squared_deviations


def unbiased_sample_variance(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return float("nan")
    return sum_squared_deviations(values) / (n - 1)


def unbiased_sample_sd(values: list[float]) -> float:
    variance = unbiased_sample_variance(values)
    if not math.isfinite(variance) or variance < 0.0:
        return float("nan")
    return math.sqrt(variance)


def pooled_sample_sd(first: list[float], second: list[float]) -> float:
    """Pooled standard deviation for independent groups (Cohen's d denominator)."""
    n1, n2 = len(first), len(second)
    if n1 < 2 or n2 < 2:
        return float("nan")
    v1 = unbiased_sample_variance(first)
    v2 = unbiased_sample_variance(second)
    df = n1 + n2 - 2
    pooled = ((n1 - 1) * v1 + (n2 - 1) * v2) / df
    if pooled <= 0.0:
        return 0.0
    return math.sqrt(pooled)


def mean_difference(first: list[float], second: list[float]) -> float:
    return arithmetic_mean(first) - arithmetic_mean(second)


def hedges_small_sample_factor(n1: int, n2: int) -> float:
    """Hedges' bias correction ``J`` with ``df = n1 + n2 - 2``."""
    df = n1 + n2 - 2
    if df <= 1:
        return 1.0
    return 1.0 - 3.0 / (4.0 * df - 1.0)


def standardized_mean_difference(
    first: list[float],
    second: list[float],
    *,
    denominator_sd: float,
) -> tuple[float | None, list[str]]:
    """Return ``(mean1 - mean2) / denominator_sd`` when defined."""
    warnings: list[str] = []
    diff = mean_difference(first, second)
    if denominator_sd == 0.0:
        if abs(diff) < 1e-15:
            return 0.0, warnings
        warnings.append(
            "The denominator standard deviation is zero while means differ; "
            "the standardized difference is not finite."
        )
        return None, warnings
    if not math.isfinite(denominator_sd):
        warnings.append("The denominator standard deviation is not finite.")
        return None, warnings
    return diff / denominator_sd, warnings


def hedges_g_bias_corrected(
    cohens_d: float,
    n1: int,
    n2: int,
) -> float:
    return cohens_d * hedges_small_sample_factor(n1, n2)


def d_cohen_confidence_interval(
    estimate: float,
    n1: int,
    n2: int,
    *,
    level: float,
) -> tuple[float, float]:
    """Approximate Student interval for Cohen's d (Hedges–Olkin SE)."""
    from stat_engine.distributions.continuous.student_t import StudentT

    combined = n1 + n2
    df = combined - 2
    variance = combined / (n1 * n2) + estimate**2 / (2.0 * combined)
    standard_error = math.sqrt(variance)
    critical = StudentT(df).ppf(0.5 + level / 2.0)
    margin = critical * standard_error
    return estimate - margin, estimate + margin