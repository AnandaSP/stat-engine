"""Mean and variance evidence for count-like data.

For a non-negative integer sample with a positive mean and at least two
observations, the dispersion index is the sample variance divided by the
mean. Sample variance uses the divisor ``n - 1``. Under a Poisson model
that index is near 1. ``variance_exceeds_mean`` records whether the index
is greater than 1.

The index is omitted when the values are not non-negative integers, when
the mean is 0, or when the sample variance is undefined. The mean and
variance are still reported whenever they exist. A large index does not
identify a negative binomial or another named distribution.
"""

from __future__ import annotations

from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    arithmetic_mean,
    parse_numeric_sample,
    require_missing_policy,
)
from stat_engine.descriptive.variance import VarianceKind, calculate_variance
from stat_engine.distribution_analysis._analysis import (
    distribution_result,
    is_nonnegative_integer_sample,
)


class OverdispersionDetection(Algorithm[Sequence[object], AnalysisResult]):
    """Compare the sample mean and sample variance of count-like data.

    ``metadata["evidence"]`` holds the mean, variance, and dispersion index.
    ``identifies_distribution`` is false.
    """

    name = "overdispersion_detection"

    def __init__(
        self,
        *,
        missing: MissingValuePolicy = MissingValuePolicy.ERROR,
    ) -> None:
        self.missing = require_missing_policy(missing)

    def validate(self, data: Sequence[object]) -> None:
        """Raise ``ValidationError`` when ``data`` is not a numeric sample."""
        parse_numeric_sample(data, missing=self.missing)

    def execute(self, data: Sequence[object]) -> AnalysisResult:
        """Return dispersion evidence for a validated sample."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        evidence, limitations = _dispersion_evidence(values)
        return distribution_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            evidence=evidence,
            limitations=limitations,
        )


def _dispersion_evidence(
    values: Sequence[int | float],
) -> tuple[dict[str, object], tuple[str, ...]]:
    limitations: list[str] = [
        "The dispersion index compares sample variance with the mean. "
        "It does not test a Poisson model."
    ]
    mean = arithmetic_mean(values)
    count_like = is_nonnegative_integer_sample(values)
    variance: float | None
    divisor: int | None
    if len(values) < 2:
        variance = None
        divisor = None
        limitations.append("Sample variance requires at least 2 observations.")
    else:
        variance, divisor = calculate_variance(values, kind=VarianceKind.SAMPLE)
    index: float | None = None
    comparison: str | None = None
    exceeds: bool | None = None
    if not count_like:
        limitations.append(
            "The Poisson reading of the dispersion index applies only "
            "to non-negative integers."
        )
    elif variance is None:
        pass
    elif mean == 0.0:
        limitations.append(
            "The dispersion index is undefined when the sample mean is 0."
        )
    else:
        index = variance / mean
        if index > 1.0:
            comparison = "greater"
            exceeds = True
        elif index < 1.0:
            comparison = "less"
            exceeds = False
        else:
            comparison = "equal"
            exceeds = False
    variance_gap = None if variance is None else variance - mean
    return (
        {
            "nonnegative_integer": count_like,
            "mean": mean,
            "sample_variance": variance,
            "variance_divisor": divisor,
            "variance_minus_mean": variance_gap,
            "dispersion_index": index,
            "dispersion_compared_with_mean": comparison,
            "variance_exceeds_mean": exceeds,
        },
        tuple(limitations),
    )
