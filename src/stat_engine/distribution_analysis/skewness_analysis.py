"""Skewness evidence for one numeric sample.

The result reports the moment coefficient, the adjusted Fisher-Pearson
coefficient when n is at least 3, and Bowley's quartile coefficient

    (Q3 + Q1 - 2 Q2) / (Q3 - Q1)

using type 7 linear quantiles. It also reports the mean, the median, and
their difference. A positive moment coefficient is right-skew evidence in
the moment sense. The coefficients are not a claim that the sample follows
a named skewed distribution.
"""

from __future__ import annotations

from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    arithmetic_mean,
    parse_numeric_sample,
    require_missing_policy,
)
from stat_engine.descriptive.quantile import linear_quantile
from stat_engine.descriptive.skewness import SkewnessKind, calculate_skewness
from stat_engine.distribution_analysis._analysis import distribution_result


class SkewnessAnalysis(Algorithm[Sequence[object], AnalysisResult]):
    """Moment, adjusted, and quartile skewness of a numeric sample.

    ``metadata["evidence"]`` holds the coefficients and the mean-median
    gap. ``identifies_distribution`` is false.
    """

    name = "skewness_analysis"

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
        """Return skewness evidence for a validated sample."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        evidence, limitations = _skewness_evidence(values)
        return distribution_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            evidence=evidence,
            limitations=limitations,
        )


def _skewness_evidence(
    values: Sequence[int | float],
) -> tuple[dict[str, object], tuple[str, ...]]:
    limitations: list[str] = []
    moment = _optional_skewness(values, SkewnessKind.MOMENT)
    adjusted = _optional_skewness(values, SkewnessKind.ADJUSTED)
    if moment is None:
        limitations.append(
            "Moment skewness is undefined for fewer than 3 observations "
            "or zero variance."
        )
    if adjusted is None:
        limitations.append(
            "Adjusted skewness is undefined for fewer than 3 observations "
            "or zero variance."
        )
    low = linear_quantile(values, 0.25)
    center = linear_quantile(values, 0.5)
    high = linear_quantile(values, 0.75)
    spread = high - low
    if spread == 0.0:
        bowley = None
        limitations.append("Bowley skewness is undefined when the IQR is 0.")
    else:
        bowley = ((high + low) - (2.0 * center)) / spread
    mean = arithmetic_mean(values)
    return (
        {
            "moment_skewness": moment,
            "adjusted_skewness": adjusted,
            "bowley_skewness": bowley,
            "mean": mean,
            "median": center,
            "mean_minus_median": mean - center,
        },
        tuple(limitations),
    )


def _optional_skewness(
    values: Sequence[int | float],
    kind: SkewnessKind,
) -> float | None:
    try:
        return calculate_skewness(values, kind=kind)
    except ValidationError:
        return None
