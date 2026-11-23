"""Normality evidence for one numeric sample.

The result collects several fixed diagnostics. It does not choose among
tests, and no diagnostic is treated as proof of normality.

- Moment skewness and excess kurtosis, when those moments exist.
- The Jarque-Bera statistic ``n / 6 * (g1^2 + g2^2 / 4)``. Its p-value is
  the upper tail of a chi-square distribution with 2 degrees of freedom.
  That approximation is for large samples.
- The normal Q-Q correlation, quartile-line slope and intercept, and the
  largest absolute residual. Coordinates use Blom positions.
- The Lilliefors statistic, the Kolmogorov-Smirnov distance to a normal
  distribution whose mean and variance are the sample maximum-likelihood
  estimates. No p-value is attached, because the usual Kolmogorov-Smirnov
  p-value assumes those parameters were not estimated from the same sample.
"""

from __future__ import annotations

import math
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
from stat_engine.descriptive.kurtosis import KurtosisKind, calculate_kurtosis
from stat_engine.descriptive.skewness import SkewnessKind, calculate_skewness
from stat_engine.descriptive.variance import VarianceKind, calculate_variance
from stat_engine.distribution_analysis._analysis import distribution_result
from stat_engine.distribution_analysis.qq_plot_analysis import normal_qq_features
from stat_engine.distributions.continuous.chi_square import ChiSquare
from stat_engine.distributions.continuous.normal import Normal


class NormalityAnalysis(Algorithm[Sequence[object], AnalysisResult]):
    """Fixed normality diagnostics for a one-dimensional numeric sample.

    ``metadata["evidence"]`` holds the moments, Jarque-Bera comparison,
    Q-Q summary, and Lilliefors statistic. ``identifies_distribution`` is
    false.
    """

    name = "normality_analysis"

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
        """Return normality evidence for a validated sample."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        evidence, limitations = _normality_evidence(values)
        return distribution_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            evidence=evidence,
            limitations=limitations,
        )


def _normality_evidence(
    values: Sequence[int | float],
) -> tuple[dict[str, object], tuple[str, ...]]:
    limitations: list[str] = [
        "Jarque-Bera uses a large-sample chi-square approximation.",
        "The Lilliefors statistic has no p-value because the normal "
        "parameters were estimated from this sample.",
        "Q-Q correlation summarizes the plot; it is not a hypothesis test.",
    ]
    skewness = _optional_skewness(values)
    kurtosis = _optional_kurtosis(values)
    if skewness is None or kurtosis is None:
        limitations.append(
            "Skewness or excess kurtosis is undefined, so Jarque-Bera was omitted."
        )
        jarque_bera: dict[str, object] | None = None
    else:
        jarque_bera = _jarque_bera(len(values), skewness, kurtosis)
    qq = normal_qq_features(values)
    lilliefors = _lilliefors(values)
    if lilliefors is None:
        limitations.append(
            "The Lilliefors statistic is undefined when the sample variance is zero."
        )
    evidence: dict[str, object] = {
        "reference_distribution": "normal",
        "skewness": skewness,
        "skewness_kind": "moment",
        "excess_kurtosis": kurtosis,
        "kurtosis_kind": "excess",
        "jarque_bera": jarque_bera,
        "qq_correlation": qq["correlation"],
        "qq_slope": qq["slope"],
        "qq_intercept": qq["intercept"],
        "qq_max_absolute_residual": qq["max_absolute_residual"],
        "qq_plotting_position": qq["plotting_position"],
        "lilliefors_statistic": lilliefors,
        "lilliefors_scale": None if lilliefors is None else "maximum_likelihood",
    }
    return evidence, tuple(limitations)


def _jarque_bera(
    count: int,
    skewness: float,
    excess_kurtosis: float,
) -> dict[str, object]:
    statistic = (count / 6.0) * (skewness**2 + (excess_kurtosis**2) / 4.0)
    probability = 1.0 - ChiSquare(2).cdf(statistic)
    if probability < 0.0:
        probability = 0.0
    if probability > 1.0:
        probability = 1.0
    return {
        "statistic": statistic,
        "p_value": probability,
        "degrees_of_freedom": 2,
        "approximation": "chi_square",
        "null": "moment skewness is 0 and excess kurtosis is 0",
    }


def _lilliefors(values: Sequence[int | float]) -> float | None:
    count = len(values)
    if count < 2:
        return None
    variance, _divisor = calculate_variance(values, kind=VarianceKind.POPULATION)
    if variance == 0.0:
        return None
    fitted = Normal(arithmetic_mean(values), math.sqrt(variance))
    ordered = sorted(float(value) for value in values)
    largest = 0.0
    for index, value in enumerate(ordered, start=1):
        cdf = fitted.cdf(value)
        above = index / count - cdf
        below = cdf - (index - 1) / count
        largest = max(largest, above, below)
    return largest


def _optional_skewness(values: Sequence[int | float]) -> float | None:
    try:
        return calculate_skewness(values, kind=SkewnessKind.MOMENT)
    except ValidationError:
        return None


def _optional_kurtosis(values: Sequence[int | float]) -> float | None:
    try:
        return calculate_kurtosis(values, kind=KurtosisKind.EXCESS)
    except ValidationError:
        return None
