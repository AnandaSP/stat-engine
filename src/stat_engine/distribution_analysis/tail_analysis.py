"""Tail evidence for one numeric sample.

The result reports excess and moment kurtosis when they exist, Tukey fences
at 1.5 IQR, the share of observations outside those fences, and the ratio

    (Q(0.975) - Q(0.025)) / IQR.

A normal reference for that ratio, and the normal probability of lying more
than two standard deviations from the mean, are included as benchmarks. The
sample share beyond two sample standard deviations uses the divisor n - 1.
These numbers describe tail weight. They do not identify a heavy-tailed
distribution.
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
from stat_engine.descriptive.quantile import linear_quantile
from stat_engine.descriptive.variance import VarianceKind, calculate_variance
from stat_engine.distribution_analysis._analysis import distribution_result
from stat_engine.distributions.continuous.normal import Normal

_TUKEY_MULTIPLIER = 1.5
_LOWER_TAIL = 0.025
_UPPER_TAIL = 0.975


class TailAnalysis(Algorithm[Sequence[object], AnalysisResult]):
    """Kurtosis, fence counts, and tail-quantile evidence.

    ``metadata["evidence"]`` holds the sample tail features and the normal
    reference numbers. ``identifies_distribution`` is false.
    """

    name = "tail_analysis"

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
        """Return tail evidence for a validated sample."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        evidence, limitations = _tail_evidence(values)
        return distribution_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            evidence=evidence,
            limitations=limitations,
        )


def _tail_evidence(
    values: Sequence[int | float],
) -> tuple[dict[str, object], tuple[str, ...]]:
    limitations = [
        "Tukey fences are a descriptive rule, not a test for outliers.",
        "Tail quantiles are computed from the same sample and are not a fit.",
    ]
    excess = _optional_kurtosis(values, KurtosisKind.EXCESS)
    moment = _optional_kurtosis(values, KurtosisKind.MOMENT)
    if excess is None:
        limitations.append(
            "Kurtosis is undefined for fewer than 2 observations or zero variance."
        )
    low = linear_quantile(values, 0.25)
    high = linear_quantile(values, 0.75)
    iqr = high - low
    lower_fence = low - _TUKEY_MULTIPLIER * iqr
    upper_fence = high + _TUKEY_MULTIPLIER * iqr
    below = sum(1 for value in values if float(value) < lower_fence)
    above = sum(1 for value in values if float(value) > upper_fence)
    tail_ratio = _tail_ratio(values, iqr)
    if tail_ratio is None:
        limitations.append("The tail-quantile ratio is undefined when the IQR is 0.")
    beyond = _beyond_two_sd(values)
    if beyond is None:
        limitations.append(
            "The two-standard-deviation share needs a positive sample variance."
        )
    normal = Normal()
    normal_iqr = normal.ppf(0.75) - normal.ppf(0.25)
    normal_span = normal.ppf(_UPPER_TAIL) - normal.ppf(_LOWER_TAIL)
    evidence: dict[str, object] = {
        "excess_kurtosis": excess,
        "moment_kurtosis": moment,
        "tukey_multiplier": _TUKEY_MULTIPLIER,
        "lower_tukey_fence": lower_fence,
        "upper_tukey_fence": upper_fence,
        "below_lower_fence": below,
        "above_upper_fence": above,
        "lower_tail_probability": _LOWER_TAIL,
        "upper_tail_probability": _UPPER_TAIL,
        "tail_quantile_ratio": tail_ratio,
        "normal_reference_tail_ratio": normal_span / normal_iqr,
        "beyond_two_sample_sd": beyond,
        "normal_reference_beyond_two_sd": 2.0 * (1.0 - normal.cdf(2.0)),
    }
    return evidence, tuple(limitations)


def _tail_ratio(values: Sequence[int | float], iqr: float) -> float | None:
    if iqr == 0.0:
        return None
    span = linear_quantile(values, _UPPER_TAIL) - linear_quantile(values, _LOWER_TAIL)
    return span / iqr


def _beyond_two_sd(values: Sequence[int | float]) -> float | None:
    if len(values) < 2:
        return None
    variance, _divisor = calculate_variance(values, kind=VarianceKind.SAMPLE)
    if variance == 0.0:
        return None
    center = arithmetic_mean(values)
    scale = 2.0 * math.sqrt(variance)
    outside = sum(1 for value in values if abs(float(value) - center) > scale)
    return outside / len(values)


def _optional_kurtosis(
    values: Sequence[int | float],
    kind: KurtosisKind,
) -> float | None:
    try:
        return calculate_kurtosis(values, kind=kind)
    except ValidationError:
        return None
