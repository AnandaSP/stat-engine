"""Normal quantile-quantile coordinates for one numeric sample.

Order statistics x_(1) <= ... <= x_(n) are paired with standard normal
quantiles at Blom plotting positions

    p_i = (i - 0.375) / (n + 0.25).

The reference line passes through the type 7 sample quartiles and the
quartiles of those theoretical coordinates. Correlation, slope, intercept,
and the largest absolute residual summarize the plot. They do not test or
identify a normal distribution. A zero-variance sample has no correlation.
Its quartile line is horizontal.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    arithmetic_mean,
    parse_numeric_sample,
    require_missing_policy,
)
from stat_engine.descriptive.quantile import linear_quantile
from stat_engine.distribution_analysis._analysis import distribution_result
from stat_engine.distributions.continuous.normal import Normal

_BLOM_OFFSET = 0.375


class QQPlotAnalysis(Algorithm[Sequence[object], AnalysisResult]):
    """Coordinates and summaries of a normal Q-Q plot.

    ``metadata["evidence"]`` holds the paired quantiles and the reference-line
    summary. ``identifies_distribution`` is false.
    """

    name = "qq_plot_analysis"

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
        """Return normal Q-Q evidence for a validated sample."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        features = normal_qq_features(values)
        limitations: list[str] = []
        if features["correlation"] is None:
            limitations.append(
                "Q-Q correlation is undefined when either coordinate has zero variance."
            )
        return distribution_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            evidence=features,
            limitations=limitations,
        )


def normal_qq_features(values: Sequence[int | float]) -> dict[str, object]:
    """Return normal Q-Q coordinates and the quartile-line summary."""
    ordered = sorted(float(value) for value in values)
    count = len(ordered)
    positions = tuple(_blom_position(index, count) for index in range(1, count + 1))
    theoretical = tuple(Normal().ppf(position) for position in positions)
    correlation = _correlation(theoretical, ordered)
    slope, intercept, residual = _quartile_line(ordered, theoretical)
    return {
        "reference_distribution": "normal",
        "plotting_position": "blom",
        "plotting_positions": positions,
        "theoretical_quantiles": theoretical,
        "sample_quantiles": tuple(ordered),
        "correlation": correlation,
        "slope": slope,
        "intercept": intercept,
        "max_absolute_residual": residual,
    }


def _blom_position(index: int, count: int) -> float:
    return (index - _BLOM_OFFSET) / (count + 1.0 - 2.0 * _BLOM_OFFSET)


def _correlation(
    theoretical: Sequence[float],
    sample: Sequence[float],
) -> float | None:
    if len(sample) < 2:
        return None
    mean_theory = arithmetic_mean(theoretical)
    mean_sample = arithmetic_mean(sample)
    theory_ss = math.fsum((value - mean_theory) ** 2 for value in theoretical)
    sample_ss = math.fsum((value - mean_sample) ** 2 for value in sample)
    if theory_ss == 0.0 or sample_ss == 0.0:
        return None
    product = math.fsum(
        (left - mean_theory) * (right - mean_sample)
        for left, right in zip(theoretical, sample, strict=True)
    )
    return product / math.sqrt(theory_ss * sample_ss)


def _quartile_line(
    sample: Sequence[float],
    theoretical: Sequence[float],
) -> tuple[float | None, float | None, float | None]:
    if len(sample) < 2:
        return None, None, None
    sample_low = linear_quantile(sample, 0.25)
    sample_high = linear_quantile(sample, 0.75)
    theory_low = linear_quantile(theoretical, 0.25)
    theory_high = linear_quantile(theoretical, 0.75)
    if theory_high == theory_low:
        return None, None, None
    slope = (sample_high - sample_low) / (theory_high - theory_low)
    intercept = sample_low - slope * theory_low
    residual = max(
        abs(observed - (intercept + slope * expected))
        for observed, expected in zip(sample, theoretical, strict=True)
    )
    return slope, intercept, residual
