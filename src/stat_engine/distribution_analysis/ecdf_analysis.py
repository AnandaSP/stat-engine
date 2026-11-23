"""Empirical cumulative distribution function of one numeric sample.

At each distinct sample value x, the right-continuous ECDF is

    F_n(x) = (number of observations <= x) / n.

Repeated values produce one step. The result is the step locations and
heights. It is not a comparison with a named distribution.
"""

from __future__ import annotations

from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    parse_numeric_sample,
    require_missing_policy,
)
from stat_engine.distribution_analysis._analysis import distribution_result


class ECDFAnalysis(Algorithm[Sequence[object], AnalysisResult]):
    """Right-continuous empirical distribution function.

    ``metadata["evidence"]`` holds the distinct values, cumulative counts,
    and cumulative proportions. ``identifies_distribution`` is false.
    """

    name = "ecdf_analysis"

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
        """Return the ECDF steps of a validated sample."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        return distribution_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            evidence=_ecdf(values),
        )


def _ecdf(values: Sequence[int | float]) -> dict[str, object]:
    ordered = sorted(float(value) for value in values)
    distinct: list[float] = []
    cumulative: list[int] = []
    for value in ordered:
        if distinct and value == distinct[-1]:
            cumulative[-1] += 1
        else:
            distinct.append(value)
            previous = cumulative[-1] if cumulative else 0
            cumulative.append(previous + 1)
    count = len(ordered)
    proportions = tuple(item / count for item in cumulative)
    return {
        "definition": "right_continuous",
        "values": tuple(distinct),
        "cumulative_counts": tuple(cumulative),
        "cumulative_proportions": proportions,
    }
