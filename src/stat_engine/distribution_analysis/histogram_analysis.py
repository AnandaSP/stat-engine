"""Histogram counts and densities for one numeric sample.

Bin width follows Freedman-Diaconis,

    width = 2 * IQR * n^(-1/3),

where the IQR is the type 7 linear quartile difference. The number of bins
is the smallest integer that covers the sample range. When the IQR is 0 and
the range is not, the bin count falls back to Sturges' rule,

    bins = ceil(log2(n) + 1).

The count is capped at 512. A constant sample has one bin of width 0 and no
density. Densities are counts divided by ``n * width``, so they integrate to
1 when the width is positive.

The histogram describes the sample. It does not select a distribution.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    parse_numeric_sample,
    require_missing_policy,
)
from stat_engine.descriptive.quantile import linear_quantile
from stat_engine.distribution_analysis._analysis import distribution_result

_MAX_BINS = 512


class HistogramAnalysis(Algorithm[Sequence[object], AnalysisResult]):
    """Bin counts and densities of a one-dimensional numeric sample.

    ``metadata["evidence"]`` holds ``bin_rule``, ``bin_edges``, ``counts``,
    and ``densities``. ``identifies_distribution`` is false.
    """

    name = "histogram_analysis"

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
        """Return histogram evidence for a validated sample."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        evidence, limitations = _histogram(values)
        return distribution_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            evidence=evidence,
            limitations=limitations,
        )


def _histogram(
    values: Sequence[int | float],
) -> tuple[dict[str, object], tuple[str, ...]]:
    ordered = sorted(float(value) for value in values)
    minimum = ordered[0]
    maximum = ordered[-1]
    count = len(ordered)
    limitations: list[str] = []
    if maximum == minimum:
        limitations.append("All observations are equal, so the bin width is 0.")
        return (
            {
                "bin_rule": "degenerate",
                "bin_edges": (minimum, maximum),
                "counts": (count,),
                "densities": None,
                "bin_count": 1,
                "minimum": minimum,
                "maximum": maximum,
            },
            tuple(limitations),
        )

    quartile_width = linear_quantile(ordered, 0.75) - linear_quantile(ordered, 0.25)
    if quartile_width > 0.0:
        rule = "freedman_diaconis"
        width = 2.0 * quartile_width * (count ** (-1.0 / 3.0))
        bin_count = max(1, math.ceil((maximum - minimum) / width))
    else:
        rule = "sturges"
        bin_count = max(1, math.ceil(math.log2(count) + 1.0))
        limitations.append(
            "The interquartile range is 0, so the bin count uses Sturges' rule."
        )
    if bin_count > _MAX_BINS:
        bin_count = _MAX_BINS
        limitations.append("The bin count was capped at 512.")
    edges = _edges(minimum, maximum, bin_count)
    counts = _counts(ordered, edges)
    width = (maximum - minimum) / bin_count
    densities = tuple(item / (count * width) for item in counts)
    return (
        {
            "bin_rule": rule,
            "bin_edges": edges,
            "counts": counts,
            "densities": densities,
            "bin_count": bin_count,
            "minimum": minimum,
            "maximum": maximum,
        },
        tuple(limitations),
    )


def _edges(start: float, stop: float, bin_count: int) -> tuple[float, ...]:
    width = (stop - start) / bin_count
    edges = [start + index * width for index in range(bin_count)]
    edges.append(stop)
    return tuple(edges)


def _counts(
    ordered: Sequence[float],
    edges: Sequence[float],
) -> tuple[int, ...]:
    bin_count = len(edges) - 1
    counts = [0] * bin_count
    width = (edges[-1] - edges[0]) / bin_count
    for value in ordered:
        if value == edges[-1]:
            index = bin_count - 1
        else:
            index = int((value - edges[0]) / width)
            if index < 0:
                index = 0
            elif index >= bin_count:
                index = bin_count - 1
        counts[index] += 1
    return tuple(counts)
