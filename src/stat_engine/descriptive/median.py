"""Sample median.

The median is the Hyndman-Fan type 7 quantile at probability 1/2. For an
ordered sample x_(0) <= ... <= x_(n-1),

    median = Q(0.5)

with Q defined in :mod:`stat_engine.descriptive.quantile`. When n is odd,
that is the middle order statistic. When n is even, it is the arithmetic
mean of the two central order statistics. The same function is used for
``Quantile(0.5)``, so the two results agree.
"""

from __future__ import annotations

from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    numeric_result,
    parse_numeric_sample,
    require_missing_policy,
)
from stat_engine.descriptive.quantile import QUANTILE_METHOD, linear_quantile


class Median(Algorithm[Sequence[object], AnalysisResult]):
    """Median of a one-dimensional numeric sample.

    The value is stored in ``metadata["median"]``.
    """

    name = "median"

    def __init__(
        self,
        *,
        missing: MissingValuePolicy = MissingValuePolicy.ERROR,
    ) -> None:
        self.missing = require_missing_policy(missing)

    def validate(self, data: Sequence[object]) -> None:
        """Raise ``ValidationError`` when ``data`` is not a usable sample."""
        parse_numeric_sample(data, missing=self.missing)

    def execute(self, data: Sequence[object]) -> AnalysisResult:
        """Return the median of a sample that has already been validated."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        return numeric_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            statistics={
                "median": linear_quantile(values, 0.5),
                "method": QUANTILE_METHOD,
            },
        )
