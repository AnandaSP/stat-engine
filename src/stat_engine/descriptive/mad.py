"""Median absolute deviation.

Let m be the sample median. The median absolute deviation is

    MAD = median(|x_1 - m|, ..., |x_n - m|)

Both medians use the Hyndman-Fan type 7 definition at probability 1/2.
This is the raw MAD. It is not multiplied by the normal-consistency
constant 1.4826.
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


class MAD(Algorithm[Sequence[object], AnalysisResult]):
    """Median absolute deviation of a one-dimensional numeric sample.

    ``metadata["mad"]`` is the unscaled MAD.
    """

    name = "mad"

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
        """Return the raw MAD of a sample that has already been validated."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        return numeric_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            statistics={
                "mad": median_absolute_deviation(values),
                "method": QUANTILE_METHOD,
            },
        )


def median_absolute_deviation(values: Sequence[int | float]) -> float:
    """Return the raw median absolute deviation of ``values``."""
    center = linear_quantile(values, 0.5)
    deviations = [abs(float(value) - center) for value in values]
    return linear_quantile(deviations, 0.5)
