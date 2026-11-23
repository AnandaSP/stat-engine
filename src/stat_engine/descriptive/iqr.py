"""Interquartile range.

The interquartile range is the distance between the type 7 linear
quartiles defined in :mod:`stat_engine.descriptive.quantile`:

    IQR = Q(0.75) - Q(0.25)

Those quartiles use Hyndman-Fan type 7 interpolation, the same definition
as ``Quantile(0.25)`` and ``Quantile(0.75)``.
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


class IQR(Algorithm[Sequence[object], AnalysisResult]):
    """Interquartile range of a one-dimensional numeric sample.

    ``metadata["iqr"]`` is Q(0.75) - Q(0.25). The quartile values are also
    stored as ``metadata["q1"]`` and ``metadata["q3"]``.
    """

    name = "iqr"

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
        """Return the interquartile range of a validated sample."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        q1, q3, width = interquartile_range(values)
        return numeric_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            statistics={
                "q1": q1,
                "q3": q3,
                "iqr": width,
                "method": QUANTILE_METHOD,
            },
        )


def interquartile_range(values: Sequence[int | float]) -> tuple[float, float, float]:
    """Return ``(Q(0.25), Q(0.75), Q(0.75) - Q(0.25))``."""
    q1 = linear_quantile(values, 0.25)
    q3 = linear_quantile(values, 0.75)
    return q1, q3, q3 - q1
