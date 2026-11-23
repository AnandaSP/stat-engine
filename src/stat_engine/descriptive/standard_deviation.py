"""Sample and population standard deviation.

The standard deviation is the non-negative square root of the variance
defined in :mod:`stat_engine.descriptive.variance`:

    s = sqrt(s^2)          for the sample variance
    sigma = sqrt(sigma^2)  for the population variance

This is not an unbiased estimator of the population standard deviation.
The square of the reported standard deviation is the matching variance,
apart from the final square-root rounding.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    numeric_result,
    parse_numeric_sample,
    require_missing_policy,
)
from stat_engine.descriptive.variance import VarianceKind, calculate_variance


class StandardDeviation(Algorithm[Sequence[object], AnalysisResult]):
    """Standard deviation of a one-dimensional numeric sample.

    ``metadata["standard_deviation"]`` is the value.
    ``metadata["variance_kind"]`` says whether the square root was taken of
    the sample or population variance. The default is the sample version.
    """

    name = "standard_deviation"

    def __init__(
        self,
        *,
        kind: VarianceKind = VarianceKind.SAMPLE,
        missing: MissingValuePolicy = MissingValuePolicy.ERROR,
    ) -> None:
        if not isinstance(kind, VarianceKind):
            raise ValidationError("kind must be a VarianceKind", field="kind")
        self.kind = kind
        self.missing = require_missing_policy(missing)

    def validate(self, data: Sequence[object]) -> None:
        """Raise ``ValidationError`` when the selected deviation is undefined."""
        values, _missing_count = parse_numeric_sample(data, missing=self.missing)
        calculate_variance(values, kind=self.kind)

    def execute(self, data: Sequence[object]) -> AnalysisResult:
        """Return the selected standard deviation of a validated sample."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        variance, divisor = calculate_variance(values, kind=self.kind)
        return numeric_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            statistics={
                "standard_deviation": math.sqrt(variance),
                "variance_kind": self.kind.value,
                "divisor": divisor,
            },
        )
