"""Quantiles by Hyndman-Fan type 7 linear interpolation.

Let x_(0) <= ... <= x_(n-1) be the sorted sample, using zero-based order
statistics. For a probability p in [0, 1], the position on that index scale is

    h = (n - 1) * p

Let j = floor(h) and g = h - j. The quantile is

    Q(p) = (1 - g) * x_(j) + g * x_(j+1)

When g is 0, this is x_(j). In particular Q(0) is the minimum and Q(1) is
the maximum. h is computed in float64. This is the definition used by
``numpy.quantile`` with its default ``method="linear"``. It is not the
Tukey hinge definition and not ``statistics.quantiles`` with
``method="exclusive"``.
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

QUANTILE_METHOD = "hyndman_fan_type7"


class Quantile(Algorithm[Sequence[object], AnalysisResult]):
    """One linear quantile of a numeric sample.

    The probability is fixed when the algorithm is constructed, for example
    ``Quantile(0.75)``. The value is stored in ``metadata["quantile"]``.
    ``metadata["method"]`` is ``hyndman_fan_type7``.
    """

    name = "quantile"

    def __init__(
        self,
        probability: float,
        *,
        missing: MissingValuePolicy = MissingValuePolicy.ERROR,
    ) -> None:
        self.probability = _require_probability(probability)
        self.missing = require_missing_policy(missing)

    def validate(self, data: Sequence[object]) -> None:
        """Raise ``ValidationError`` when ``data`` is not a usable sample."""
        parse_numeric_sample(data, missing=self.missing)

    def execute(self, data: Sequence[object]) -> AnalysisResult:
        """Return Q(p) for a sample that has already been validated."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        quantile = linear_quantile(values, self.probability)
        return numeric_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            statistics={
                "quantile": quantile,
                "probability": self.probability,
                "method": QUANTILE_METHOD,
            },
        )


def linear_quantile(values: Sequence[int | float], probability: float) -> float:
    """Return the type 7 linear quantile of ``values`` at ``probability``."""
    ordered = sorted(float(value) for value in values)
    count = len(ordered)
    if count == 1:
        return ordered[0]
    position = probability * (count - 1)
    lower = math.floor(position)
    weight = position - lower
    if weight == 0.0 or lower >= count - 1:
        return ordered[lower]
    left = ordered[lower]
    right = ordered[lower + 1]
    return ((1.0 - weight) * left) + (weight * right)


def _require_probability(probability: object) -> float:
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise ValidationError("probability must be a real number", field="probability")
    if not math.isfinite(probability) or not 0.0 <= float(probability) <= 1.0:
        raise ValidationError(
            "probability must be between 0 and 1",
            field="probability",
        )
    return float(probability)
