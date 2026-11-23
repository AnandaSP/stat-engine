"""Moment skewness and the adjusted Fisher-Pearson skewness.

Let m_k be the kth central moment divided by n, using the arithmetic mean
as the center. The moment coefficient of skewness is

    g1 = m_3 / m_2^(3/2)

The adjusted Fisher-Pearson coefficient, for n >= 3, is

    G1 = sqrt(n * (n - 1)) / (n - 2) * g1

Both need at least three observations. Either is undefined when m_2 is 0.
The default is the moment coefficient g1, which matches
``scipy.stats.skew`` with ``bias=True``. ``SkewnessKind.ADJUSTED`` matches
``bias=False``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import Enum

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    _finite,
    central_moment,
    numeric_result,
    parse_numeric_sample,
    require_missing_policy,
)


class SkewnessKind(Enum):
    """Which skewness coefficient to report."""

    MOMENT = "moment"
    ADJUSTED = "adjusted"


class Skewness(Algorithm[Sequence[object], AnalysisResult]):
    """Skewness of a one-dimensional numeric sample.

    ``metadata["skewness"]`` is the coefficient.
    ``metadata["skewness_kind"]`` is ``"moment"`` or ``"adjusted"``.
    """

    name = "skewness"

    def __init__(
        self,
        *,
        kind: SkewnessKind = SkewnessKind.MOMENT,
        missing: MissingValuePolicy = MissingValuePolicy.ERROR,
    ) -> None:
        self.kind = _require_kind(kind)
        self.missing = require_missing_policy(missing)

    def validate(self, data: Sequence[object]) -> None:
        """Raise ``ValidationError`` when skewness is undefined for ``data``."""
        values, _missing_count = parse_numeric_sample(data, missing=self.missing)
        calculate_skewness(values, kind=self.kind)

    def execute(self, data: Sequence[object]) -> AnalysisResult:
        """Return the selected skewness of a validated sample."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        value = calculate_skewness(values, kind=self.kind)
        return numeric_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            statistics={"skewness": value, "skewness_kind": self.kind.value},
        )


def calculate_skewness(values: Sequence[int | float], *, kind: SkewnessKind) -> float:
    """Return g1 or G1 for ``values``."""
    count = len(values)
    if count < 3:
        raise ValidationError(
            "skewness requires at least 3 observations",
            field="data",
        )
    second = central_moment(values, 2)
    third = central_moment(values, 3)
    if second == 0.0:
        raise ValidationError(
            "skewness is undefined when the variance is zero",
            field="data",
        )
    moment_skew = third / (second ** 1.5)
    if kind is SkewnessKind.ADJUSTED:
        correction = math.sqrt(count * (count - 1)) / (count - 2)
        moment_skew *= correction
    return _finite(moment_skew, statistic="skewness")


def _require_kind(kind: object) -> SkewnessKind:
    if not isinstance(kind, SkewnessKind):
        raise ValidationError("kind must be a SkewnessKind", field="kind")
    return kind
