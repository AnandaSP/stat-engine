"""Sample and population variance.

Let m be the arithmetic mean and n the number of observations used. The
sum of squared deviations is

    SSD = (x_1 - m)^2 + ... + (x_n - m)^2

Population variance divides by n:

    sigma^2 = SSD / n

Sample variance divides by n - 1:

    s^2 = SSD / (n - 1)

Sample variance is the default. It needs at least two observations.
Population variance is defined for one observation and is then 0.

Integer samples use the exact integer identity

    n * SSD = n * sum(x_i^2) - (sum x_i)^2

and divide once. Floating-point samples use Welford's one-pass update,
which keeps a running mean and a running SSD so a large common level does
not cancel before the deviations are formed.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import StatEngineError, ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    _finite,
    numeric_result,
    parse_numeric_sample,
    require_missing_policy,
    sum_squared_deviations,
)


class VarianceKind(Enum):
    """Which divisor the variance uses."""

    SAMPLE = "sample"
    POPULATION = "population"


class Variance(Algorithm[Sequence[object], AnalysisResult]):
    """Variance of a one-dimensional numeric sample.

    ``metadata["variance"]`` is the value. ``metadata["variance_kind"]`` is
    ``"sample"`` or ``"population"``, and ``metadata["divisor"]`` is n - 1
    or n. NumPy's ``var`` defaults to the population divisor; this class
    defaults to the sample divisor.
    """

    name = "variance"

    def __init__(
        self,
        *,
        kind: VarianceKind = VarianceKind.SAMPLE,
        missing: MissingValuePolicy = MissingValuePolicy.ERROR,
    ) -> None:
        self.kind = _require_kind(kind)
        self.missing = require_missing_policy(missing)

    def validate(self, data: Sequence[object]) -> None:
        """Raise ``ValidationError`` when ``data`` cannot be used for this divisor."""
        values, _missing_count = parse_numeric_sample(data, missing=self.missing)
        _require_count(len(values), kind=self.kind)

    def execute(self, data: Sequence[object]) -> AnalysisResult:
        """Return the selected variance of a validated sample."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        value, divisor = calculate_variance(values, kind=self.kind)
        return numeric_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            statistics={
                "variance": value,
                "variance_kind": self.kind.value,
                "divisor": divisor,
            },
        )


def calculate_variance(
    values: Sequence[int | float],
    *,
    kind: VarianceKind,
) -> tuple[float, int]:
    """Return ``(variance, divisor)`` for ``values``."""
    count = len(values)
    _require_count(count, kind=kind)
    if all(isinstance(value, int) for value in values):
        variance = _integer_variance(values, kind=kind)
    else:
        divisor = count - 1 if kind is VarianceKind.SAMPLE else count
        variance = _finite(
            sum_squared_deviations(values) / divisor,
            statistic="variance",
        )
    divisor = count - 1 if kind is VarianceKind.SAMPLE else count
    return variance, divisor


def _integer_variance(
    values: Sequence[int | float],
    *,
    kind: VarianceKind,
) -> float:
    count = len(values)
    total = 0
    sum_squares = 0
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise StatEngineError("integer variance received a non-integer")
        total += value
        sum_squares += value * value
    numerator = count * sum_squares - total * total
    if numerator < 0:
        raise StatEngineError("variance computation produced a negative sum of squares")
    if kind is VarianceKind.SAMPLE:
        denominator = count * (count - 1)
    else:
        denominator = count * count
    try:
        variance = numerator / denominator
    except OverflowError as exc:
        raise StatEngineError(
            "variance is too large to represent as a finite float"
        ) from exc
    return _finite(variance, statistic="variance")


def _require_kind(kind: object) -> VarianceKind:
    if not isinstance(kind, VarianceKind):
        raise ValidationError("kind must be a VarianceKind", field="kind")
    return kind


def _require_count(count: int, *, kind: VarianceKind) -> None:
    if kind is VarianceKind.SAMPLE and count < 2:
        raise ValidationError(
            "sample variance requires at least 2 observations",
            field="data",
        )
    if count < 1:
        raise ValidationError("variance requires at least 1 observation", field="data")
