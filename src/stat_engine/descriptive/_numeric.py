"""Shared numeric-sample checks and summation helpers.

These helpers are not algorithms. Descriptive algorithms use them so sample
validation and the arithmetic mean stay consistent.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from enum import Enum

from stat_engine.core.errors import StatEngineError, ValidationError
from stat_engine.core.results import AnalysisResult


class MissingValuePolicy(Enum):
    """How a descriptive algorithm treats ``None`` and NaN.

    ``ERROR`` rejects the dataset. ``OMIT`` drops those observations and
    records how many were removed. Infinity is never treated as missing.
    """

    ERROR = "error"
    OMIT = "omit"


def require_missing_policy(missing: object) -> MissingValuePolicy:
    """Return ``missing`` when it is a :class:`MissingValuePolicy`."""
    if not isinstance(missing, MissingValuePolicy):
        raise ValidationError(
            "missing must be a MissingValuePolicy",
            field="missing",
        )
    return missing


def missing_warnings(missing_count: int) -> tuple[str, ...]:
    """Warning text used when observations were omitted."""
    if missing_count <= 0:
        return ()
    noun = "value" if missing_count == 1 else "values"
    return (f"Omitted {missing_count} missing {noun}.",)


def numeric_result(
    algorithm_name: str,
    *,
    count: int,
    missing_count: int,
    missing: MissingValuePolicy,
    statistics: Mapping[str, object],
    warnings: Sequence[str] = (),
) -> AnalysisResult:
    """Build a result with the common sample fields used by descriptive algorithms."""
    metadata: dict[str, object] = dict(statistics)
    metadata["sample_size"] = count
    metadata["missing_count"] = missing_count
    metadata["missing_policy"] = missing.value
    return AnalysisResult(
        algorithm_name=algorithm_name,
        warnings=(*missing_warnings(missing_count), *warnings),
        metadata=metadata,
    )


def parse_numeric_sample(
    data: object,
    *,
    missing: MissingValuePolicy,
) -> tuple[list[int | float], int]:
    """Return finite real numbers and how many missing values were omitted."""
    if data is None:
        raise ValidationError("data is required", field="data")
    if isinstance(data, (str, bytes, bytearray)) or not isinstance(data, Sequence):
        raise ValidationError(
            "data must be a one-dimensional sequence of real numbers",
            field="data",
        )
    if len(data) == 0:
        raise ValidationError("data must contain at least one value", field="data")

    values: list[int | float] = []
    missing_count = 0
    for index, value in enumerate(data):
        if _is_missing(value):
            if missing is MissingValuePolicy.ERROR:
                raise ValidationError(
                    f"data[{index}] is missing",
                    field=f"data[{index}]",
                )
            missing_count += 1
            continue
        if isinstance(value, (list, tuple)):
            raise ValidationError(
                "data must be one-dimensional",
                field=f"data[{index}]",
            )
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError(
                f"data[{index}] must be a real number",
                field=f"data[{index}]",
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ValidationError(
                f"data[{index}] must be finite",
                field=f"data[{index}]",
            )
        values.append(value)

    if not values:
        raise ValidationError(
            "data contains no numeric values after omitting missing values",
            field="data",
        )
    return values, missing_count


def arithmetic_mean(values: Sequence[int | float]) -> float:
    """Return the arithmetic mean of a non-empty numeric sample.

    Integers are summed exactly and divided once. Floats use scaled
    Neumaier summation. See :mod:`stat_engine.descriptive.mean`.
    """
    total = 0
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            return _scaled_neumaier_mean(values)
        total += value
    try:
        mean = total / len(values)
    except OverflowError as exc:
        raise StatEngineError(
            "mean is too large to represent as a finite float"
        ) from exc
    return _finite(mean, statistic="mean")


def sum_squared_deviations(values: Sequence[int | float]) -> float:
    """Return the sum of squared deviations from the arithmetic mean."""
    if all(isinstance(value, int) for value in values):
        return _integer_sum_squared_deviations(values)
    return _welford_sum_squared_deviations(values)


def central_moment(values: Sequence[int | float], order: int) -> float:
    """Return the biased central moment of ``order``, divided by n.

    The center is :func:`arithmetic_mean`. Powers of the deviations are
    summed with Neumaier summation.
    """
    center = arithmetic_mean(values)
    total = neumaier_sum((float(value) - center) ** order for value in values)
    return _finite(total / len(values), statistic=f"moment of order {order}")


def neumaier_sum(values: Iterable[float]) -> float:
    """Sum floats with Neumaier's compensated summation."""
    total = 0.0
    compensation = 0.0
    for value in values:
        added = total + value
        if abs(total) >= abs(value):
            compensation += (total - added) + value
        else:
            compensation += (value - added) + total
        total = added
    return total + compensation


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    return isinstance(value, float) and math.isnan(value)


def _finite(value: float, *, statistic: str) -> float:
    if not math.isfinite(value):
        raise StatEngineError(
            f"{statistic} is too large to represent as a finite float"
        )
    return float(value)


def _scaled_neumaier_mean(values: Sequence[int | float]) -> float:
    floats = [float(value) for value in values]
    scale = max(abs(value) for value in floats)
    if scale == 0.0:
        return 0.0
    total = neumaier_sum(value / scale for value in floats)
    return _finite(scale * (total / len(floats)), statistic="mean")


def _integer_sum_squared_deviations(values: Sequence[int | float]) -> float:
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
    ssd = numerator // count
    return _finite(float(ssd), statistic="variance")


def _welford_sum_squared_deviations(values: Sequence[int | float]) -> float:
    count = 0
    mean = 0.0
    sum_squares = 0.0
    for value in values:
        count += 1
        number = float(value)
        delta = number - mean
        mean += delta / count
        sum_squares += delta * (number - mean)
    if sum_squares < 0.0:
        sum_squares = 0.0
    return sum_squares
