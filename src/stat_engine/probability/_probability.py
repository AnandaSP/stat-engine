"""Shared checks for probabilities and real numbers.

Event algorithms and discrete distributions both reject Booleans, non-finite
numbers, and probabilities outside the unit interval. Distribution algorithms
also require a probability vector to sum to one. The absolute tolerance below
is the one place that band is defined.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from stat_engine.core.errors import ValidationError

PROBABILITY_TOLERANCE = 1e-12


def require_tolerance(tolerance: object) -> float:
    """Return an absolute comparison tolerance on the probability scale."""
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise ValidationError("tolerance must be a real number", field="tolerance")
    if isinstance(tolerance, float) and not math.isfinite(tolerance):
        raise ValidationError("tolerance must be finite", field="tolerance")
    if not 0.0 <= float(tolerance) <= 1.0:
        raise ValidationError(
            "tolerance must be between 0 and 1",
            field="tolerance",
        )
    return float(tolerance)


def require_real(value: object, *, field: str) -> int | float:
    """Return a finite real, preserving integers that fit in a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} must be a real number", field=field)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError(f"{field} must be finite", field=field)
        return value
    try:
        converted = float(value)
    except OverflowError as exc:
        raise ValidationError(f"{field} must be finite", field=field) from exc
    if not math.isfinite(converted):
        raise ValidationError(f"{field} must be finite", field=field)
    return value


def require_reals(values: object, *, field: str) -> tuple[int | float, ...]:
    """Return a non-empty sequence of finite reals."""
    sequence = _require_sequence(values, field=field, noun="real numbers")
    return tuple(
        require_real(value, field=f"{field}[{index}]")
        for index, value in enumerate(sequence)
    )


def require_probability(value: object, *, field: str) -> float:
    """Return a finite probability in the closed unit interval."""
    number = require_real(value, field=field)
    if number < 0.0 or number > 1.0:
        raise ValidationError(
            f"{field} must be between 0 and 1",
            field=field,
        )
    return float(number)


def require_probabilities(values: object, *, field: str) -> tuple[float, ...]:
    """Return a non-empty sequence of probabilities, without a sum check."""
    sequence = _require_sequence(values, field=field, noun="probabilities")
    return tuple(
        require_probability(value, field=f"{field}[{index}]")
        for index, value in enumerate(sequence)
    )


def require_total_probability(
    probabilities: Sequence[float],
    *,
    field: str = "probabilities",
) -> None:
    """Require ``probabilities`` to sum to 1 within :data:`PROBABILITY_TOLERANCE`."""
    total = math.fsum(probabilities)
    if abs(total - 1.0) > PROBABILITY_TOLERANCE:
        raise ValidationError("probabilities must sum to 1", field=field)


def exceeds(value: float, limit: float) -> bool:
    """Return whether ``value`` is above ``limit`` by more than the tolerance."""
    return value - limit > PROBABILITY_TOLERANCE


def falls_short(value: float, limit: float) -> bool:
    """Return whether ``value`` is below ``limit`` by more than the tolerance."""
    return limit - value > PROBABILITY_TOLERANCE


def _require_sequence(values: object, *, field: str, noun: str) -> Sequence[object]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise ValidationError(
            f"{field} must be a sequence of {noun}",
            field=field,
        )
    if len(values) == 0:
        raise ValidationError(
            f"{field} must contain at least one value",
            field=field,
        )
    return values
