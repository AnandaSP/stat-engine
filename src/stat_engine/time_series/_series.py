"""Time-series sample validation."""

from __future__ import annotations

from stat_engine.core.errors import ValidationError
from stat_engine.descriptive._numeric import MissingValuePolicy, parse_numeric_sample


def require_time_series(
    data: object,
    *,
    min_size: int = 3,
    field: str = "data",
) -> tuple[list[float], int]:
    """Return a finite numeric series in input order."""
    if data is None:
        raise ValidationError(f"{field} is required", field=field)
    values, missing = parse_numeric_sample(
        data,
        missing=MissingValuePolicy.OMIT,
    )
    converted = [float(value) for value in values]
    if len(converted) < min_size:
        raise ValidationError(
            f"{field} must contain at least {min_size} observed values",
            field=field,
        )
    if max(converted) == min(converted):
        raise ValidationError(f"{field} must not be constant", field=field)
    return converted, missing


def require_positive_int(value: object, *, field: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{field} must be an integer", field=field)
    if value < minimum:
        raise ValidationError(
            f"{field} must be at least {minimum}",
            field=field,
        )
    return value