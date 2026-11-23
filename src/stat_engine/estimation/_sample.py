"""Numeric sample parsing for estimation procedures."""

from __future__ import annotations

from stat_engine.core.errors import ValidationError
from stat_engine.descriptive._numeric import MissingValuePolicy, parse_numeric_sample


def require_numeric_sample(
    data: object,
    *,
    min_size: int = 1,
    field: str = "data",
) -> tuple[list[float], int]:
    if data is None:
        raise ValidationError(f"{field} is required", field=field)
    values, missing = parse_numeric_sample(data, missing=MissingValuePolicy.OMIT)
    converted = [float(value) for value in values]
    if len(converted) < min_size:
        raise ValidationError(
            f"{field} must contain at least {min_size} observed numbers",
            field=field,
        )
    return converted, missing


def require_two_samples(
    first: object,
    second: object,
    *,
    min_size: int = 1,
) -> tuple[list[float], list[float]]:
    left, _ = require_numeric_sample(first, min_size=min_size, field="first")
    right, _ = require_numeric_sample(second, min_size=min_size, field="second")
    return left, right


def require_bernoulli_sample(data: object) -> tuple[list[int], int]:
    values, missing = require_numeric_sample(data, min_size=1)
    binary: list[int] = []
    for value in values:
        if value not in (0.0, 1.0):
            raise ValidationError(
                "Bernoulli estimation requires values in {0, 1}",
                field="data",
            )
        binary.append(int(value))
    return binary, missing
