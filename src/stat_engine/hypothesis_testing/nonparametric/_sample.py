"""Input parsing for nonparametric tests."""

from __future__ import annotations

from stat_engine.core.errors import ValidationError
from stat_engine.estimation._sample import require_numeric_sample


def require_paired_samples(
    first: object,
    second: object,
    *,
    min_size: int = 1,
) -> tuple[list[float], list[float], int]:
    """Return paired numeric samples of equal length and total missing count."""
    left, missing_left = require_numeric_sample(
        first,
        min_size=min_size,
        field="first",
    )
    right, missing_right = require_numeric_sample(
        second,
        min_size=min_size,
        field="second",
    )
    if len(left) != len(right):
        raise ValidationError(
            "paired samples must have the same length",
            field="data",
        )
    return left, right, missing_left + missing_right


def require_grouped_samples(
    data: object,
    *,
    min_groups: int,
    min_size: int = 1,
    field: str = "data",
) -> tuple[list[list[float]], int]:
    if not isinstance(data, tuple) or len(data) < min_groups:
        raise ValidationError(
            f"{field} must be a tuple of at least {min_groups} samples",
            field=field,
        )
    groups: list[list[float]] = []
    missing = 0
    for index, sample in enumerate(data):
        values, missing_count = require_numeric_sample(
            sample,
            min_size=min_size,
            field=f"{field}[{index}]",
        )
        groups.append(values)
        missing += missing_count
    return groups, missing


def require_equal_length_groups(
    data: object,
    *,
    min_groups: int,
    min_size: int = 1,
    field: str = "data",
) -> tuple[list[list[float]], int]:
    groups, missing = require_grouped_samples(
        data,
        min_groups=min_groups,
        min_size=min_size,
        field=field,
    )
    expected = len(groups[0])
    for index, group in enumerate(groups[1:], start=1):
        if len(group) != expected:
            raise ValidationError(
                "related samples must have equal length",
                field=f"{field}[{index}]",
            )
    return groups, missing