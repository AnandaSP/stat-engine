"""Shared category checks for tables and the mode.

These helpers are not algorithms.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from stat_engine.core.errors import ValidationError
from stat_engine.descriptive._numeric import MissingValuePolicy


def parse_categories(
    data: object,
    *,
    missing: MissingValuePolicy,
    field: str = "data",
) -> tuple[list[object], int]:
    """Return categories and how many missing observations were omitted."""
    if data is None:
        raise ValidationError(f"{field} is required", field=field)
    if isinstance(data, (str, bytes, bytearray)) or not isinstance(data, Sequence):
        raise ValidationError(
            f"{field} must be a sequence of categories",
            field=field,
        )
    if len(data) == 0:
        raise ValidationError(f"{field} must contain at least one value", field=field)

    values: list[object] = []
    missing_count = 0
    for index, value in enumerate(data):
        if _is_missing(value):
            if missing is MissingValuePolicy.ERROR:
                raise ValidationError(
                    f"{field}[{index}] is missing",
                    field=f"{field}[{index}]",
                )
            missing_count += 1
            continue
        _require_category(value, field=f"{field}[{index}]")
        values.append(value)
    if not values:
        raise ValidationError(
            f"{field} contains no values after omitting missing values",
            field=field,
        )
    return values, missing_count


def frequency_pairs(values: Sequence[object]) -> list[tuple[object, int]]:
    """Return categories and counts, sorted by category."""
    counts: list[tuple[_CategoryKey, object, int]] = []
    index_by_key: dict[_CategoryKey, int] = {}
    for value in values:
        key = category_key(value)
        found = index_by_key.get(key)
        if found is None:
            index_by_key[key] = len(counts)
            counts.append((key, value, 1))
            continue
        stored_key, stored_value, count = counts[found]
        counts[found] = (stored_key, stored_value, count + 1)
    counts.sort(key=lambda item: _sort_key(item[1]))
    return [(value, count) for _, value, count in counts]


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    return isinstance(value, float) and math.isnan(value)


def _require_category(value: object, *, field: str) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, float) and not math.isfinite(value):
        raise ValidationError(f"{field} must be finite", field=field)
    if isinstance(value, (int, float, str)):
        return
    raise ValidationError(
        f"{field} must be a bool, real number, or string",
        field=field,
    )


_CategoryKey = tuple[object, ...]


def _sort_key(value: object) -> tuple[int, object, int]:
    if isinstance(value, bool):
        return (0, int(value), 0)
    if isinstance(value, int):
        return (1, value, 0)
    if isinstance(value, float):
        number = 0.0 if value == 0.0 else value
        return (1, number, 1)
    if isinstance(value, str):
        return (2, value, 0)
    return (3, str(type(value)), 0)


def category_key(value: object) -> _CategoryKey:
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        number = 0.0 if value == 0.0 else value
        return ("float", number)
    if isinstance(value, str):
        return ("str", value)
    raise ValidationError("unsupported category", field="data")
