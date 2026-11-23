"""Copy a DataFrame-like table for missing-data algorithms.

The copy is the only table these algorithms read or write. Blank strings are
missing only when the caller selects that policy. ``None``, NaN, and pandas
``NA`` / ``NaT`` are always missing.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast

from stat_engine.core.errors import ValidationError
from stat_engine.profiling._table import column_names, is_missing


class BlankStringPolicy(Enum):
    """Whether a blank string counts as missing.

    ``MISSING`` treats whitespace-only strings as missing. ``KEEP`` leaves
    them as observed text.
    """

    MISSING = "missing"
    KEEP = "keep"


@dataclass(frozen=True)
class FrameCopy:
    """Column-major copy of a frame.

    ``columns`` is aligned with ``names``. Each column has one entry per row.
    """

    names: tuple[str, ...]
    columns: tuple[tuple[object, ...], ...]
    row_count: int


def require_blank_policy(policy: object) -> BlankStringPolicy:
    """Return ``policy`` when it is a :class:`BlankStringPolicy`."""
    if not isinstance(policy, BlankStringPolicy):
        raise ValidationError(
            "blanks must be a BlankStringPolicy",
            field="blanks",
        )
    return policy


def read_frame(data: object, *, blanks: BlankStringPolicy) -> FrameCopy:
    """Return an independent copy of a DataFrame-like object."""
    names = column_names(data)
    columns: list[tuple[object, ...]] = []
    row_count: int | None = None
    for name in names:
        series = cast(Any, data)[name]
        raw = _series_values(series, column=name)
        values = tuple(_cell(value, blanks=blanks) for value in raw)
        if row_count is None:
            row_count = len(values)
        elif len(values) != row_count:
            raise ValidationError(
                "columns must have the same number of rows",
                field=name,
            )
        columns.append(values)
    return FrameCopy(
        names=names,
        columns=tuple(columns),
        row_count=0 if row_count is None else row_count,
    )


def selected_names(
    frame: FrameCopy,
    columns: Sequence[str] | None,
) -> tuple[str, ...]:
    """Return the columns a transform will consider.

    ``None`` means every column, in frame order. An explicit sequence must
    name existing columns once each.
    """
    if columns is None:
        return frame.names
    if isinstance(columns, str) or not isinstance(columns, Sequence):
        raise ValidationError(
            "columns must be a sequence of column names",
            field="columns",
        )
    if len(columns) == 0:
        raise ValidationError(
            "columns must contain at least one name",
            field="columns",
        )
    chosen: list[str] = []
    for index, name in enumerate(columns):
        if not isinstance(name, str) or name == "":
            raise ValidationError(
                "columns must contain non-empty strings",
                field=f"columns[{index}]",
            )
        if name not in frame.names:
            raise ValidationError(
                f"column {name!r} is not in the frame",
                field=f"columns[{index}]",
            )
        if name in chosen:
            raise ValidationError(
                f"column {name!r} is repeated",
                field=f"columns[{index}]",
            )
        chosen.append(name)
    return tuple(chosen)


def is_number(value: object) -> bool:
    """Return whether a non-missing value is a real number.

    Booleans are not numbers.
    """
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return False
    if isinstance(value, numbers.Integral):
        return True
    if isinstance(value, numbers.Real):
        try:
            number = float(value)
        except OverflowError:
            return False
        return math.isfinite(number)
    return False


def numeric_column(values: tuple[object, ...]) -> bool:
    """Return whether every observed value in ``values`` is numeric."""
    observed = [value for value in values if not is_missing(value)]
    return bool(observed) and all(is_number(value) for value in observed)


def observed_numbers(values: tuple[object, ...]) -> list[int | float]:
    """Return the observed numbers in ``values``."""
    numbers_only: list[int | float] = []
    for value in values:
        if is_missing(value) or not is_number(value):
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, numbers.Integral):
            numbers_only.append(int(value))
        else:
            numbers_only.append(float(cast(numbers.Real, value)))
    return numbers_only


def missing_flags(values: Sequence[object]) -> tuple[bool, ...]:
    """Return a missingness indicator for each row."""
    return tuple(is_missing(value) for value in values)


def missing_cells(frame: FrameCopy) -> int:
    """Return the number of missing cells in ``frame``."""
    return sum(sum(missing_flags(column)) for column in frame.columns)


def _series_values(series: object, *, column: str) -> list[object]:
    if hasattr(series, "tolist"):
        raw = series.tolist()
    elif isinstance(series, Sequence) and not isinstance(series, (str, bytes)):
        raw = list(series)
    else:
        raise ValidationError(
            f"column {column!r} is not a one-dimensional series",
            field=column,
        )
    if not isinstance(raw, list):
        raw = list(raw)
    return raw


def _cell(value: object, *, blanks: BlankStringPolicy) -> object:
    if (
        blanks is BlankStringPolicy.MISSING
        and isinstance(value, str)
        and value.strip() == ""
    ):
        return None
    if is_missing(value):
        return None
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return bool(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    return value
