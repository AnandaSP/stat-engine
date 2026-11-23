"""Read a DataFrame-like table without importing pandas.

A frame has ``columns``, ``__len__``, and ``__getitem__``. Column labels must
be unique strings. Blank strings are treated as missing for type checks and
counted separately. The frame itself is not modified.
"""

from __future__ import annotations

import datetime
import math
import numbers
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

from stat_engine.core.errors import ValidationError

WEAK_NAME_BONUS = 0.08


@dataclass(frozen=True)
class ColumnSample:
    """One column copied out of a frame.

    ``values`` keeps one entry per row. Blank strings are stored as ``None``.
    """

    name: str
    position: int
    values: tuple[object, ...]
    row_count: int
    blank_count: int


def require_column_name(column: object) -> str:
    """Return ``column`` when it is a non-empty string."""
    if not isinstance(column, str) or column == "":
        raise ValidationError(
            "column must be a non-empty string",
            field="column",
        )
    return column


def column_names(data: object) -> tuple[str, ...]:
    """Return the column labels of a DataFrame-like object."""
    return _labels(_require_frame(data))


def column_sample(data: object, column: str) -> ColumnSample:
    """Copy one named column from a DataFrame-like object."""
    frame = _require_frame(data)
    labels = _labels(frame)
    if column not in labels:
        raise ValidationError(
            f"column {column!r} is not in the frame",
            field="column",
        )
    series = cast(Any, frame)[column]
    if hasattr(series, "tolist"):
        raw = series.tolist()
    elif isinstance(series, Sequence) and not isinstance(series, (str, bytes)):
        raw = list(series)
    else:
        raise ValidationError(
            f"column {column!r} is not a one-dimensional series",
            field="column",
        )
    values: list[object] = []
    blank_count = 0
    for value in raw:
        if isinstance(value, str) and value.strip() == "":
            blank_count += 1
            values.append(None)
        else:
            values.append(value)
    return ColumnSample(
        name=column,
        position=labels.index(column),
        values=tuple(values),
        row_count=len(values),
        blank_count=blank_count,
    )


def is_missing(value: object) -> bool:
    """Return whether ``value`` is empty for profiling.

    ``None``, NaN, and pandas ``NA`` / ``NaT`` are missing. Blank strings are
    converted before this check.
    """
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return type(value).__name__ in {"NAType", "NaTType"}


def observed(sample: ColumnSample) -> tuple[object, ...]:
    """Return the non-missing values of ``sample``."""
    return tuple(value for value in sample.values if not is_missing(value))


def name_has_hint(name: str, hints: frozenset[str]) -> bool:
    """Return whether a column name token matches a hint.

    Matching uses whole tokens split on non-letters. ``customer_id`` matches
    ``id``. ``valid`` does not. This is weak evidence for a semantic type.
    """
    parts = [part for part in re.split(r"[^a-z0-9]+", name.lower()) if part]
    if not parts:
        return False
    return any(part in hints for part in parts)


def name_bonus(name: str, hints: frozenset[str]) -> float:
    """Return a small bonus when the column name matches ``hints``."""
    if name_has_hint(name, hints):
        return WEAK_NAME_BONUS
    return 0.0


def preview(values: Sequence[object], limit: int = 5) -> tuple[str, ...]:
    """Return up to ``limit`` distinct display values."""
    seen: list[str] = []
    for value in values:
        text = _display(value)
        if text not in seen:
            seen.append(text)
        if len(seen) == limit:
            break
    return tuple(seen)


def value_kind(value: object) -> str:
    """Return the storage kind of one non-missing value."""
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return "boolean"
    if isinstance(value, numbers.Integral):
        return "int"
    if isinstance(value, numbers.Real):
        return "float"
    if isinstance(value, datetime.datetime) or isinstance(value, datetime.date):
        return "datetime"
    if isinstance(value, datetime.timedelta):
        return "timedelta"
    if isinstance(value, str):
        return "string"
    return "other"


def _display(value: object) -> str:
    if isinstance(value, datetime.datetime):
        return value.isoformat()
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, datetime.timedelta):
        return str(value)
    return str(value)


def _require_frame(data: object) -> object:
    if data is None or isinstance(data, (str, bytes, Sequence)):
        raise ValidationError("data must be a DataFrame", field="data")
    columns = getattr(data, "columns", None)
    if columns is None or not hasattr(data, "__getitem__"):
        raise ValidationError("data must be a DataFrame", field="data")
    return data


def _labels(frame: object) -> tuple[str, ...]:
    raw = cast(Any, frame).columns
    labels = tuple(raw)
    if not labels:
        raise ValidationError("data must contain at least one column", field="data")
    names: list[str] = []
    for index, label in enumerate(labels):
        if not isinstance(label, str) or label == "":
            raise ValidationError(
                f"column label {index} must be a non-empty string",
                field=f"columns[{index}]",
            )
        names.append(label)
    if len(set(names)) != len(names):
        raise ValidationError("column names must be unique", field="columns")
    return tuple(names)
