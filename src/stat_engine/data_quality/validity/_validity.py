"""Validity violation records."""

from __future__ import annotations

import datetime
import re
from collections.abc import Sequence
from typing import cast

from stat_engine.core.errors import ValidationError
from stat_engine.data_quality.missing_data._table import is_number
from stat_engine.profiling._table import is_missing

_DATETIME_FORMATS = (
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%d/%m/%Y",
    "%m/%d/%Y",
)


def violation(
    *,
    row_index: int,
    column: str,
    value: object,
    reason: str,
) -> dict[str, object]:
    return {
        "row_index": row_index,
        "column": column,
        "value": value,
        "reason": reason,
    }


def range_violations(
    values: tuple[object, ...],
    *,
    column: str,
    minimum: float | None,
    maximum: float | None,
) -> tuple[dict[str, object], ...]:
    found: list[dict[str, object]] = []
    for index, value in enumerate(values):
        if is_missing(value) or not is_number(value):
            continue
        number = float(cast(int | float, value))
        if minimum is not None and number < minimum:
            found.append(
                violation(
                    row_index=index,
                    column=column,
                    value=value,
                    reason="below_minimum",
                )
            )
        elif maximum is not None and number > maximum:
            found.append(
                violation(
                    row_index=index,
                    column=column,
                    value=value,
                    reason="above_maximum",
                )
            )
    return tuple(found)


def allowed_violations(
    values: tuple[object, ...],
    *,
    column: str,
    allowed: frozenset[object],
) -> tuple[dict[str, object], ...]:
    found: list[dict[str, object]] = []
    for index, value in enumerate(values):
        if is_missing(value):
            continue
        if value not in allowed:
            found.append(
                violation(
                    row_index=index,
                    column=column,
                    value=value,
                    reason="not_allowed",
                )
            )
    return tuple(found)


def regex_violations(
    values: tuple[object, ...],
    *,
    column: str,
    pattern: re.Pattern[str],
) -> tuple[dict[str, object], ...]:
    found: list[dict[str, object]] = []
    for index, value in enumerate(values):
        if is_missing(value) or not isinstance(value, str):
            continue
        if pattern.fullmatch(value) is None:
            found.append(
                violation(
                    row_index=index,
                    column=column,
                    value=value,
                    reason="pattern_mismatch",
                )
            )
    return tuple(found)


def datetime_violations(
    values: tuple[object, ...],
    *,
    column: str,
    formats: Sequence[str],
) -> tuple[dict[str, object], ...]:
    found: list[dict[str, object]] = []
    for index, value in enumerate(values):
        if is_missing(value):
            continue
        if isinstance(value, (datetime.datetime, datetime.date)):
            continue
        if not isinstance(value, str):
            found.append(
                violation(
                    row_index=index,
                    column=column,
                    value=value,
                    reason="not_parseable_datetime",
                )
            )
            continue
        if not any(_matches(value.strip(), fmt) for fmt in formats):
            found.append(
                violation(
                    row_index=index,
                    column=column,
                    value=value,
                    reason="not_parseable_datetime",
                )
            )
    return tuple(found)


def require_regex(pattern: object) -> re.Pattern[str]:
    if not isinstance(pattern, str) or pattern == "":
        raise ValidationError("pattern must be a non-empty string", field="pattern")
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise ValidationError(
            f"pattern is not a valid regular expression: {exc}",
            field="pattern",
        ) from exc


def default_formats(formats: Sequence[str] | None) -> tuple[str, ...]:
    if formats is None:
        return _DATETIME_FORMATS
    if isinstance(formats, str) or not isinstance(formats, Sequence):
        raise ValidationError("formats must be a sequence of strings", field="formats")
    if len(formats) == 0:
        raise ValidationError(
            "formats must contain at least one entry",
            field="formats",
        )
    return tuple(formats)


def _matches(text: str, fmt: str) -> bool:
    try:
        datetime.datetime.strptime(text, fmt)
    except ValueError:
        return False
    return True
