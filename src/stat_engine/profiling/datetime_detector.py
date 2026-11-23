"""Datetime and duration evidence for one column.

Datetime objects are strong evidence. Strings are checked against a fixed
list of calendar formats, not a fuzzy parser. Slash dates that fit both
day-first and month-first order lower the confidence. Duration evidence
comes from timedelta values or unit suffixes such as ``5 minutes``. A
column name such as ``duration`` is only a weak bonus.
"""

from __future__ import annotations

import datetime
import re

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.profiling._profile import column_result
from stat_engine.profiling._table import (
    ColumnSample,
    name_bonus,
    name_has_hint,
    observed,
    require_column_name,
    value_kind,
)

_DATETIME_HINTS = frozenset({"date", "time", "timestamp", "datetime", "at"})
_DURATION_HINTS = frozenset({"duration", "latency", "elapsed", "timedelta"})
_FORMATS = (
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%SZ",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y/%m/%d",
    "%H:%M:%S",
    "%H:%M",
)
_DAY_FIRST = ("%d/%m/%Y", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M")
_MONTH_FIRST = ("%m/%d/%Y", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M")
_DURATION = re.compile(
    r"^[+-]?\d+(?:\.\d+)?\s*"
    r"(?:ms|milliseconds|s|sec|secs|seconds|m|min|mins|minutes|"
    r"h|hr|hrs|hours|d|day|days)$",
    re.IGNORECASE,
)


class DatetimeDetector(Algorithm[object, AnalysisResult]):
    """Score datetime and duration patterns in one column.

    The result confidence is the datetime score. Duration confidence is
    stored in the evidence and can be selected later.
    """

    name = "datetime_detector"

    def __init__(self, column: str) -> None:
        self.column = require_column_name(column)

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when ``column`` cannot be read."""
        column_result(self.name, self.column, data, detect_datetime)

    def execute(self, data: object) -> AnalysisResult:
        """Return datetime and duration evidence for a validated column."""
        return column_result(self.name, self.column, data, detect_datetime)


def detect_datetime(sample: ColumnSample) -> dict[str, object]:
    """Return datetime and duration scores for ``sample``."""
    values = observed(sample)
    kinds = {value_kind(value) for value in values}
    warnings: list[str] = []
    if not values:
        datetime_confidence = 0.0
        duration_confidence = 0.0
        matched_format = None
        ambiguous = False
        parse_rate = 0.0
        duration_rate = 0.0
    elif kinds == {"datetime"}:
        datetime_confidence = 0.95
        duration_confidence = 0.0
        matched_format = "datetime"
        ambiguous = False
        parse_rate = 1.0
        duration_rate = 0.0
    elif kinds == {"timedelta"}:
        datetime_confidence = 0.0
        duration_confidence = 0.95
        matched_format = None
        ambiguous = False
        parse_rate = 0.0
        duration_rate = 1.0
    else:
        parsed = _parse_dates(values)
        datetime_confidence = parsed[0]
        matched_format = parsed[1]
        ambiguous = parsed[2]
        parse_rate = parsed[3]
        duration_rate = _duration_rate(values)
        duration_confidence = 0.9 * duration_rate
        if ambiguous:
            warnings.append(
                "Day and month order is ambiguous. Both slash-date orders fit."
            )
    datetime_confidence = min(
        1.0,
        datetime_confidence + name_bonus(sample.name, _DATETIME_HINTS),
    )
    duration_confidence = min(
        1.0,
        duration_confidence + name_bonus(sample.name, _DURATION_HINTS),
    )
    if kinds == {"timedelta"}:
        datetime_confidence = 0.0
    return {
        "confidence": datetime_confidence,
        "evidence": {
            "datetime_confidence": datetime_confidence,
            "duration_confidence": duration_confidence,
            "parse_rate": parse_rate,
            "matched_format": matched_format,
            "ambiguous_day_month": ambiguous,
            "duration_pattern_rate": duration_rate,
            "name_hint_datetime": name_has_hint(sample.name, _DATETIME_HINTS),
            "name_hint_duration": name_has_hint(sample.name, _DURATION_HINTS),
        },
        "warnings": tuple(warnings),
    }


def _parse_dates(
    values: tuple[object, ...],
) -> tuple[float, str | None, bool, float]:
    texts = [value.strip() for value in values if isinstance(value, str)]
    if len(texts) != len(values) or not texts:
        return 0.0, None, False, 0.0
    best_format: str | None = None
    best_count = 0
    for fmt in _FORMATS:
        count = sum(1 for text in texts if _matches(text, fmt))
        if count > best_count:
            best_count = count
            best_format = fmt
    day_count = sum(1 for text in texts if _matches_any(text, _DAY_FIRST))
    month_count = sum(1 for text in texts if _matches_any(text, _MONTH_FIRST))
    ambiguous = False
    if max(day_count, month_count) > best_count:
        if day_count == month_count:
            best_count = day_count
            best_format = "slash-date"
            ambiguous = _slash_is_ambiguous(texts)
        elif day_count > month_count:
            best_count = day_count
            best_format = "%d/%m/%Y"
        else:
            best_count = month_count
            best_format = "%m/%d/%Y"
    parse_rate = best_count / len(texts)
    confidence = 0.9 * parse_rate
    if ambiguous:
        confidence = max(0.0, confidence - 0.15)
    if parse_rate < 0.8:
        confidence = min(confidence, 0.45)
    return confidence, best_format, ambiguous, parse_rate


def _slash_is_ambiguous(texts: list[str]) -> bool:
    distinguishing = False
    ambiguous_value = False
    for text in texts:
        day_first = _matches_any(text, _DAY_FIRST)
        month_first = _matches_any(text, _MONTH_FIRST)
        if day_first and month_first:
            ambiguous_value = True
        elif day_first or month_first:
            distinguishing = True
    return ambiguous_value and not distinguishing


def _duration_rate(values: tuple[object, ...]) -> float:
    if any(not isinstance(value, str) for value in values):
        return 0.0
    matches = sum(1 for value in values if _DURATION.fullmatch(str(value).strip()))
    return matches / len(values)


def _matches(text: str, fmt: str) -> bool:
    try:
        datetime.datetime.strptime(text, fmt)
    except ValueError:
        return False
    return True


def _matches_any(text: str, formats: tuple[str, ...]) -> bool:
    return any(_matches(text, fmt) for fmt in formats)
