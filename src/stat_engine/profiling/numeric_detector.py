"""Continuous, discrete, and count evidence.

Integers are not treated as continuous. Floats that are all whole numbers
can still be discrete or counts. A count is a non-negative integer column
whose values repeat. Negative integers stay discrete. Numeric text such as
``"3"`` is included, while the storage type remains string. A column name
such as ``count`` adds only a small bonus.
"""

from __future__ import annotations

import math
import numbers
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
)
from stat_engine.profiling.cardinality_detector import detect_cardinality

_COUNT_HINTS = frozenset({"count", "quantity", "qty", "n"})
_INTEGER_TEXT = re.compile(r"[+-]?\d+")
_FLOAT_TEXT = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?")


class NumericDetector(Algorithm[object, AnalysisResult]):
    """Score continuous, discrete, and count structure in one column."""

    name = "numeric_detector"

    def __init__(self, column: str) -> None:
        self.column = require_column_name(column)

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when ``column`` cannot be read."""
        column_result(self.name, self.column, data, detect_numeric)

    def execute(self, data: object) -> AnalysisResult:
        """Return numeric evidence for a validated column."""
        return column_result(self.name, self.column, data, detect_numeric)


def detect_numeric(sample: ColumnSample) -> dict[str, object]:
    """Return continuous, discrete, and count scores for ``sample``."""
    values = observed(sample)
    parsed = [_parse_number(value) for value in values]
    if not values or any(item is None for item in parsed):
        return _empty(sample.name)
    numbers_only = [item for item in parsed if item is not None]
    integer_valued = all(item[0] for item in numbers_only)
    numeric_values = [item[1] for item in numbers_only]
    nonnegative = all(value >= 0.0 for value in numeric_values)
    cardinality = detect_cardinality(sample)["evidence"]
    if not isinstance(cardinality, dict):
        raise TypeError("cardinality evidence must be a mapping")
    ratio = cardinality["cardinality_ratio"]
    uniqueness = 0.0 if not isinstance(ratio, float) else ratio
    continuous, discrete, count = _scores(
        integer_valued=integer_valued,
        nonnegative=nonnegative,
        uniqueness=uniqueness,
        values=numeric_values,
    )
    count = min(1.0, count + name_bonus(sample.name, _COUNT_HINTS))
    return {
        "confidence": max(continuous, discrete, count),
        "evidence": {
            "continuous_confidence": continuous,
            "discrete_confidence": discrete,
            "count_confidence": count,
            "integer_valued": integer_valued,
            "nonnegative": nonnegative,
            "numeric_text": all(isinstance(value, str) for value in values),
            "minimum": _json_number(min(numeric_values)),
            "maximum": _json_number(max(numeric_values)),
            "name_hint_count": name_has_hint(sample.name, _COUNT_HINTS),
        },
        "warnings": (),
    }


def _scores(
    *,
    integer_valued: bool,
    nonnegative: bool,
    uniqueness: float,
    values: list[float],
) -> tuple[float, float, float]:
    unique_count = len(set(values))
    if not integer_valued:
        continuous = 0.9 if uniqueness > 0.5 else 0.85
        return continuous, 0.15, 0.0
    continuous = 0.35 if uniqueness > 0.5 else 0.2
    if unique_count <= 2:
        count = 0.3 if nonnegative else 0.0
        return continuous, 0.45, count
    if uniqueness >= 0.98 and len(values) >= 8:
        count = 0.15 if nonnegative else 0.0
        return continuous, 0.25, count
    count = 0.8 if nonnegative else 0.0
    if nonnegative and 0.0 in values:
        count = min(1.0, count + 0.05)
    return continuous, 0.7, count


def _empty(name: str) -> dict[str, object]:
    return {
        "confidence": 0.0,
        "evidence": {
            "continuous_confidence": 0.0,
            "discrete_confidence": 0.0,
            "count_confidence": 0.0,
            "integer_valued": False,
            "nonnegative": False,
            "numeric_text": False,
            "minimum": None,
            "maximum": None,
            "name_hint_count": name_has_hint(name, _COUNT_HINTS),
        },
        "warnings": (),
    }


def _parse_number(value: object) -> tuple[bool, float] | None:
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return None
    if isinstance(value, numbers.Integral):
        try:
            number = float(value)
        except OverflowError:
            return None
        if not math.isfinite(number):
            return None
        return True, number
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            return None
        return number == math.trunc(number), number
    if isinstance(value, str):
        text = value.strip()
        if _INTEGER_TEXT.fullmatch(text):
            return _parse_number(int(text))
        if _FLOAT_TEXT.fullmatch(text):
            number = float(text)
            if not math.isfinite(number):
                return None
            return False, number
    return None


def _json_number(value: float) -> float | None:
    if not math.isfinite(value):
        return None
    return float(value)
