"""Nominal, ordinal, and binary structure.

Two distinct values are binary structure, including booleans and yes/no
labels. A known ordered vocabulary, such as low/medium/high, supports an
ordinal category. Other low-cardinality columns support a nominal category.
High-cardinality strings are left to the text signal. The result confidence
is the strongest of the three scores.
"""

from __future__ import annotations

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
from stat_engine.profiling.cardinality_detector import detect_cardinality

_ORDINAL_HINTS = frozenset({"rating", "likert", "grade", "rank", "ordinal"})
_SCALES: tuple[tuple[str, ...], ...] = (
    ("low", "medium", "high"),
    ("small", "medium", "large"),
    ("cold", "warm", "hot"),
    ("poor", "fair", "good", "excellent"),
    ("never", "rarely", "sometimes", "often", "always"),
    (
        "strongly disagree",
        "disagree",
        "neutral",
        "agree",
        "strongly agree",
    ),
    ("a", "b", "c", "d", "f"),
)


class CategoricalDetector(Algorithm[object, AnalysisResult]):
    """Score binary, ordinal, and nominal structure in one column."""

    name = "categorical_detector"

    def __init__(self, column: str) -> None:
        self.column = require_column_name(column)

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when ``column`` cannot be read."""
        column_result(self.name, self.column, data, detect_categorical)

    def execute(self, data: object) -> AnalysisResult:
        """Return categorical evidence for a validated column."""
        return column_result(self.name, self.column, data, detect_categorical)


def detect_categorical(sample: ColumnSample) -> dict[str, object]:
    """Return binary, ordinal, and nominal scores for ``sample``."""
    values = observed(sample)
    cardinality = detect_cardinality(sample)["evidence"]
    if not isinstance(cardinality, dict):
        raise TypeError("cardinality evidence must be a mapping")
    unique_count = int(cardinality["unique_count"])
    ratio = cardinality["cardinality_ratio"]
    uniqueness = 0.0 if not isinstance(ratio, float) else ratio
    kinds = {value_kind(value) for value in values}
    labels = {_label(value) for value in values}
    scale = _matching_scale(labels)
    binary = 0.95 if kinds == {"boolean"} else 0.0
    if unique_count == 2 and binary == 0.0:
        binary = 0.8
    ordinal = 0.9 if scale is not None and unique_count >= 2 else 0.0
    ordinal = min(1.0, ordinal + name_bonus(sample.name, _ORDINAL_HINTS))
    hinted = name_has_hint(sample.name, _ORDINAL_HINTS)
    if scale is None and hinted and unique_count >= 2:
        ordinal = max(ordinal, 0.35)
    nominal = _nominal(unique_count, uniqueness, scale is not None)
    confidence = max(binary, ordinal, nominal)
    return {
        "confidence": confidence,
        "evidence": {
            "binary_confidence": binary,
            "ordinal_confidence": ordinal,
            "nominal_confidence": nominal,
            "level_count": unique_count,
            "ordered_scale": scale,
            "name_hint_ordinal": name_has_hint(sample.name, _ORDINAL_HINTS),
        },
        "warnings": (),
    }


def _nominal(unique_count: int, uniqueness: float, ordered: bool) -> float:
    if unique_count <= 1:
        return 0.2 if unique_count == 1 else 0.0
    if ordered:
        return 0.45
    if unique_count == 2:
        return 0.55
    if unique_count <= 15 and uniqueness <= 0.5:
        return 0.75
    if uniqueness <= 0.2:
        return 0.6
    return 0.2


def _matching_scale(labels: set[str]) -> str | None:
    if not labels or any(label == "" for label in labels):
        return None
    for scale in _SCALES:
        if labels <= set(scale):
            return " < ".join(scale)
    return None


def _label(value: object) -> str:
    if isinstance(value, str):
        return " ".join(value.strip().lower().split())
    return ""
