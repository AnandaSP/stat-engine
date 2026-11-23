"""Evidence that a string column is free text rather than a category.

Long values, several words, and a high share of distinct values support
text. A small set of repeated labels does not. The column name can add a
small bonus and cannot turn a category into text by itself.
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
)
from stat_engine.profiling.cardinality_detector import detect_cardinality

_TEXT_HINTS = frozenset(
    {"comment", "comments", "description", "notes", "text", "body", "message", "review"}
)


class TextDetector(Algorithm[object, AnalysisResult]):
    """Score free-text structure in one string column."""

    name = "text_detector"

    def __init__(self, column: str) -> None:
        self.column = require_column_name(column)

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when ``column`` cannot be read."""
        column_result(self.name, self.column, data, detect_text)

    def execute(self, data: object) -> AnalysisResult:
        """Return text evidence for a validated column."""
        return column_result(self.name, self.column, data, detect_text)


def detect_text(sample: ColumnSample) -> dict[str, object]:
    """Return the free-text signal for ``sample``."""
    values = observed(sample)
    texts = [value for value in values if isinstance(value, str)]
    if not texts or len(texts) != len(values):
        return {
            "confidence": 0.0,
            "evidence": {
                "mean_characters": None,
                "mean_tokens": None,
                "name_hint": name_has_hint(sample.name, _TEXT_HINTS),
            },
            "warnings": (),
        }
    lengths = [len(value) for value in texts]
    tokens = [len(value.split()) for value in texts]
    mean_characters = sum(lengths) / len(lengths)
    mean_tokens = sum(tokens) / len(tokens)
    cardinality = detect_cardinality(sample)["evidence"]
    if not isinstance(cardinality, dict):
        raise TypeError("cardinality evidence must be a mapping")
    ratio = cardinality["cardinality_ratio"]
    uniqueness = 0.0 if not isinstance(ratio, float) else ratio
    unique_count = int(cardinality["unique_count"])
    if mean_characters >= 25 and mean_tokens >= 3 and uniqueness >= 0.5:
        confidence = 0.8
    elif mean_characters >= 15 and mean_tokens >= 2:
        confidence = 0.55
    else:
        confidence = 0.15
    if unique_count <= 12 and uniqueness <= 0.3:
        confidence = min(confidence, 0.25)
    confidence = min(1.0, confidence + name_bonus(sample.name, _TEXT_HINTS))
    return {
        "confidence": confidence,
        "evidence": {
            "mean_characters": mean_characters,
            "mean_tokens": mean_tokens,
            "cardinality_ratio": uniqueness,
            "name_hint": name_has_hint(sample.name, _TEXT_HINTS),
        },
        "warnings": (),
    }
