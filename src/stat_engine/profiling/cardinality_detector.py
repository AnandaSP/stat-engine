"""How many distinct values a column takes.

Cardinality is ``unique_count / non_missing_count``. Low cardinality supports
a category. High cardinality supports an identifier, free text, or a
continuous measurement. The ratio alone does not choose among those.
"""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.profiling._profile import column_result
from stat_engine.profiling._table import (
    ColumnSample,
    is_missing,
    observed,
    preview,
    require_column_name,
)


class CardinalityDetector(Algorithm[object, AnalysisResult]):
    """Count distinct non-missing values in one column.

    ``metadata["evidence"]`` holds the unique count, the cardinality ratio,
    and a level of ``low``, ``moderate``, or ``high``.
    """

    name = "cardinality_detector"

    def __init__(self, column: str) -> None:
        self.column = require_column_name(column)

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when ``column`` cannot be read."""
        column_result(self.name, self.column, data, detect_cardinality)

    def execute(self, data: object) -> AnalysisResult:
        """Return cardinality evidence for a validated column."""
        return column_result(self.name, self.column, data, detect_cardinality)


def detect_cardinality(sample: ColumnSample) -> dict[str, object]:
    """Return the cardinality signal for ``sample``."""
    values = observed(sample)
    missing_count = sum(1 for value in sample.values if is_missing(value))
    unique_count = len(_distinct(values))
    total = len(values)
    ratio = None if total == 0 else unique_count / total
    return {
        "confidence": 1.0 if total else 0.0,
        "evidence": {
            "unique_count": unique_count,
            "non_missing_count": total,
            "missing_count": missing_count,
            "cardinality_ratio": ratio,
            "cardinality_level": _level(unique_count, ratio),
            "preview": preview(values),
        },
        "warnings": (),
    }


def _distinct(values: tuple[object, ...]) -> tuple[object, ...]:
    seen: list[object] = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return tuple(seen)


def _level(unique_count: int, ratio: float | None) -> str:
    if ratio is None:
        return "empty"
    if unique_count <= 10 or ratio <= 0.05:
        return "low"
    if ratio >= 0.9:
        return "high"
    return "moderate"
