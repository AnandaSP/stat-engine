"""Whether the non-missing values of a column repeat.

Uniqueness is the complement of repetition: ``unique_count / non_missing``.
A high ratio is one signal for an identifier. It is not, by itself, a
decision to drop the column.
"""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.profiling._profile import column_result
from stat_engine.profiling._table import ColumnSample, require_column_name
from stat_engine.profiling.cardinality_detector import detect_cardinality


class UniquenessDetector(Algorithm[object, AnalysisResult]):
    """Measure repetition in one column.

    ``metadata["evidence"]["is_unique"]`` is true only when every row is
    present and every value appears once.
    """

    name = "uniqueness_detector"

    def __init__(self, column: str) -> None:
        self.column = require_column_name(column)

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when ``column`` cannot be read."""
        column_result(self.name, self.column, data, detect_uniqueness)

    def execute(self, data: object) -> AnalysisResult:
        """Return uniqueness evidence for a validated column."""
        return column_result(self.name, self.column, data, detect_uniqueness)


def detect_uniqueness(sample: ColumnSample) -> dict[str, object]:
    """Return the uniqueness signal for ``sample``."""
    cardinality = detect_cardinality(sample)["evidence"]
    if not isinstance(cardinality, dict):
        raise TypeError("cardinality evidence must be a mapping")
    unique_count = int(cardinality["unique_count"])
    total = int(cardinality["non_missing_count"])
    ratio = None if total == 0 else unique_count / total
    missing = int(cardinality["missing_count"])
    return {
        "confidence": 1.0 if total else 0.0,
        "evidence": {
            "uniqueness_ratio": ratio,
            "duplicate_count": total - unique_count,
            "is_unique": ratio == 1.0 and missing == 0 and total > 0,
            "non_missing_count": total,
        },
        "warnings": (),
    }
