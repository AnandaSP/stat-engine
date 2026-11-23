"""Whether a column takes only one non-missing value.

A constant column is reported. It is not removed.
"""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.profiling._profile import column_result
from stat_engine.profiling._table import ColumnSample, observed, require_column_name
from stat_engine.profiling.cardinality_detector import detect_cardinality


class ConstantColumnDetector(Algorithm[object, AnalysisResult]):
    """Flag a column whose non-missing values are all equal.

    ``metadata["evidence"]["is_constant"]`` is the flag. Confidence is 1
    when the column is constant and 0 otherwise.
    """

    name = "constant_column_detector"

    def __init__(self, column: str) -> None:
        self.column = require_column_name(column)

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when ``column`` cannot be read."""
        column_result(self.name, self.column, data, detect_constant)

    def execute(self, data: object) -> AnalysisResult:
        """Return the constant-column signal for a validated column."""
        return column_result(self.name, self.column, data, detect_constant)


def detect_constant(sample: ColumnSample) -> dict[str, object]:
    """Return whether ``sample`` has at most one distinct non-missing value."""
    evidence = detect_cardinality(sample)["evidence"]
    if not isinstance(evidence, dict):
        raise TypeError("cardinality evidence must be a mapping")
    unique_count = int(evidence["unique_count"])
    total = int(evidence["non_missing_count"])
    is_constant = total > 0 and unique_count <= 1
    warnings: tuple[str, ...] = ()
    if is_constant:
        warnings = ("Column is constant. This profile does not remove it.",)
    held = observed(sample)
    return {
        "confidence": 1.0 if is_constant else 0.0,
        "evidence": {
            "is_constant": is_constant,
            "unique_count": unique_count,
            "constant_value": None if not is_constant else _show(held[0]),
        },
        "warnings": warnings,
    }


def _show(value: object) -> str:
    return str(value)
