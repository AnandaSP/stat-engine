"""Storage type of one column.

Storage type describes how the non-missing values are stored. It is not a
semantic type. An integer column can be an identifier, a count, or a
category. A string column can be text, a date, or a category.

The reported type is one of ``int``, ``float``, ``string``, ``datetime``,
``boolean``, ``mixed``, or ``empty``. Timedelta values are stored as
``other`` in the evidence and the column type is ``mixed`` unless every
value is a timedelta, in which case the type is ``other``.
"""

from __future__ import annotations

from collections import Counter

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.profiling._profile import column_result
from stat_engine.profiling._table import (
    ColumnSample,
    observed,
    preview,
    require_column_name,
    value_kind,
)


class DataTypeDetector(Algorithm[object, AnalysisResult]):
    """Detect the storage type of one DataFrame column.

    ``metadata["confidence"]`` is 1 when every non-missing value shares that
    storage type. A mixed column uses the share of the most common kind.
    ``metadata["provisional"]`` is true.
    """

    name = "data_type_detector"

    def __init__(self, column: str) -> None:
        self.column = require_column_name(column)

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when ``column`` cannot be read."""
        column_result(self.name, self.column, data, detect_storage)

    def execute(self, data: object) -> AnalysisResult:
        """Return the storage type of a validated column."""
        return column_result(self.name, self.column, data, detect_storage)


def detect_storage(sample: ColumnSample) -> dict[str, object]:
    """Return the storage-type signal for ``sample``."""
    values = observed(sample)
    if not values:
        return {
            "confidence": 0.0,
            "evidence": {
                "storage_type": "empty",
                "value_kinds": {},
                "preview": (),
            },
            "warnings": ("Column has no non-missing values.",),
        }
    counts = Counter(value_kind(value) for value in values)
    storage_type, confidence = _storage_type(counts, len(values))
    warnings: tuple[str, ...] = ()
    if storage_type == "mixed":
        warnings = ("Column mixes more than one storage type.",)
    return {
        "confidence": confidence,
        "evidence": {
            "storage_type": storage_type,
            "value_kinds": dict(counts),
            "preview": preview(values),
        },
        "warnings": warnings,
    }


def _storage_type(counts: Counter[str], total: int) -> tuple[str, float]:
    kinds = set(counts)
    if kinds == {"boolean"}:
        return "boolean", 1.0
    if kinds == {"int"}:
        return "int", 1.0
    if kinds <= {"int", "float"}:
        return "float", 1.0
    if kinds == {"datetime"}:
        return "datetime", 1.0
    if kinds == {"string"}:
        return "string", 1.0
    if kinds == {"timedelta"}:
        return "other", 1.0
    majority = max(counts.values()) / total
    return "mixed", majority
