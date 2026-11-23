"""Provisional profile of one DataFrame column.

The profile keeps the storage type, the ranked semantic types, and the
signal that produced each score. Warnings from those signals are retained.
The column is not modified.
"""

from __future__ import annotations

from collections.abc import Mapping

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.profiling._profile import unique_warnings
from stat_engine.profiling._table import column_sample, is_missing, require_column_name
from stat_engine.profiling.cardinality_detector import CardinalityDetector
from stat_engine.profiling.categorical_detector import CategoricalDetector
from stat_engine.profiling.constant_column_detector import ConstantColumnDetector
from stat_engine.profiling.data_type_detector import DataTypeDetector
from stat_engine.profiling.datetime_detector import DatetimeDetector
from stat_engine.profiling.identifier_detector import IdentifierDetector
from stat_engine.profiling.numeric_detector import NumericDetector
from stat_engine.profiling.semantic_type_detector import SemanticTypeDetector
from stat_engine.profiling.text_detector import TextDetector
from stat_engine.profiling.uniqueness_detector import UniquenessDetector

_DETECTORS = (
    DataTypeDetector,
    CardinalityDetector,
    UniquenessDetector,
    ConstantColumnDetector,
    IdentifierDetector,
    DatetimeDetector,
    TextDetector,
    CategoricalDetector,
    NumericDetector,
    SemanticTypeDetector,
)


class ColumnProfile(Algorithm[object, AnalysisResult]):
    """Profile one named column of a DataFrame.

    ``column`` is fixed when the algorithm is constructed. ``run`` takes the
    frame. ``metadata["likely_semantic_type"]`` is the leading candidate, not
    a cleaning instruction.
    """

    name = "column_profile"

    def __init__(self, column: str) -> None:
        self.column = require_column_name(column)

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when ``column`` cannot be read."""
        column_sample(data, self.column)

    def execute(self, data: object) -> AnalysisResult:
        """Return storage and semantic evidence for a validated column."""
        sample = column_sample(data, self.column)
        warnings: list[str] = []
        if sample.blank_count:
            noun = "string" if sample.blank_count == 1 else "strings"
            warnings.append(
                f"{sample.blank_count} blank {noun} were treated as missing."
            )
        signals: dict[str, object] = {}
        for detector in _DETECTORS:
            result = detector(self.column).run(data)
            signals[result.algorithm_name] = {
                "confidence": result.metadata["confidence"],
                "evidence": result.metadata["evidence"],
                "warnings": list(result.warnings),
            }
            warnings.extend(result.warnings)
        semantic = _mapping(signals["semantic_type_detector"])
        semantic_evidence = _mapping(semantic["evidence"])
        storage = _mapping(signals["data_type_detector"])
        storage_evidence = _mapping(storage["evidence"])
        missing_count = sum(1 for value in sample.values if is_missing(value))
        return AnalysisResult(
            algorithm_name=self.name,
            warnings=unique_warnings(warnings),
            metadata={
                "column": sample.name,
                "position": sample.position,
                "row_count": sample.row_count,
                "missing_count": missing_count,
                "non_missing_count": sample.row_count - missing_count,
                "blank_count": sample.blank_count,
                "provisional": True,
                "drops_columns": False,
                "confidence": semantic["confidence"],
                "storage_type": storage_evidence["storage_type"],
                "storage_confidence": storage["confidence"],
                "likely_semantic_type": semantic_evidence["likely_semantic_type"],
                "semantic_confidence": semantic_evidence["semantic_confidence"],
                "ambiguous": semantic_evidence["ambiguous"],
                "candidates": semantic_evidence["candidates"],
                "evidence": {"signals": signals},
            },
        )


def _mapping(value: object) -> dict[str, object]:
    if isinstance(value, str) or not isinstance(value, Mapping):
        raise TypeError("profile signal must be a mapping")
    return {str(key): item for key, item in value.items()}
