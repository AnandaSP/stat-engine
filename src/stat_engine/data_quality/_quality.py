"""Shared results for data-quality detection and transformation.

Detection algorithms describe the input frame and do not remove rows.
Transformations return a new table and record provenance. The caller's
frame is never updated in place.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from stat_engine.core.results import AnalysisResult
from stat_engine.data_quality.missing_data._impute import count_missing
from stat_engine.data_quality.missing_data._result import (
    DatasetChangeResult,
    transform_result,
)
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    FrameCopy,
    missing_cells,
)

DETECTION_LIMITATION = (
    "This result describes the dataset. It does not change or delete rows."
)
NO_ROW_REMOVAL = "Observations are flagged only. Nothing was deleted."


def detection_result(
    algorithm_name: str,
    *,
    blanks: BlankStringPolicy,
    frame: FrameCopy,
    evidence: Mapping[str, object],
    limitations: Sequence[str] = (),
    warnings: Sequence[str] = (),
) -> AnalysisResult:
    """Build a non-mutating quality result with row-count provenance."""
    missing = missing_cells(frame)
    return AnalysisResult(
        algorithm_name=algorithm_name,
        warnings=tuple(warnings),
        metadata={
            "modifies_dataset": False,
            "removes_rows": False,
            "blank_policy": blanks.value,
            "number_changed": 0,
            "columns_affected": (),
            "original_missing_count": missing,
            "resulting_missing_count": missing,
            "limitations": (DETECTION_LIMITATION, NO_ROW_REMOVAL, *limitations),
            "provenance": {
                "input_row_count": frame.row_count,
                "output_row_count": frame.row_count,
            },
            "evidence": dict(evidence),
        },
    )


def transformation_result(
    algorithm_name: str,
    *,
    blanks: BlankStringPolicy,
    frame: FrameCopy,
    columns: Sequence[Sequence[object]],
    number_changed: int,
    columns_affected: Sequence[str],
    operation: str,
    parameters: Mapping[str, object],
    limitations: Sequence[str] = (),
    warnings: Sequence[str] = (),
    evidence: Mapping[str, object] | None = None,
) -> DatasetChangeResult:
    """Return a new table with explicit change counts and provenance."""
    details: dict[str, object] = {}
    if evidence is not None:
        details.update(evidence)
    details["provenance"] = {
        "input_row_count": frame.row_count,
        "output_row_count": frame.row_count,
        "operation": operation,
        "parameters": dict(parameters),
    }
    return transform_result(
        algorithm_name,
        blanks=blanks,
        method=operation,
        names=frame.names,
        columns=columns,
        original_missing_count=missing_cells(frame),
        resulting_missing_count=count_missing(columns),
        number_changed=number_changed,
        columns_affected=columns_affected,
        warnings=warnings,
        limitations=limitations,
        evidence=details,
    )
