"""Count missing cells without changing the dataset.

A cell is missing according to the blank-string policy. The count is the
number of those cells, overall and by column. Rows that contain at least
one missing cell are counted separately.
"""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.data_quality.missing_data._result import diagnosis_result
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    FrameCopy,
    missing_cells,
    missing_flags,
    read_frame,
    require_blank_policy,
)
from stat_engine.profiling._table import is_missing


class MissingCount(Algorithm[object, AnalysisResult]):
    """Count missing cells and rows in a frame.

    The result does not contain a replacement dataset.
    ``metadata["modifies_dataset"]`` is false.
    """

    name = "missing_count"

    def __init__(
        self,
        *,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
        self.blanks = require_blank_policy(blanks)

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when ``data`` is not a usable frame."""
        read_frame(data, blanks=self.blanks)

    def execute(self, data: object) -> AnalysisResult:
        """Return missing counts for a validated frame."""
        frame = read_frame(data, blanks=self.blanks)
        return missing_count_result(self.name, frame, blanks=self.blanks)


def missing_count_result(
    algorithm_name: str,
    frame: FrameCopy,
    *,
    blanks: BlankStringPolicy,
) -> AnalysisResult:
    """Build the missing-count result for a frame that was already copied."""
    column_counts = []
    rows_with_missing = 0
    for row in range(frame.row_count):
        if any(is_missing_at(frame, row, index) for index in range(len(frame.names))):
            rows_with_missing += 1
    for name, column in zip(frame.names, frame.columns, strict=True):
        flags = missing_flags(column)
        column_counts.append(
            {
                "column": name,
                "missing_count": sum(flags),
                "observed_count": frame.row_count - sum(flags),
            }
        )
    total = missing_cells(frame)
    return diagnosis_result(
        algorithm_name,
        blanks=blanks,
        original_missing_count=total,
        evidence={
            "row_count": frame.row_count,
            "column_count": len(frame.names),
            "cell_count": frame.row_count * len(frame.names),
            "rows_with_any_missing": rows_with_missing,
            "columns": tuple(column_counts),
        },
    )


def is_missing_at(frame: FrameCopy, row: int, column: int) -> bool:
    """Return whether one copied cell is missing."""
    return is_missing(frame.columns[column][row])
