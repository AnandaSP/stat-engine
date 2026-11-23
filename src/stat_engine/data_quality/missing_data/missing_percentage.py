"""Missing-cell percentages without changing the dataset.

The column percentage is the column's missing count divided by the number
of rows. The overall percentage divides all missing cells by all cells.
Both are undefined for an empty frame and are then null.
"""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.data_quality.missing_data._result import diagnosis_result
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    missing_cells,
    missing_flags,
    read_frame,
    require_blank_policy,
)


class MissingPercentage(Algorithm[object, AnalysisResult]):
    """Report the share of cells that are missing.

    ``metadata["modifies_dataset"]`` is false.
    """

    name = "missing_percentage"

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
        """Return missing percentages for a validated frame."""
        frame = read_frame(data, blanks=self.blanks)
        total_cells = frame.row_count * len(frame.names)
        total_missing = missing_cells(frame)
        columns = []
        for name, column in zip(frame.names, frame.columns, strict=True):
            count = sum(missing_flags(column))
            percentage = None if frame.row_count == 0 else count / frame.row_count
            columns.append(
                {
                    "column": name,
                    "missing_count": count,
                    "missing_percentage": percentage,
                }
            )
        overall = None if total_cells == 0 else total_missing / total_cells
        limitations: tuple[str, ...] = ()
        if total_cells == 0:
            limitations = ("A frame with no cells has no missing percentage.",)
        return diagnosis_result(
            self.name,
            blanks=self.blanks,
            original_missing_count=total_missing,
            limitations=limitations,
            evidence={
                "row_count": frame.row_count,
                "cell_count": total_cells,
                "overall_missing_percentage": overall,
                "columns": tuple(columns),
            },
        )
