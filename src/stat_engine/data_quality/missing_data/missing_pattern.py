"""Row-wise patterns of which columns are missing together.

Each pattern is the set of columns missing in a row. The result counts how
many rows share that set. It does not say why the pattern occurred, and it
does not change the dataset.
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


class MissingPattern(Algorithm[object, AnalysisResult]):
    """Count joint missingness patterns across columns.

    ``metadata["modifies_dataset"]`` is false. Patterns are ordered by
    descending row count, then by column names.
    """

    name = "missing_pattern"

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
        """Return missingness patterns for a validated frame."""
        frame = read_frame(data, blanks=self.blanks)
        flags = [missing_flags(column) for column in frame.columns]
        counts: dict[tuple[str, ...], int] = {}
        for row in range(frame.row_count):
            missing = tuple(
                name
                for name, column_flags in zip(frame.names, flags, strict=True)
                if column_flags[row]
            )
            counts[missing] = counts.get(missing, 0) + 1
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        patterns = []
        for missing_names, row_count in ordered:
            percentage = None if frame.row_count == 0 else row_count / frame.row_count
            patterns.append(
                {
                    "missing_columns": missing_names,
                    "row_count": row_count,
                    "row_percentage": percentage,
                }
            )
        return diagnosis_result(
            self.name,
            blanks=self.blanks,
            original_missing_count=missing_cells(frame),
            limitations=(
                "A pattern counts rows. It does not explain the missingness mechanism.",
            ),
            evidence={
                "row_count": frame.row_count,
                "pattern_count": len(patterns),
                "patterns": tuple(patterns),
            },
        )
