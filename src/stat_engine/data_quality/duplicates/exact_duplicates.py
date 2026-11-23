"""Rows that match on every column.

Duplicate groups list row indices. No row is removed.
"""

from __future__ import annotations

from typing import cast

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.data_quality._quality import detection_result
from stat_engine.data_quality.duplicates._duplicates import exact_duplicate_groups
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    read_frame,
    require_blank_policy,
)


class ExactDuplicates(Algorithm[object, AnalysisResult]):
    """Find rows that are identical across all columns."""

    name = "exact_duplicates"

    def __init__(
        self,
        *,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
        self.blanks = require_blank_policy(blanks)

    def validate(self, data: object) -> None:
        read_frame(data, blanks=self.blanks)

    def execute(self, data: object) -> AnalysisResult:
        frame = read_frame(data, blanks=self.blanks)
        groups = exact_duplicate_groups(frame)
        duplicate_rows = 0
        for group in groups:
            duplicate_rows += cast(int, group["duplicate_count"])
        return detection_result(
            self.name,
            blanks=self.blanks,
            frame=frame,
            evidence={
                "duplicate_group_count": len(groups),
                "rows_in_duplicate_groups": duplicate_rows,
                "groups": groups,
            },
            limitations=("Missing values participate in the row signature.",),
        )
