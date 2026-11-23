"""Cells that are not valid calendar datetimes under chosen formats."""

from __future__ import annotations

from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.data_quality._quality import detection_result
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    read_frame,
    require_blank_policy,
)
from stat_engine.data_quality.outliers._outliers import require_column
from stat_engine.data_quality.validity._validity import (
    datetime_violations,
    default_formats,
)


class DatetimeValidation(Algorithm[object, AnalysisResult]):
    """Report cells that are not parseable datetimes."""

    name = "datetime_validation"

    def __init__(
        self,
        column: str,
        *,
        formats: Sequence[str] | None = None,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
        self.column = require_column(column)
        self.formats = default_formats(formats)
        self.blanks = require_blank_policy(blanks)

    def validate(self, data: object) -> None:
        read_frame(data, blanks=self.blanks)

    def execute(self, data: object) -> AnalysisResult:
        frame = read_frame(data, blanks=self.blanks)
        values = frame.columns[frame.names.index(self.column)]
        violations = datetime_violations(
            values,
            column=self.column,
            formats=self.formats,
        )
        return detection_result(
            self.name,
            blanks=self.blanks,
            frame=frame,
            evidence={
                "column": self.column,
                "formats": self.formats,
                "violation_count": len(violations),
                "violations": violations,
            },
            limitations=(
                "Native datetime objects are accepted without string parsing.",
            ),
        )
