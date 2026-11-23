"""Numeric values outside an inclusive range."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.data_quality._quality import detection_result
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    read_frame,
    require_blank_policy,
)
from stat_engine.data_quality.outliers._outliers import require_column
from stat_engine.data_quality.validity._validity import range_violations


class RangeCheck(Algorithm[object, AnalysisResult]):
    """Report numeric observations outside ``minimum`` and ``maximum``."""

    name = "range_check"

    def __init__(
        self,
        column: str,
        *,
        minimum: float | None = None,
        maximum: float | None = None,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
        self.column = require_column(column)
        self.minimum = _optional_bound(minimum, field="minimum")
        self.maximum = _optional_bound(maximum, field="maximum")
        if self.minimum is None and self.maximum is None:
            raise ValidationError(
                "minimum or maximum must be supplied",
                field="minimum",
            )
        self.blanks = require_blank_policy(blanks)

    def validate(self, data: object) -> None:
        read_frame(data, blanks=self.blanks)

    def execute(self, data: object) -> AnalysisResult:
        frame = read_frame(data, blanks=self.blanks)
        values = frame.columns[frame.names.index(self.column)]
        violations = range_violations(
            values,
            column=self.column,
            minimum=self.minimum,
            maximum=self.maximum,
        )
        return detection_result(
            self.name,
            blanks=self.blanks,
            frame=frame,
            evidence={
                "column": self.column,
                "minimum": self.minimum,
                "maximum": self.maximum,
                "violation_count": len(violations),
                "violations": violations,
            },
            limitations=("Non-numeric and missing cells are not range-checked.",),
        )


def _optional_bound(value: object, *, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} must be a real number", field=field)
    return float(value)
