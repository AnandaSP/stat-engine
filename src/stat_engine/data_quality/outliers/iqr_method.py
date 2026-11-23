"""Tukey fences from the sample interquartile range.

A value below ``Q1 - multiplier * IQR`` or above ``Q3 + multiplier * IQR``
is flagged. The default multiplier is 1.5. Missing cells are ignored.
Flagged rows are reported. No observation is deleted.
"""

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
from stat_engine.data_quality.outliers._outliers import (
    outlier_flags_iqr,
    require_column,
    run_column_outliers,
)


class IQRMethod(Algorithm[object, AnalysisResult]):
    """Flag numeric outliers with Tukey fences."""

    name = "iqr_method"

    def __init__(
        self,
        column: str,
        *,
        multiplier: float = 1.5,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
        self.column = require_column(column)
        self.multiplier = _require_multiplier(multiplier)
        self.blanks = require_blank_policy(blanks)

    def validate(self, data: object) -> None:
        read_frame(data, blanks=self.blanks)

    def execute(self, data: object) -> AnalysisResult:
        frame = read_frame(data, blanks=self.blanks)
        values = frame.columns[frame.names.index(self.column)]
        flagged, lower, upper = outlier_flags_iqr(
            values,
            multiplier=self.multiplier,
        )
        column_evidence = run_column_outliers(
            frame,
            self.column,
            flagged,
            rule="tukey_iqr",
            parameters={"multiplier": self.multiplier},
        )
        return detection_result(
            self.name,
            blanks=self.blanks,
            frame=frame,
            evidence={
                **column_evidence,
                "lower_fence": lower,
                "upper_fence": upper,
            },
            limitations=(
                "Fewer than four observed numbers produce no fences.",
            ),
        )


def _require_multiplier(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError("multiplier must be a real number", field="multiplier")
    if float(value) <= 0.0:
        raise ValidationError("multiplier must be greater than 0", field="multiplier")
    return float(value)
