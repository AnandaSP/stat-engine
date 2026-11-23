"""Modified z-scores using the sample median and raw MAD.

The score is ``0.6745 * |x - median| / MAD``. Values above ``threshold``
are flagged. A zero MAD yields no flags. Missing cells are ignored.
Nothing is deleted.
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
    outlier_flags_modified_z,
    require_column,
    run_column_outliers,
)


class ModifiedZScore(Algorithm[object, AnalysisResult]):
    """Flag numeric outliers by modified z-score."""

    name = "modified_z_score"

    def __init__(
        self,
        column: str,
        *,
        threshold: float = 3.5,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
        self.column = require_column(column)
        self.threshold = _require_threshold(threshold)
        self.blanks = require_blank_policy(blanks)

    def validate(self, data: object) -> None:
        read_frame(data, blanks=self.blanks)

    def execute(self, data: object) -> AnalysisResult:
        frame = read_frame(data, blanks=self.blanks)
        values = frame.columns[frame.names.index(self.column)]
        flagged = outlier_flags_modified_z(values, threshold=self.threshold)
        column_evidence = run_column_outliers(
            frame,
            self.column,
            flagged,
            rule="modified_z_score",
            parameters={"threshold": self.threshold},
        )
        return detection_result(
            self.name,
            blanks=self.blanks,
            frame=frame,
            evidence=column_evidence,
            limitations=("A zero MAD produces no modified z-score outliers.",),
        )


def _require_threshold(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError("threshold must be a real number", field="threshold")
    if float(value) <= 0.0:
        raise ValidationError("threshold must be greater than 0", field="threshold")
    return float(value)
