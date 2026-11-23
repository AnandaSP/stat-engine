"""Outliers outside sample quantile bounds.

Values below the ``lower_probability`` quantile or above the
``upper_probability`` quantile are flagged. Quantiles use Hyndman-Fan
type 7, matching :mod:`stat_engine.descriptive.quantile`. Missing cells
are ignored. Nothing is deleted.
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
    outlier_flags_percentile,
    require_column,
    run_column_outliers,
    validate_probability,
)


class PercentileMethod(Algorithm[object, AnalysisResult]):
    """Flag numeric outliers outside chosen quantile bounds."""

    name = "percentile_method"

    def __init__(
        self,
        column: str,
        *,
        lower_probability: float = 0.01,
        upper_probability: float = 0.99,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
        self.column = require_column(column)
        self.lower_probability = validate_probability(
            "lower_probability",
            lower_probability,
        )
        self.upper_probability = validate_probability(
            "upper_probability",
            upper_probability,
        )
        if self.lower_probability >= self.upper_probability:
            raise ValidationError(
                "lower_probability must be less than upper_probability",
                field="lower_probability",
            )
        self.blanks = require_blank_policy(blanks)

    def validate(self, data: object) -> None:
        read_frame(data, blanks=self.blanks)

    def execute(self, data: object) -> AnalysisResult:
        frame = read_frame(data, blanks=self.blanks)
        values = frame.columns[frame.names.index(self.column)]
        flagged, lower, upper = outlier_flags_percentile(
            values,
            lower_probability=self.lower_probability,
            upper_probability=self.upper_probability,
        )
        column_evidence = run_column_outliers(
            frame,
            self.column,
            flagged,
            rule="percentile",
            parameters={
                "lower_probability": self.lower_probability,
                "upper_probability": self.upper_probability,
            },
        )
        return detection_result(
            self.name,
            blanks=self.blanks,
            frame=frame,
            evidence={
                **column_evidence,
                "lower_bound": lower,
                "upper_bound": upper,
            },
        )
