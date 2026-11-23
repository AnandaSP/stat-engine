"""String cells that do not match a regular expression."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.data_quality._quality import detection_result
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    read_frame,
    require_blank_policy,
)
from stat_engine.data_quality.outliers._outliers import require_column
from stat_engine.data_quality.validity._validity import regex_violations, require_regex


class RegexValidation(Algorithm[object, AnalysisResult]):
    """Report string cells that fail ``pattern``."""

    name = "regex_validation"

    def __init__(
        self,
        column: str,
        pattern: str,
        *,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
        self.column = require_column(column)
        self.pattern = require_regex(pattern)
        self.blanks = require_blank_policy(blanks)

    def validate(self, data: object) -> None:
        read_frame(data, blanks=self.blanks)

    def execute(self, data: object) -> AnalysisResult:
        frame = read_frame(data, blanks=self.blanks)
        values = frame.columns[frame.names.index(self.column)]
        violations = regex_violations(
            values,
            column=self.column,
            pattern=self.pattern,
        )
        return detection_result(
            self.name,
            blanks=self.blanks,
            frame=frame,
            evidence={
                "column": self.column,
                "pattern": self.pattern.pattern,
                "violation_count": len(violations),
                "violations": violations,
            },
            limitations=("The pattern must match the whole cell using fullmatch.",),
        )
