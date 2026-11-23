"""Values that are not members of an allowed set."""

from __future__ import annotations

from collections.abc import Sequence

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
from stat_engine.data_quality.validity._validity import allowed_violations


class AllowedValuesCheck(Algorithm[object, AnalysisResult]):
    """Report cells whose value is not in ``allowed``."""

    name = "allowed_values_check"

    def __init__(
        self,
        column: str,
        allowed: Sequence[object],
        *,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
        self.column = require_column(column)
        self.allowed = _require_allowed(allowed)
        self.blanks = require_blank_policy(blanks)

    def validate(self, data: object) -> None:
        read_frame(data, blanks=self.blanks)

    def execute(self, data: object) -> AnalysisResult:
        frame = read_frame(data, blanks=self.blanks)
        values = frame.columns[frame.names.index(self.column)]
        allowed = frozenset(self.allowed)
        violations = allowed_violations(values, column=self.column, allowed=allowed)
        return detection_result(
            self.name,
            blanks=self.blanks,
            frame=frame,
            evidence={
                "column": self.column,
                "allowed": self.allowed,
                "violation_count": len(violations),
                "violations": violations,
            },
            limitations=(
                "Membership uses exact equality. "
                "``1`` and ``1.0`` are different values.",
            ),
        )


def _require_allowed(values: object) -> tuple[object, ...]:
    if isinstance(values, str) or not isinstance(values, Sequence):
        raise ValidationError("allowed must be a sequence", field="allowed")
    if len(values) == 0:
        raise ValidationError(
            "allowed must contain at least one value",
            field="allowed",
        )
    return tuple(values)
