"""Categories that appear rarely in one column.

A category is rare when its count is below ``minimum_count`` or its share
is below ``minimum_proportion``. Missing cells are excluded from the
denominator. Nothing is merged or deleted.
"""

from __future__ import annotations

from collections import Counter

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
from stat_engine.profiling._table import is_missing


class RareCategoryDetector(Algorithm[object, AnalysisResult]):
    """Report infrequent category levels."""

    name = "rare_category_detector"

    def __init__(
        self,
        column: str,
        *,
        minimum_count: int = 5,
        minimum_proportion: float = 0.01,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
        self.column = require_column(column)
        self.minimum_count = _require_count(minimum_count)
        self.minimum_proportion = _require_proportion(minimum_proportion)
        self.blanks = require_blank_policy(blanks)

    def validate(self, data: object) -> None:
        read_frame(data, blanks=self.blanks)

    def execute(self, data: object) -> AnalysisResult:
        frame = read_frame(data, blanks=self.blanks)
        values = frame.columns[frame.names.index(self.column)]
        observed = [value for value in values if not is_missing(value)]
        total = len(observed)
        counts = Counter(observed)
        rare = []
        for level, count in sorted(counts.items(), key=lambda item: item[1]):
            proportion = 0.0 if total == 0 else count / total
            if count < self.minimum_count or proportion < self.minimum_proportion:
                rare.append(
                    {
                        "level": level,
                        "count": count,
                        "proportion": proportion,
                    }
                )
        return detection_result(
            self.name,
            blanks=self.blanks,
            frame=frame,
            evidence={
                "column": self.column,
                "minimum_count": self.minimum_count,
                "minimum_proportion": self.minimum_proportion,
                "observed_count": total,
                "rare_levels": tuple(rare),
            },
            limitations=(
                "Rare levels are reported only. They are not merged or removed.",
            ),
        )


def _require_count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError("minimum_count must be an integer", field="minimum_count")
    if value < 1:
        raise ValidationError("minimum_count must be at least 1", field="minimum_count")
    return value


def _require_proportion(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(
            "minimum_proportion must be a real number",
            field="minimum_proportion",
        )
    if not 0.0 <= float(value) <= 1.0:
        raise ValidationError(
            "minimum_proportion must be between 0 and 1",
            field="minimum_proportion",
        )
    return float(value)
