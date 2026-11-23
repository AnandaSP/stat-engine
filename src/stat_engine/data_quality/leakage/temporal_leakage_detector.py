"""Heuristic signals that features may use future information.

Rows are ordered by ``time_column``. A feature that closely matches the
target on the next row may indicate lookahead. Findings are potential
leakage only.
"""

from __future__ import annotations

from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.data_quality._quality import detection_result
from stat_engine.data_quality.leakage.target_leakage_detector import (
    _overlap_fraction,
    _pearson_pair,
    _require_threshold,
)
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    FrameCopy,
    read_frame,
    require_blank_policy,
    selected_names,
)
from stat_engine.data_quality.outliers._outliers import require_column
from stat_engine.profiling._table import is_missing


class TemporalLeakageDetector(Algorithm[object, AnalysisResult]):
    """Screen ordered rows for potential temporal leakage."""

    name = "temporal_leakage_detector"

    def __init__(
        self,
        time_column: str,
        target: str,
        *,
        features: Sequence[str] | None = None,
        shift_overlap_threshold: float = 0.8,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
        self.time_column = require_column(time_column)
        self.target = require_column(target)
        self.features = features
        self.shift_overlap_threshold = _require_threshold(
            shift_overlap_threshold,
            field="shift_overlap_threshold",
        )
        self.blanks = require_blank_policy(blanks)

    def validate(self, data: object) -> None:
        frame = read_frame(data, blanks=self.blanks)
        for name in (self.time_column, self.target):
            if name not in frame.names:
                raise ValidationError(
                    f"column {name!r} is not in the frame",
                    field="time_column" if name == self.time_column else "target",
                )

    def execute(self, data: object) -> AnalysisResult:
        frame = read_frame(data, blanks=self.blanks)
        order = _time_order(frame, self.time_column)
        target = _reorder(frame.columns[frame.names.index(self.target)], order)
        candidates = [
            name
            for name in selected_names(frame, self.features)
            if name not in {self.time_column, self.target}
        ]
        findings: list[dict[str, object]] = []
        shifted_target = target[1:]
        for name in candidates:
            feature = _reorder(frame.columns[frame.names.index(name)], order)
            aligned_feature = feature[:-1]
            overlap = _overlap_fraction(shifted_target, aligned_feature)
            if overlap is not None and overlap >= self.shift_overlap_threshold:
                findings.append(
                    {
                        "column": name,
                        "signal": "feature_aligns_with_next_row_target",
                        "confidence": "moderate",
                        "shift_overlap_fraction": overlap,
                    }
                )
            correlation = _pearson_pair(aligned_feature, shifted_target)
            if correlation is not None and correlation >= 0.95:
                findings.append(
                    {
                        "column": name,
                        "signal": "feature_correlates_with_next_row_target",
                        "confidence": "moderate",
                        "correlation_with_shifted_target": correlation,
                    }
                )
        return detection_result(
            self.name,
            blanks=self.blanks,
            frame=frame,
            evidence={
                "time_column": self.time_column,
                "target": self.target,
                "row_order": order,
                "features_screened": tuple(candidates),
                "potential_leakage": tuple(findings),
            },
            limitations=(
                "Ordering uses comparable time values only. "
                "Unparseable time rows are sorted last.",
                "Shift checks are heuristic and do not prove causal leakage.",
            ),
        )


def _time_order(frame: FrameCopy, time_column: str) -> tuple[int, ...]:
    values = frame.columns[frame.names.index(time_column)]
    indexed = [(index, values[index]) for index in range(frame.row_count)]
    indexed.sort(key=lambda item: (_sort_key(item[1]), item[0]))
    return tuple(index for index, _value in indexed)


def _sort_key(value: object) -> tuple[int, object]:
    if is_missing(value):
        return (1, "")
    return (0, value)


def _reorder(values: tuple[object, ...], order: Sequence[int]) -> tuple[object, ...]:
    return tuple(values[index] for index in order)
