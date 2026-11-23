"""Heuristic signals that a feature may leak the target.

Findings are labeled as potential leakage. A high overlap fraction or
correlation is evidence, not proof of leakage.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.data_quality._quality import detection_result
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    is_number,
    read_frame,
    require_blank_policy,
    selected_names,
)
from stat_engine.data_quality.outliers._outliers import require_column
from stat_engine.profiling._table import is_missing

_NAME_HINTS = ("target", "label", "outcome", "response", "y_true")


class TargetLeakageDetector(Algorithm[object, AnalysisResult]):
    """Screen columns for potential target leakage."""

    name = "target_leakage_detector"

    def __init__(
        self,
        target: str,
        *,
        features: Sequence[str] | None = None,
        overlap_threshold: float = 0.99,
        correlation_threshold: float = 0.999,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
        self.target = require_column(target)
        self.features = features
        self.overlap_threshold = _require_threshold(
            overlap_threshold,
            field="overlap_threshold",
        )
        self.correlation_threshold = _require_threshold(
            correlation_threshold,
            field="correlation_threshold",
        )
        self.blanks = require_blank_policy(blanks)

    def validate(self, data: object) -> None:
        frame = read_frame(data, blanks=self.blanks)
        if self.target not in frame.names:
            raise ValidationError(
                f"column {self.target!r} is not in the frame",
                field="target",
            )

    def execute(self, data: object) -> AnalysisResult:
        frame = read_frame(data, blanks=self.blanks)
        target_values = frame.columns[frame.names.index(self.target)]
        candidates = [
            name
            for name in selected_names(frame, self.features)
            if name != self.target
        ]
        findings: list[dict[str, object]] = []
        for name in candidates:
            values = frame.columns[frame.names.index(name)]
            overlap = _overlap_fraction(target_values, values)
            if overlap is not None and overlap >= self.overlap_threshold:
                findings.append(
                    _finding(
                        column=name,
                        signal="high_value_overlap_with_target",
                        confidence="moderate",
                        overlap_fraction=overlap,
                    )
                )
            correlation = _pearson_pair(target_values, values)
            if (
                correlation is not None
                and abs(correlation) >= self.correlation_threshold
            ):
                findings.append(
                    _finding(
                        column=name,
                        signal="near_perfect_correlation_with_target",
                        confidence="moderate",
                        correlation=correlation,
                    )
                )
            if _name_suggests_target(name, self.target):
                findings.append(
                    _finding(
                        column=name,
                        signal="column_name_may_reference_target",
                        confidence="low",
                        note="Name similarity alone is weak evidence.",
                    )
                )
        return detection_result(
            self.name,
            blanks=self.blanks,
            frame=frame,
            evidence={
                "target": self.target,
                "features_screened": tuple(candidates),
                "potential_leakage": tuple(findings),
            },
            limitations=(
                "Results report potential leakage only. "
                "Domain review is required before removing columns.",
                "Name-based signals are weak evidence on their own.",
            ),
        )


def _finding(**fields: object) -> dict[str, object]:
    return dict(fields)


def _overlap_fraction(
    target: tuple[object, ...],
    feature: tuple[object, ...],
) -> float | None:
    compared = 0
    matches = 0
    for left, right in zip(target, feature, strict=True):
        if is_missing(left) or is_missing(right):
            continue
        compared += 1
        if left == right:
            matches += 1
    if compared == 0:
        return None
    return matches / compared


def _pearson_pair(
    left: tuple[object, ...],
    right: tuple[object, ...],
) -> float | None:
    xs: list[float] = []
    ys: list[float] = []
    for a, b in zip(left, right, strict=True):
        if is_missing(a) or is_missing(b):
            continue
        if not is_number(a) or not is_number(b):
            return None
        xs.append(float(cast(int | float, a)))
        ys.append(float(cast(int | float, b)))
    if len(xs) < 2:
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x == 0.0 or den_y == 0.0:
        return None
    return num / (den_x * den_y)


def _name_suggests_target(column: str, target: str) -> bool:
    lowered = column.lower()
    target_lower = target.lower()
    if target_lower in lowered and column != target:
        return True
    return any(token in lowered for token in _NAME_HINTS)


def _require_threshold(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} must be a real number", field=field)
    if not 0.0 < float(value) <= 1.0:
        raise ValidationError(f"{field} must be between 0 and 1", field=field)
    return float(value)
