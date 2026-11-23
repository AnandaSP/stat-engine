"""Pearson correlation of missingness indicators.

For each column, a row contributes 1 when that cell is missing and 0 when
it is observed. The correlation is between those indicators, not between
the stored values. A column that is entirely missing or entirely observed
has no indicator variance, so its correlations are null. This does not
identify MAR or MNAR, and it does not change the dataset.
"""

from __future__ import annotations

import math

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.data_quality.missing_data._result import diagnosis_result
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    missing_cells,
    missing_flags,
    read_frame,
    require_blank_policy,
)


class MissingnessCorrelation(Algorithm[object, AnalysisResult]):
    """Correlate columns by whether each cell is missing.

    ``metadata["evidence"]["correlations"]`` is a square matrix in column
    order. ``metadata["modifies_dataset"]`` is false.
    """

    name = "missingness_correlation"

    def __init__(
        self,
        *,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
        self.blanks = require_blank_policy(blanks)

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when ``data`` is not a usable frame."""
        read_frame(data, blanks=self.blanks)

    def execute(self, data: object) -> AnalysisResult:
        """Return missingness correlations for a validated frame."""
        frame = read_frame(data, blanks=self.blanks)
        indicators = [missing_flags(column) for column in frame.columns]
        matrix: list[tuple[float | None, ...]] = []
        undefined: list[str] = []
        for left in indicators:
            row: list[float | None] = []
            for right in indicators:
                coefficient = _pearson(left, right)
                row.append(coefficient)
            matrix.append(tuple(row))
        for name, indicator in zip(frame.names, indicators, strict=True):
            if frame.row_count < 2 or len(set(indicator)) < 2:
                undefined.append(name)
        limitations = [
            "These correlations describe co-occurrence of missing cells.",
            "They do not identify MCAR, MAR, or MNAR.",
        ]
        if undefined:
            limitations.append(
                "Correlations are null for columns whose missingness does not vary."
            )
        return diagnosis_result(
            self.name,
            blanks=self.blanks,
            original_missing_count=missing_cells(frame),
            limitations=tuple(limitations),
            evidence={
                "columns": frame.names,
                "correlations": tuple(matrix),
                "undefined_columns": tuple(undefined),
            },
        )


def _pearson(left: tuple[bool, ...], right: tuple[bool, ...]) -> float | None:
    count = len(left)
    if count < 2:
        return None
    xs = [1.0 if flag else 0.0 for flag in left]
    ys = [1.0 if flag else 0.0 for flag in right]
    mean_x = math.fsum(xs) / count
    mean_y = math.fsum(ys) / count
    centered_x = [value - mean_x for value in xs]
    centered_y = [value - mean_y for value in ys]
    variance_x = math.fsum(value * value for value in centered_x)
    variance_y = math.fsum(value * value for value in centered_y)
    if variance_x == 0.0 or variance_y == 0.0:
        return None
    product = math.fsum(
        x_value * y_value
        for x_value, y_value in zip(centered_x, centered_y, strict=True)
    )
    return product / math.sqrt(variance_x * variance_y)
