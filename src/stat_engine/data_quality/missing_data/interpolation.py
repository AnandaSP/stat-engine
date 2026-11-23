"""Linear interpolation of missing numeric cells along row order.

Between two observed numbers, each missing cell is placed on the straight
line that joins them. Gaps before the first observed value and after the
last observed value stay missing. This does not extrapolate, sort by time,
or modify the caller's frame. It is not a forecast.
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from typing import cast

from stat_engine.core.algorithm import Algorithm
from stat_engine.data_quality.missing_data._impute import (
    ColumnFill,
    fill_columns,
    finish_transform,
)
from stat_engine.data_quality.missing_data._result import DatasetChangeResult
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    numeric_column,
    read_frame,
    require_blank_policy,
    selected_names,
)
from stat_engine.data_quality.missing_data.mean_imputation import (
    require_explicit_numeric,
    skip_non_numeric,
)
from stat_engine.profiling._table import is_missing

_LIMITATIONS = (
    "Interpolation is linear between observed numeric neighbors.",
    "Endpoints are not extrapolated, so leading and trailing gaps stay missing.",
    "Row order is used as given. This is not a forecast.",
)


class Interpolation(Algorithm[object, DatasetChangeResult]):
    """Fill interior numeric gaps by linear interpolation.

    ``metadata["modifies_dataset"]`` is true.
    """

    name = "interpolation"
    result_type = DatasetChangeResult

    def __init__(
        self,
        *,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
        columns: Sequence[str] | None = None,
    ) -> None:
        self.blanks = require_blank_policy(blanks)
        self.columns = columns

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when the frame or column scope is unusable."""
        frame = read_frame(data, blanks=self.blanks)
        chosen = selected_names(frame, self.columns)
        if self.columns is not None:
            require_explicit_numeric(frame, chosen)

    def execute(self, data: object) -> DatasetChangeResult:
        """Return a new frame with interior numeric gaps interpolated."""
        frame = read_frame(data, blanks=self.blanks)
        explicit = self.columns is not None
        chosen = selected_names(frame, self.columns)
        if explicit:
            require_explicit_numeric(frame, chosen)
        columns, changed, affected, skipped, warnings = fill_columns(
            frame.names,
            frame.columns,
            chosen,
            lambda name, values: _interpolate(name, values, explicit=explicit),
        )
        return finish_transform(
            self.name,
            frame,
            blanks=self.blanks,
            columns=columns,
            changed=changed,
            affected=affected,
            skipped=skipped,
            warnings=warnings,
            explicit=explicit,
            limitations=_LIMITATIONS,
        )


def _interpolate(
    name: str,
    values: tuple[object, ...],
    *,
    explicit: bool,
) -> ColumnFill:
    if not numeric_column(values):
        return skip_non_numeric(
            name,
            values,
            explicit=explicit,
            method="interpolation",
        )
    observed = [
        (index, float(cast(numbers.Real, value)))
        for index, value in enumerate(values)
        if not is_missing(value)
    ]
    if len(observed) < 2:
        return ColumnFill(
            values=values,
            skipped="fewer than two observed numbers",
            warning=(
                f"Skipped {name}: linear interpolation needs two observed numbers."
            ),
        )
    filled = list(values)
    changed = 0
    for (left_index, left), (right_index, right) in zip(
        observed,
        observed[1:],
        strict=False,
    ):
        span = right_index - left_index
        for index in range(left_index + 1, right_index):
            if not is_missing(filled[index]):
                continue
            weight = (index - left_index) / span
            filled[index] = left + weight * (right - left)
            changed += 1
    return ColumnFill(values=tuple(filled), changed=changed)
