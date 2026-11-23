"""Replace missing cells with one supplied constant.

``fill`` is required. It must be a boolean, integer, finite float, or
string, and it must not be a missing token. The same value is written into
every selected missing cell. The caller's frame is not modified. This does
not estimate the missing values.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.data_quality.missing_data._impute import (
    ColumnFill,
    fill_columns,
    finish_transform,
)
from stat_engine.data_quality.missing_data._result import DatasetChangeResult
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    read_frame,
    require_blank_policy,
    selected_names,
)
from stat_engine.profiling._table import is_missing


class ConstantImputation(Algorithm[object, DatasetChangeResult]):
    """Fill missing cells with ``fill``.

    ``metadata["modifies_dataset"]`` is true. ``metadata["evidence"]["fill"]``
    records the constant.
    """

    name = "constant_imputation"
    result_type = DatasetChangeResult

    def __init__(
        self,
        fill: object,
        *,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
        columns: Sequence[str] | None = None,
    ) -> None:
        self.fill = require_fill(fill)
        self.blanks = require_blank_policy(blanks)
        self.columns = columns

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when the frame or column scope is unusable."""
        frame = read_frame(data, blanks=self.blanks)
        selected_names(frame, self.columns)

    def execute(self, data: object) -> DatasetChangeResult:
        """Return a new frame with selected gaps set to ``fill``."""
        frame = read_frame(data, blanks=self.blanks)
        explicit = self.columns is not None
        chosen = selected_names(frame, self.columns)
        fill = self.fill

        def fill_column(_name: str, values: tuple[object, ...]) -> ColumnFill:
            filled = tuple(fill if is_missing(value) else value for value in values)
            changed = sum(1 for value in values if is_missing(value))
            return ColumnFill(values=filled, changed=changed)

        columns, changed, affected, skipped, warnings = fill_columns(
            frame.names,
            frame.columns,
            chosen,
            fill_column,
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
            limitations=(
                "Every selected missing cell is replaced by the same supplied value.",
                "The constant is not an estimate of the missing values.",
            ),
            evidence={"fill": self.fill},
        )


def require_fill(fill: object) -> object:
    """Return ``fill`` when it can be stored as a JSON value and is not missing."""
    if isinstance(fill, bool) or isinstance(fill, str):
        return fill
    if isinstance(fill, int):
        return fill
    if isinstance(fill, float) and math.isfinite(fill):
        return fill
    raise ValidationError(
        "fill must be a bool, int, finite float, or str",
        field="fill",
    )
