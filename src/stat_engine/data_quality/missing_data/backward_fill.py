"""Carry the next observed value backward along row order.

A missing cell becomes the nearest observed value below it in the same
column. Trailing gaps stay missing because nothing follows them. Row order
is used as given. This algorithm does not sort by a time column, and it
does not modify the caller's frame. It is not a time-series model.
"""

from __future__ import annotations

from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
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
from stat_engine.data_quality.missing_data.forward_fill import forward_fill_column

_LIMITATIONS = (
    "Backward fill uses the current row order. It does not sort by time.",
    "Trailing gaps stay missing.",
    "This is not a time-series model.",
)


class BackwardFill(Algorithm[object, DatasetChangeResult]):
    """Fill gaps from the next observed value in row order.

    ``metadata["modifies_dataset"]`` is true.
    """

    name = "backward_fill"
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
        selected_names(frame, self.columns)

    def execute(self, data: object) -> DatasetChangeResult:
        """Return a new frame with gaps carried backward."""
        frame = read_frame(data, blanks=self.blanks)
        explicit = self.columns is not None
        chosen = selected_names(frame, self.columns)
        columns, changed, affected, skipped, warnings = fill_columns(
            frame.names,
            frame.columns,
            chosen,
            lambda _name, values: _backward_fill_column(values),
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


def _backward_fill_column(values: tuple[object, ...]) -> ColumnFill:
    reversed_values = tuple(reversed(values))
    filled = forward_fill_column(reversed_values)
    return ColumnFill(
        values=tuple(reversed(filled.values)),
        changed=filled.changed,
    )
