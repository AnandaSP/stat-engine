"""Replace missing numeric cells with the column arithmetic mean.

The mean uses only observed numbers in that column. A column with no
observed number is left missing. Non-numeric columns are skipped when the
scope is the whole frame, and rejected when they were named explicitly.
The caller's frame is not modified. Filled values are identical, so this
reduces the column's variance. It does not restore a distribution.
"""

from __future__ import annotations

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
    FrameCopy,
    numeric_column,
    observed_numbers,
    read_frame,
    require_blank_policy,
    selected_names,
)
from stat_engine.descriptive._numeric import arithmetic_mean
from stat_engine.profiling._table import is_missing

_LIMITATIONS = (
    "Each filled cell is the observed column mean.",
    "Identical filled values reduce variance.",
    "This does not restore the distribution of the missing values.",
)


class MeanImputation(Algorithm[object, DatasetChangeResult]):
    """Fill missing numeric cells with the observed arithmetic mean.

    ``metadata["modifies_dataset"]`` is true. The new columns are
    ``dataset_columns`` and ``dataset_values``.
    """

    name = "mean_imputation"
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
        """Return a new frame with numeric gaps filled by column means."""
        frame = read_frame(data, blanks=self.blanks)
        explicit = self.columns is not None
        chosen = selected_names(frame, self.columns)
        if explicit:
            require_explicit_numeric(frame, chosen)
        columns, changed, affected, skipped, warnings = fill_columns(
            frame.names,
            frame.columns,
            chosen,
            lambda name, values: mean_fill(name, values, explicit=explicit),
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


def mean_fill(
    name: str,
    values: tuple[object, ...],
    *,
    explicit: bool,
) -> ColumnFill:
    """Return the mean-filled column, or a skip when the mean is undefined."""
    if not numeric_column(values):
        return skip_non_numeric(name, values, explicit=explicit, method="mean")
    observed = observed_numbers(values)
    if not observed:
        return skip_empty(name, values, method="mean")
    mean = arithmetic_mean(observed)
    filled = tuple(mean if is_missing(value) else value for value in values)
    changed = sum(1 for value in values if is_missing(value))
    return ColumnFill(values=filled, changed=changed)


def require_explicit_numeric(frame: FrameCopy, chosen: Sequence[str]) -> None:
    """Reject a requested column that contains a non-numeric observation."""
    for name in chosen:
        values = frame.columns[frame.names.index(name)]
        observed = [value for value in values if not is_missing(value)]
        if observed and not numeric_column(values):
            raise ValidationError(
                f"column {name!r} is not numeric",
                field=name,
            )


def skip_non_numeric(
    name: str,
    values: tuple[object, ...],
    *,
    explicit: bool,
    method: str,
) -> ColumnFill:
    """Skip, or reject, a column that is not numeric."""
    if not any(not is_missing(value) for value in values):
        return skip_empty(name, values, method=method)
    if explicit:
        raise ValidationError(f"column {name!r} is not numeric", field=name)
    return ColumnFill(
        values=values,
        skipped="not numeric",
        warning=f"Skipped {name}: {method} imputation applies only to numbers.",
    )


def skip_empty(name: str, values: tuple[object, ...], *, method: str) -> ColumnFill:
    """Leave a column missing when it has no observed value."""
    return ColumnFill(
        values=values,
        skipped="no observed values",
        warning=f"Skipped {name}: there is no observed value for {method} imputation.",
    )
