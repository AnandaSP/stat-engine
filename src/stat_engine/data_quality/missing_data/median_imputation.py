"""Replace missing numeric cells with the column median.

The median is the type 7 linear quantile at probability 0.5, the same
definition used by :class:`~stat_engine.descriptive.median.Median`. A column
with no observed number is left missing. Non-numeric columns are skipped
for a whole-frame scope and rejected when named explicitly. The caller's
frame is not modified. Filled values are identical, so this reduces
variance. It does not restore a distribution.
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
    numeric_column,
    observed_numbers,
    read_frame,
    require_blank_policy,
    selected_names,
)
from stat_engine.data_quality.missing_data.mean_imputation import (
    require_explicit_numeric,
    skip_empty,
    skip_non_numeric,
)
from stat_engine.descriptive.quantile import linear_quantile
from stat_engine.profiling._table import is_missing

_LIMITATIONS = (
    "Each filled cell is the type 7 median of the observed column.",
    "Identical filled values reduce variance.",
    "This does not restore the distribution of the missing values.",
)


class MedianImputation(Algorithm[object, DatasetChangeResult]):
    """Fill missing numeric cells with the observed median.

    ``metadata["modifies_dataset"]`` is true. The new columns are
    ``dataset_columns`` and ``dataset_values``.
    """

    name = "median_imputation"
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
        """Return a new frame with numeric gaps filled by column medians."""
        frame = read_frame(data, blanks=self.blanks)
        explicit = self.columns is not None
        chosen = selected_names(frame, self.columns)
        if explicit:
            require_explicit_numeric(frame, chosen)
        columns, changed, affected, skipped, warnings = fill_columns(
            frame.names,
            frame.columns,
            chosen,
            lambda name, values: _median_fill(name, values, explicit=explicit),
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


def _median_fill(
    name: str,
    values: tuple[object, ...],
    *,
    explicit: bool,
) -> ColumnFill:
    if not numeric_column(values):
        return skip_non_numeric(name, values, explicit=explicit, method="median")
    observed = observed_numbers(values)
    if not observed:
        return skip_empty(name, values, method="median")
    median = linear_quantile(observed, 0.5)
    filled = tuple(median if is_missing(value) else value for value in values)
    changed = sum(1 for value in values if is_missing(value))
    return ColumnFill(values=filled, changed=changed)
