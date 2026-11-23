"""Replace missing cells with the column mode.

The mode is every observed value that attains the highest count. ``True``,
``1``, and ``1.0`` are different values. When several modes tie, the
``ties`` policy decides: ``ERROR`` refuses the column, and
``FIRST_OBSERVED`` uses the tied value that appears first in the column.
A column with no observed value is left missing. The caller's frame is not
modified. The filled label is the most frequent observation, not a
predicted category.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum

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


class ModeTiePolicy(Enum):
    """How to impute when more than one mode is tied.

    ``ERROR`` leaves the decision to the caller by rejecting the column.
    ``FIRST_OBSERVED`` uses the tied value that occurs earliest in the column.
    """

    ERROR = "error"
    FIRST_OBSERVED = "first_observed"


class ModeImputation(Algorithm[object, DatasetChangeResult]):
    """Fill missing cells with the observed mode.

    ``ties`` is recorded in the result. ``metadata["modifies_dataset"]``
    is true.
    """

    name = "mode_imputation"
    result_type = DatasetChangeResult

    def __init__(
        self,
        *,
        ties: ModeTiePolicy = ModeTiePolicy.ERROR,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
        columns: Sequence[str] | None = None,
    ) -> None:
        self.ties = _require_ties(ties)
        self.blanks = require_blank_policy(blanks)
        self.columns = columns

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when the frame or column scope is unusable."""
        frame = read_frame(data, blanks=self.blanks)
        selected_names(frame, self.columns)

    def execute(self, data: object) -> DatasetChangeResult:
        """Return a new frame with gaps filled by column modes."""
        frame = read_frame(data, blanks=self.blanks)
        explicit = self.columns is not None
        chosen = selected_names(frame, self.columns)
        columns, changed, affected, skipped, warnings = fill_columns(
            frame.names,
            frame.columns,
            chosen,
            lambda name, values: _mode_fill(name, values, ties=self.ties),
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
                "The filled value is an observed mode, not a predicted category.",
                "A tie is resolved only by the selected tie policy.",
            ),
            evidence={"tie_policy": self.ties.value},
        )


def _mode_fill(
    name: str,
    values: tuple[object, ...],
    *,
    ties: ModeTiePolicy,
) -> ColumnFill:
    observed = [value for value in values if not is_missing(value)]
    if not observed:
        return ColumnFill(
            values=values,
            skipped="no observed values",
            warning=f"Skipped {name}: there is no observed value for mode imputation.",
        )
    winners = _modes(observed)
    if len(winners) > 1 and ties is ModeTiePolicy.ERROR:
        raise ValidationError(
            f"column {name!r} has tied modes",
            field=name,
        )
    mode = winners[0]
    filled = tuple(mode if is_missing(value) else value for value in values)
    changed = sum(1 for value in values if is_missing(value))
    warning = None
    if len(winners) > 1:
        warning = f"{name}: tied modes were resolved by the first observed value."
    return ColumnFill(values=filled, changed=changed, warning=warning)


def _modes(values: Sequence[object]) -> tuple[object, ...]:
    counts: list[tuple[object, int]] = []
    for value in values:
        matched = False
        for index, (known, count) in enumerate(counts):
            if known == value:
                counts[index] = (known, count + 1)
                matched = True
                break
        if not matched:
            counts.append((value, 1))
    best = max(count for _known, count in counts)
    return tuple(known for known, count in counts if count == best)


def _require_ties(ties: object) -> ModeTiePolicy:
    if not isinstance(ties, ModeTiePolicy):
        raise ValidationError("ties must be a ModeTiePolicy", field="ties")
    return ties
