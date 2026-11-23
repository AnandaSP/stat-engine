"""Replace each missing cell with a draw from that column's observed values.

Draws are independent and with replacement. They use the supplied
``random.Random`` generator when one is given. Without a generator the draw
is unseeded and the result says so. A column with no observed value is left
missing. The caller's frame is not modified. These draws match the observed
marginal of one column. They do not preserve relationships between columns.
"""

from __future__ import annotations

import random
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


class RandomSampleImputation(Algorithm[object, DatasetChangeResult]):
    """Fill missing cells by sampling the observed values of the same column.

    ``metadata["modifies_dataset"]`` is true.
    ``metadata["evidence"]["seeded"]`` records whether a generator was supplied.
    """

    name = "random_sample_imputation"
    result_type = DatasetChangeResult

    def __init__(
        self,
        *,
        generator: random.Random | None = None,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
        columns: Sequence[str] | None = None,
    ) -> None:
        if generator is not None and not isinstance(generator, random.Random):
            raise ValidationError(
                "generator must be a random.Random",
                field="generator",
            )
        self.generator = generator
        self.blanks = require_blank_policy(blanks)
        self.columns = columns

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when the frame or column scope is unusable."""
        frame = read_frame(data, blanks=self.blanks)
        selected_names(frame, self.columns)

    def execute(self, data: object) -> DatasetChangeResult:
        """Return a new frame with gaps filled by observed-value draws."""
        frame = read_frame(data, blanks=self.blanks)
        explicit = self.columns is not None
        chosen = selected_names(frame, self.columns)
        generator = self.generator
        warnings: list[str] = []
        seeded = generator is not None
        if generator is None:
            generator = random.Random()
            warnings.append("The random sample was not seeded.")

        def fill(name: str, values: tuple[object, ...]) -> ColumnFill:
            return _sample_fill(name, values, generator=generator)

        columns, changed, affected, skipped, fill_warnings = fill_columns(
            frame.names,
            frame.columns,
            chosen,
            fill,
        )
        warnings.extend(fill_warnings)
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
                "Each filled cell is drawn independently from that column's "
                "observed values.",
                "Draws do not preserve relationships between columns.",
            ),
            evidence={"seeded": seeded},
        )


def _sample_fill(
    name: str,
    values: tuple[object, ...],
    *,
    generator: random.Random,
) -> ColumnFill:
    observed = [value for value in values if not is_missing(value)]
    if not observed:
        return ColumnFill(
            values=values,
            skipped="no observed values",
            warning=(
                f"Skipped {name}: there is no observed value for "
                "random-sample imputation."
            ),
        )
    filled = tuple(
        generator.choice(observed) if is_missing(value) else value for value in values
    )
    changed = sum(1 for value in values if is_missing(value))
    return ColumnFill(values=filled, changed=changed)
