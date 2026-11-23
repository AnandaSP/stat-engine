"""Two-way contingency table.

A pair of equal-length category sequences is one observation per index.
The count n_ij is the number of rows where the first variable equals row
level i and the second equals column level j. Levels use the same ordering
as :class:`~stat_engine.descriptive.frequency_table.FrequencyTable`.

An observation is missing when either value is ``None`` or NaN. Under the
omit policy that pair is dropped. Infinity and unsupported objects are
rejected when they are present.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._categorical import (
    category_key,
    frequency_pairs,
    parse_categories,
)
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    numeric_result,
    require_missing_policy,
)


@dataclass(frozen=True)
class ContingencyData:
    """Paired categories for a contingency table."""

    rows: Sequence[object]
    columns: Sequence[object]


class ContingencyTable(Algorithm[ContingencyData, AnalysisResult]):
    """Counts for two paired categorical variables.

    ``metadata["counts"]`` is a row-major matrix aligned with
    ``metadata["row_levels"]`` and ``metadata["column_levels"]``.
    """

    name = "contingency_table"

    def __init__(
        self,
        *,
        missing: MissingValuePolicy = MissingValuePolicy.ERROR,
    ) -> None:
        self.missing = require_missing_policy(missing)

    def validate(self, data: ContingencyData) -> None:
        """Raise ``ValidationError`` when the paired sequences cannot be tabulated."""
        _pairs(data, missing=self.missing)

    def execute(self, data: ContingencyData) -> AnalysisResult:
        """Return the contingency counts for validated paired sequences."""
        paired, missing_count = _pairs(data, missing=self.missing)
        row_values = [row for row, _column in paired]
        column_values = [column for _row, column in paired]
        row_levels = [value for value, _count in frequency_pairs(row_values)]
        column_levels = [value for value, _count in frequency_pairs(column_values)]
        row_index = {
            category_key(value): index for index, value in enumerate(row_levels)
        }
        column_index = {
            category_key(value): index for index, value in enumerate(column_levels)
        }
        counts = [[0 for _column in column_levels] for _row in row_levels]
        for row, column in paired:
            row_position = row_index[category_key(row)]
            column_position = column_index[category_key(column)]
            counts[row_position][column_position] += 1
        return numeric_result(
            self.name,
            count=len(paired),
            missing_count=missing_count,
            missing=self.missing,
            statistics={
                "row_levels": row_levels,
                "column_levels": column_levels,
                "counts": counts,
            },
        )


def _pairs(
    data: object,
    *,
    missing: MissingValuePolicy,
) -> tuple[list[tuple[object, object]], int]:
    if not isinstance(data, ContingencyData):
        raise ValidationError(
            "data must be a ContingencyData pair of sequences",
            field="data",
        )
    rows = data.rows
    columns = data.columns
    if isinstance(rows, (str, bytes, bytearray)) or not isinstance(rows, Sequence):
        raise ValidationError("rows must be a sequence of categories", field="rows")
    columns_are_text = isinstance(columns, (str, bytes, bytearray))
    if columns_are_text or not isinstance(columns, Sequence):
        raise ValidationError(
            "columns must be a sequence of categories",
            field="columns",
        )
    if len(rows) != len(columns):
        raise ValidationError(
            "rows and columns must have the same length",
            field="columns",
        )
    if len(rows) == 0:
        raise ValidationError("rows must contain at least one value", field="rows")

    # Validate categories with the shared parser by splitting missing pairs first.
    kept_rows: list[object] = []
    kept_columns: list[object] = []
    missing_count = 0
    for index, (row, column) in enumerate(zip(rows, columns, strict=True)):
        row_missing = _missing_marker(row)
        column_missing = _missing_marker(column)
        if row_missing or column_missing:
            if missing is MissingValuePolicy.ERROR:
                field = "rows" if row_missing else "columns"
                raise ValidationError(
                    f"{field}[{index}] is missing",
                    field=f"{field}[{index}]",
                )
            missing_count += 1
            continue
        kept_rows.append(row)
        kept_columns.append(column)
    if not kept_rows:
        raise ValidationError(
            "rows contains no values after omitting missing values",
            field="rows",
        )

    checked_rows, _ignored = parse_categories(
        kept_rows,
        missing=MissingValuePolicy.ERROR,
        field="rows",
    )
    checked_columns, _ignored_columns = parse_categories(
        kept_columns,
        missing=MissingValuePolicy.ERROR,
        field="columns",
    )
    return list(zip(checked_rows, checked_columns, strict=True)), missing_count


def _missing_marker(value: object) -> bool:
    if value is None:
        return True
    return isinstance(value, float) and value != value
