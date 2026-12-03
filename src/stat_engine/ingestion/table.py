"""In-memory table that profiling and quality code can read.

The object is not a sequence. Column access matches the DataFrame-like
contract: ``columns``, ``len``, and ``frame[name]``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from stat_engine.core.errors import ValidationError


class InMemoryTable:
    """Column-oriented table. Callers' sequences are copied."""

    def __init__(self, columns: Mapping[str, Sequence[object]]) -> None:
        if not columns:
            raise ValidationError(
                "table must contain at least one column",
                field="columns",
            )
        names = tuple(columns)
        for index, name in enumerate(names):
            if not isinstance(name, str) or name == "":
                raise ValidationError(
                    f"column label {index} must be a non-empty string",
                    field=f"columns[{index}]",
                )
        if len(set(names)) != len(names):
            raise ValidationError("column names must be unique", field="columns")
        stored: list[tuple[object, ...]] = []
        row_count: int | None = None
        for name in names:
            values = tuple(columns[name])
            if row_count is None:
                row_count = len(values)
            elif len(values) != row_count:
                raise ValidationError(
                    "columns must have the same number of rows",
                    field=name,
                )
            stored.append(values)
        self._names = names
        self._columns = tuple(stored)
        self._row_count = 0 if row_count is None else row_count

    @property
    def columns(self) -> tuple[str, ...]:
        return self._names

    def __len__(self) -> int:
        return self._row_count

    def __getitem__(self, column: str) -> tuple[object, ...]:
        if column not in self._names:
            raise ValidationError(
                f"column {column!r} is not in the frame",
                field="column",
            )
        return self._columns[self._names.index(column)]


def validate_table(table: InMemoryTable) -> None:
    """Reject an empty table. Column names were checked at construction."""
    if len(table.columns) == 0:
        raise ValidationError(
            "table must contain at least one column",
            field="columns",
        )
    if len(table) == 0:
        raise ValidationError(
            "table must contain at least one row",
            field="data",
        )
