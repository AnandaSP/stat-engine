"""Apply a per-column fill to a copied frame.

The input frame is not updated. Each imputer returns new column tuples.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from stat_engine.data_quality.missing_data._result import (
    DatasetChangeResult,
    transform_result,
)
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    FrameCopy,
    missing_cells,
)
from stat_engine.profiling._table import is_missing


@dataclass(frozen=True)
class ColumnFill:
    """Replacement column, or a reason the column was left unchanged."""

    values: tuple[object, ...]
    changed: int = 0
    skipped: str | None = None
    warning: str | None = None


def fill_columns(
    names: Sequence[str],
    columns: Sequence[tuple[object, ...]],
    selected: Sequence[str],
    fill: Callable[[str, tuple[object, ...]], ColumnFill],
) -> tuple[
    tuple[tuple[object, ...], ...],
    int,
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
]:
    """Return new columns, cells changed, affected names, skips, and warnings."""
    by_name = dict(zip(names, columns, strict=True))
    changed_total = 0
    affected: list[str] = []
    skipped: list[str] = []
    warnings: list[str] = []
    rebuilt: list[tuple[object, ...]] = []
    for name, column in zip(names, columns, strict=True):
        if name not in selected:
            rebuilt.append(column)
            continue
        result = fill(name, by_name[name])
        if result.skipped is not None:
            rebuilt.append(column)
            skipped.append(name)
            if result.warning is not None:
                warnings.append(result.warning)
            continue
        rebuilt.append(result.values)
        changed_total += result.changed
        if result.changed:
            affected.append(name)
        if result.warning is not None:
            warnings.append(result.warning)
    return (
        tuple(rebuilt),
        changed_total,
        tuple(affected),
        tuple(skipped),
        tuple(warnings),
    )


def finish_transform(
    algorithm_name: str,
    frame: FrameCopy,
    *,
    blanks: BlankStringPolicy,
    columns: Sequence[Sequence[object]],
    changed: int,
    affected: Sequence[str],
    skipped: Sequence[str],
    warnings: Sequence[str],
    explicit: bool,
    limitations: Sequence[str],
    evidence: dict[str, object] | None = None,
) -> DatasetChangeResult:
    """Attach the standard change record to a new column-major table."""
    details: dict[str, object] = {
        "column_scope": "explicit" if explicit else "all",
        "columns_skipped": tuple(skipped),
    }
    if evidence is not None:
        details.update(evidence)
    return transform_result(
        algorithm_name,
        blanks=blanks,
        method=algorithm_name,
        names=frame.names,
        columns=columns,
        original_missing_count=missing_cells(frame),
        resulting_missing_count=count_missing(columns),
        number_changed=changed,
        columns_affected=affected,
        warnings=warnings,
        limitations=limitations,
        evidence=details,
    )


def count_missing(columns: Sequence[Sequence[object]]) -> int:
    """Return the number of missing cells in a column-major table."""
    return sum(1 for column in columns for value in column if is_missing(value))


def replace_where_missing(
    values: tuple[object, ...],
    replacement: Callable[[int], object],
) -> tuple[tuple[object, ...], int]:
    """Replace missing cells. ``replacement`` is called once per missing row."""
    filled: list[object] = []
    changed = 0
    for index, value in enumerate(values):
        if is_missing(value):
            filled.append(replacement(index))
            changed += 1
        else:
            filled.append(value)
    return tuple(filled), changed
