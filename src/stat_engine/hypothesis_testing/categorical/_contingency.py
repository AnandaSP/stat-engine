"""Contingency-table parsing and Pearson chi-square pieces."""

from __future__ import annotations

import math
from collections.abc import Sequence

from stat_engine.core.errors import ValidationError
from stat_engine.distributions.continuous.chi_square import ChiSquare


def require_count_table(data: object, *, field: str = "data") -> list[list[float]]:
    """Return a non-empty 2-D table of nonnegative counts."""
    if not isinstance(data, Sequence) or isinstance(data, (str, bytes)):
        raise ValidationError(
            f"{field} must be a two-dimensional table of counts",
            field=field,
        )
    rows: list[list[float]] = []
    for row_index, row in enumerate(data):
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
            raise ValidationError(
                f"{field}[{row_index}] must be a row of counts",
                field=f"{field}[{row_index}]",
            )
        converted: list[float] = []
        for col_index, value in enumerate(row):
            count = _require_count(value, field=f"{field}[{row_index}][{col_index}]")
            converted.append(count)
        if not converted:
            raise ValidationError(
                f"{field} must contain at least one column",
                field=field,
            )
        rows.append(converted)
    if not rows:
        raise ValidationError(f"{field} must contain at least one row", field=field)
    width = len(rows[0])
    for row_index, row in enumerate(rows):
        if len(row) != width:
            raise ValidationError(
                f"{field} rows must have equal length",
                field=f"{field}[{row_index}]",
            )
    if sum(sum(row) for row in rows) <= 0.0:
        raise ValidationError(f"{field} total count must be positive", field=field)
    return rows


def require_two_by_two(table: list[list[float]], *, field: str = "data") -> None:
    if len(table) != 2 or len(table[0]) != 2:
        raise ValidationError(f"{field} must be a 2 by 2 table", field=field)


def require_positive_integer_counts(sequence: object, *, field: str) -> list[float]:
    if not isinstance(sequence, Sequence) or isinstance(sequence, (str, bytes)):
        raise ValidationError(f"{field} must be a sequence of counts", field=field)
    if len(sequence) < 1:
        raise ValidationError(f"{field} must not be empty", field=field)
    return [
        _require_count(value, field=f"{field}[{index}]")
        for index, value in enumerate(sequence)
    ]


def independence_expected_frequencies(table: list[list[float]]) -> list[list[float]]:
    """Expected cell counts under independence (2-D table)."""
    row_totals = [sum(row) for row in table]
    column_totals = [
        sum(table[row][col] for row in range(len(table)))
        for col in range(len(table[0]))
    ]
    total = sum(row_totals)
    return [
        [
            row_totals[row] * column_totals[col] / total
            for col in range(len(table[0]))
        ]
        for row in range(len(table))
    ]


def pearson_chi_square(
    observed: Sequence[float],
    expected: Sequence[float],
    *,
    degrees_of_freedom: float,
) -> tuple[float, float]:
    """Return chi-square statistic and upper-tail p-value."""
    if len(observed) != len(expected):
        raise ValidationError(
            "observed and expected must have the same length",
            field="data",
        )
    statistic = 0.0
    for observed_count, expected_count in zip(observed, expected, strict=True):
        if expected_count <= 0.0:
            raise ValidationError(
                "expected frequencies must be positive",
                field="data",
            )
        difference = observed_count - expected_count
        statistic += difference * difference / expected_count
    p_value = 1.0 - ChiSquare(degrees_of_freedom).cdf(statistic)
    return statistic, max(0.0, min(1.0, p_value))


def flatten(table: list[list[float]]) -> list[float]:
    return [value for row in table for value in row]


def yates_adjust_observed(
    observed_table: list[list[float]],
    expected_table: list[list[float]],
) -> list[list[float]]:
    """Return a copy with Yates continuity correction toward expected."""
    adjusted: list[list[float]] = []
    for row_observed, row_expected in zip(observed_table, expected_table, strict=True):
        new_row: list[float] = []
        for observed, expected in zip(row_observed, row_expected, strict=True):
            difference = expected - observed
            if difference > 0:
                direction = 1.0
            elif difference < 0:
                direction = -1.0
            else:
                direction = 0.0
            shift = min(0.5, abs(difference)) * direction
            new_row.append(observed + shift)
        adjusted.append(new_row)
    return adjusted


def independence_degrees_of_freedom(table: list[list[float]]) -> int:
    rows = len(table)
    columns = len(table[0])
    return (rows - 1) * (columns - 1)


def _require_count(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} must be a nonnegative number", field=field)
    if not math.isfinite(float(value)):
        raise ValidationError(f"{field} must be finite", field=field)
    number = float(value)
    if number < 0.0:
        raise ValidationError(f"{field} must be nonnegative", field=field)
    return number