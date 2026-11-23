"""Numeric outlier rules on one column.

Outliers are reported by row index. No row is deleted.
"""

from __future__ import annotations

import math
from typing import cast

from stat_engine.core.errors import ValidationError
from stat_engine.data_quality.missing_data._table import (
    FrameCopy,
    is_number,
    numeric_column,
)
from stat_engine.descriptive._numeric import arithmetic_mean
from stat_engine.descriptive.mad import median_absolute_deviation
from stat_engine.descriptive.quantile import linear_quantile
from stat_engine.descriptive.variance import VarianceKind, calculate_variance
from stat_engine.profiling._table import is_missing

_MODIFIED_Z_SCALE = 0.6745


def require_column(column: object) -> str:
    if not isinstance(column, str) or column == "":
        raise ValidationError("column must be a non-empty string", field="column")
    return column


def outlier_flags_iqr(
    values: tuple[object, ...],
    *,
    multiplier: float,
) -> tuple[list[dict[str, object]], float, float]:
    numbers = _indexed_numbers(values)
    if len(numbers) < 4:
        return [], float("nan"), float("nan")
    ordered = [value for _index, value in numbers]
    low_q = linear_quantile(ordered, 0.25)
    high_q = linear_quantile(ordered, 0.75)
    spread = high_q - low_q
    lower = low_q - multiplier * spread
    upper = high_q + multiplier * spread
    flagged: list[dict[str, object]] = []
    for index, value in numbers:
        if value < lower or value > upper:
            flagged.append(
                {
                    "row_index": index,
                    "value": value,
                    "lower_fence": lower,
                    "upper_fence": upper,
                    "score": max(lower - value, value - upper, 0.0),
                }
            )
    return flagged, lower, upper


def outlier_flags_z_score(
    values: tuple[object, ...],
    *,
    threshold: float,
) -> list[dict[str, object]]:
    numbers = _indexed_numbers(values)
    if len(numbers) < 2:
        return []
    ordered = [value for _index, value in numbers]
    mean = arithmetic_mean(ordered)
    variance, _divisor = calculate_variance(ordered, kind=VarianceKind.SAMPLE)
    if variance == 0.0:
        return []
    scale = math.sqrt(variance)
    flagged: list[dict[str, object]] = []
    for index, value in numbers:
        score = abs(value - mean) / scale
        if score > threshold:
            flagged.append(
                {
                    "row_index": index,
                    "value": value,
                    "z_score": score,
                    "threshold": threshold,
                }
            )
    return flagged


def outlier_flags_modified_z(
    values: tuple[object, ...],
    *,
    threshold: float,
) -> list[dict[str, object]]:
    numbers = _indexed_numbers(values)
    if len(numbers) < 2:
        return []
    ordered = [value for _index, value in numbers]
    center = linear_quantile(ordered, 0.5)
    mad = median_absolute_deviation(ordered)
    if mad == 0.0:
        return []
    flagged: list[dict[str, object]] = []
    for index, value in numbers:
        score = _MODIFIED_Z_SCALE * abs(value - center) / mad
        if score > threshold:
            flagged.append(
                {
                    "row_index": index,
                    "value": value,
                    "modified_z_score": score,
                    "threshold": threshold,
                }
            )
    return flagged


def outlier_flags_percentile(
    values: tuple[object, ...],
    *,
    lower_probability: float,
    upper_probability: float,
) -> tuple[list[dict[str, object]], float, float]:
    numbers = _indexed_numbers(values)
    if not numbers:
        return [], float("nan"), float("nan")
    ordered = [value for _index, value in numbers]
    lower = linear_quantile(ordered, lower_probability)
    upper = linear_quantile(ordered, upper_probability)
    flagged: list[dict[str, object]] = []
    for index, value in numbers:
        if value < lower or value > upper:
            flagged.append(
                {
                    "row_index": index,
                    "value": value,
                    "lower_bound": lower,
                    "upper_bound": upper,
                }
            )
    return flagged, lower, upper


def run_column_outliers(
    frame: FrameCopy,
    column: str,
    flagged: list[dict[str, object]],
    *,
    rule: str,
    parameters: dict[str, object],
) -> dict[str, object]:
    values = frame.columns[frame.names.index(column)]
    if not numeric_column(values):
        raise ValidationError(f"column {column!r} is not numeric", field="column")
    enriched = [{**item, "column": column} for item in flagged]
    return {
        "column": column,
        "rule": rule,
        "parameters": parameters,
        "flagged_count": len(enriched),
        "flagged_observations": tuple(enriched),
    }


def _indexed_numbers(values: tuple[object, ...]) -> list[tuple[int, float]]:
    pairs: list[tuple[int, float]] = []
    for index, value in enumerate(values):
        if is_missing(value) or not is_number(value):
            continue
        pairs.append((index, float(cast(int | float, value))))
    return pairs


def validate_probability(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a real number", field=name)
    if not math.isfinite(value) or not 0.0 <= float(value) <= 1.0:
        raise ValidationError(f"{name} must be between 0 and 1", field=name)
    if float(value) >= 1.0 and name == "lower_probability":
        raise ValidationError(f"{name} must be less than 1", field=name)
    return float(value)
