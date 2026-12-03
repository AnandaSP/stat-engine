"""Paired numeric inputs for association measures."""

from __future__ import annotations

from stat_engine.core.errors import ValidationError
from stat_engine.estimation._sample import require_numeric_sample


def require_paired_vectors(
    data: object,
    *,
    min_size: int = 2,
    field: str = "data",
) -> tuple[list[float], list[float], int]:
    if not isinstance(data, tuple) or len(data) != 2:
        raise ValidationError(
            f"{field} must be (x, y) with equal-length numeric sequences",
            field=field,
        )
    first, missing_first = require_numeric_sample(
        data[0],
        min_size=min_size,
        field=f"{field}[0]",
    )
    second, missing_second = require_numeric_sample(
        data[1],
        min_size=min_size,
        field=f"{field}[1]",
    )
    if len(first) != len(second):
        raise ValidationError(
            "x and y must have the same length after omitting missing values",
            field=field,
        )
    return first, second, missing_first + missing_second


def require_partial_input(
    data: object,
    *,
    min_size: int = 4,
) -> tuple[list[float], list[float], list[list[float]], int]:
    if not isinstance(data, tuple) or len(data) != 3:
        raise ValidationError(
            "data must be (x, y, controls) where controls is a tuple of sequences",
            field="data",
        )
    x, y, controls = data
    x_values, missing_x = require_numeric_sample(x, min_size=min_size, field="x")
    y_values, missing_y = require_numeric_sample(y, min_size=min_size, field="y")
    if len(x_values) != len(y_values):
        raise ValidationError("x and y must have equal length", field="data")
    if not isinstance(controls, tuple) or len(controls) < 1:
        raise ValidationError(
            "controls must be a non-empty tuple of covariate sequences",
            field="controls",
        )
    covariates: list[list[float]] = []
    missing = missing_x + missing_y
    length = len(x_values)
    for index, series in enumerate(controls):
        values, miss = require_numeric_sample(
            series,
            min_size=min_size,
            field=f"controls[{index}]",
        )
        if len(values) != length:
            raise ValidationError(
                "every control series must match the length of x and y",
                field=f"controls[{index}]",
            )
        covariates.append(values)
        missing += miss
    minimum = min_size + len(covariates)
    if length < minimum:
        raise ValidationError(
            f"at least {minimum} paired observations are required",
            field="data",
        )
    return x_values, y_values, covariates, missing