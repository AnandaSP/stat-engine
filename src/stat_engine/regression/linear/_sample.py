"""Regression input parsing."""

from __future__ import annotations

from stat_engine.core.errors import ValidationError
from stat_engine.estimation._sample import require_numeric_sample


def require_simple_regression_input(
    data: object,
) -> tuple[list[float], list[float], int]:
    if not isinstance(data, tuple) or len(data) != 2:
        raise ValidationError(
            "data must be (response, predictor)",
            field="data",
        )
    y, missing_y = require_numeric_sample(data[0], min_size=3, field="response")
    x, missing_x = require_numeric_sample(data[1], min_size=3, field="predictor")
    if len(y) != len(x):
        raise ValidationError(
            "response and predictor must have equal length",
            field="data",
        )
    return y, x, missing_y + missing_x


def require_multiple_regression_input(
    data: object,
) -> tuple[list[float], list[list[float]], int]:
    if not isinstance(data, tuple) or len(data) != 2:
        raise ValidationError(
            "data must be (response, predictors)",
            field="data",
        )
    y, missing_y = require_numeric_sample(data[0], min_size=3, field="response")
    predictors = data[1]
    if not isinstance(predictors, tuple) or len(predictors) < 1:
        raise ValidationError(
            "predictors must be a non-empty tuple of sequences",
            field="predictors",
        )
    columns: list[list[float]] = []
    missing = missing_y
    for index, column in enumerate(predictors):
        values, miss = require_numeric_sample(
            column,
            min_size=3,
            field=f"predictors[{index}]",
        )
        if len(values) != len(y):
            raise ValidationError(
                "every predictor must match the response length",
                field=f"predictors[{index}]",
            )
        columns.append(values)
        missing += miss
    return y, columns, missing