"""GLM input parsing."""

from __future__ import annotations

from stat_engine.core.errors import ValidationError
from stat_engine.regression.linear._sample import require_multiple_regression_input


def require_binary_response(
    response: list[float],
    *,
    field: str = "response",
) -> None:
    for value in response:
        if value not in (0.0, 1.0):
            raise ValidationError(
                "logistic regression requires binary values in {0, 1}",
                field=field,
            )


def require_count_response(
    response: list[float],
    *,
    field: str = "response",
) -> None:
    for value in response:
        if value < 0.0:
            raise ValidationError(
                "count regression requires non-negative responses",
                field=field,
            )


def require_logistic_regression_input(
    data: object,
) -> tuple[list[float], list[list[float]], int]:
    response, predictors, missing = require_multiple_regression_input(data)
    require_binary_response(response)
    return response, predictors, missing


def require_poisson_regression_input(
    data: object,
) -> tuple[list[float], list[list[float]], int]:
    response, predictors, missing = require_multiple_regression_input(data)
    require_count_response(response)
    return response, predictors, missing


def require_negative_binomial_regression_input(
    data: object,
) -> tuple[list[float], list[list[float]], int]:
    response, predictors, missing = require_multiple_regression_input(data)
    require_count_response(response)
    return response, predictors, missing