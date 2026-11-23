"""Box-Cox and Yeo-Johnson power maps and likelihood grids."""

from __future__ import annotations

from typing import cast

import numpy as np

from stat_engine.transformations._array import FloatArray

_LAMBDA_GRID = np.linspace(-2.0, 2.0, 401)


def boxcox_forward(values: FloatArray, lambdas: FloatArray) -> FloatArray:
    """Apply Box-Cox with one lambda per column."""
    shifted = values
    result = np.empty_like(shifted)
    for column in range(shifted.shape[1]):
        column_values = shifted[:, column]
        lambda_value = float(lambdas[column])
        result[:, column] = _boxcox_column(column_values, lambda_value)
    return result


def boxcox_inverse(values: FloatArray, lambdas: FloatArray) -> FloatArray:
    result = np.empty_like(values)
    for column in range(values.shape[1]):
        lambda_value = float(lambdas[column])
        result[:, column] = _boxcox_inverse_column(values[:, column], lambda_value)
    return result


def yeo_johnson_forward(values: FloatArray, lambdas: FloatArray) -> FloatArray:
    result = np.empty_like(values)
    for column in range(values.shape[1]):
        result[:, column] = _yeo_johnson_column(
            values[:, column],
            float(lambdas[column]),
        )
    return result


def yeo_johnson_inverse(values: FloatArray, lambdas: FloatArray) -> FloatArray:
    result = np.empty_like(values)
    for column in range(values.shape[1]):
        result[:, column] = _yeo_johnson_inverse_column(
            values[:, column],
            float(lambdas[column]),
        )
    return result


def estimate_boxcox_lambdas(
    values: FloatArray,
    *,
    grid: np.ndarray | None = None,
) -> FloatArray:
    candidates = _LAMBDA_GRID if grid is None else grid
    lambdas = np.empty(values.shape[1], dtype=np.float64)
    for column in range(values.shape[1]):
        column_values = values[:, column]
        best = candidates[0]
        best_score = float("-inf")
        for candidate in candidates:
            score = _boxcox_log_likelihood(column_values, float(candidate))
            if score > best_score:
                best_score = score
                best = candidate
        lambdas[column] = best
    return lambdas


def estimate_yeo_johnson_lambdas(
    values: FloatArray,
    *,
    grid: np.ndarray | None = None,
) -> FloatArray:
    candidates = _LAMBDA_GRID if grid is None else grid
    lambdas = np.empty(values.shape[1], dtype=np.float64)
    for column in range(values.shape[1]):
        column_values = values[:, column]
        best = candidates[0]
        best_score = float("-inf")
        for candidate in candidates:
            score = _yeo_johnson_log_likelihood(column_values, float(candidate))
            if score > best_score:
                best_score = score
                best = candidate
        lambdas[column] = best
    return lambdas


def _boxcox_column(values: np.ndarray, lambda_value: float) -> np.ndarray:
    if lambda_value == 0.0:
        return cast(np.ndarray, np.log(values))
    return cast(np.ndarray, (np.power(values, lambda_value) - 1.0) / lambda_value)


def _boxcox_inverse_column(values: np.ndarray, lambda_value: float) -> np.ndarray:
    if lambda_value == 0.0:
        return cast(np.ndarray, np.exp(values))
    return cast(np.ndarray, np.power(lambda_value * values + 1.0, 1.0 / lambda_value))


def _yeo_johnson_column(values: np.ndarray, lambda_value: float) -> np.ndarray:
    positive = values >= 0.0
    result = np.empty_like(values)
    if lambda_value == 0.0:
        result[positive] = np.log1p(values[positive])
    else:
        result[positive] = (
            np.power(values[positive] + 1.0, lambda_value) - 1.0
        ) / lambda_value
    negative = ~positive
    if lambda_value == 2.0:
        result[negative] = -np.log1p(-values[negative])
    else:
        result[negative] = -(
            np.power(-values[negative] + 1.0, 2.0 - lambda_value) - 1.0
        ) / (2.0 - lambda_value)
    return result


def _yeo_johnson_inverse_column(values: np.ndarray, lambda_value: float) -> np.ndarray:
    positive = values >= 0.0
    result = np.empty_like(values)
    if lambda_value == 0.0:
        result[positive] = np.expm1(values[positive])
    else:
        result[positive] = (
            np.power(lambda_value * values[positive] + 1.0, 1.0 / lambda_value) - 1.0
        )
    negative = ~positive
    if lambda_value == 2.0:
        result[negative] = -np.expm1(-values[negative])
    else:
        result[negative] = 1.0 - np.power(
            (-(2.0 - lambda_value) * values[negative] + 1.0),
            1.0 / (2.0 - lambda_value),
        )
    return result


def _boxcox_log_likelihood(values: np.ndarray, lambda_value: float) -> float:
    transformed = _boxcox_column(values, lambda_value)
    variance = float(np.var(transformed, ddof=0))
    if variance <= 0.0:
        return float("-inf")
    n = values.shape[0]
    log_term = (lambda_value - 1.0) * float(np.sum(np.log(values)))
    return float(-0.5 * n * np.log(variance) + log_term)


def _yeo_johnson_log_likelihood(values: np.ndarray, lambda_value: float) -> float:
    transformed = _yeo_johnson_column(values, lambda_value)
    variance = float(np.var(transformed, ddof=0))
    if variance <= 0.0:
        return float("-inf")
    positive = values >= 0.0
    negative = ~positive
    log_jacobian = 0.0
    if np.any(positive):
        log_jacobian += (lambda_value - 1.0) * float(
            np.sum(np.log(values[positive] + 1.0))
        )
    if np.any(negative):
        log_jacobian += (1.0 - lambda_value) * float(
            np.sum(np.log(-values[negative] + 1.0))
        )
    n = values.shape[0]
    return float(-0.5 * n * np.log(variance) + log_jacobian)
