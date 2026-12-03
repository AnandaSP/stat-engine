"""Yule--Walker AR coefficient estimates."""

from __future__ import annotations

import numpy as np


def yule_walker(
    series: np.ndarray,
    *,
    order: int,
    adjusted: bool = True,
    demean: bool = True,
) -> tuple[np.ndarray, float]:
    """Return AR coefficients and residual scale for the given order."""
    x = np.asarray(series, dtype=float)
    if demean:
        x = x - float(x.mean())
    n = len(x)
    autocov = np.zeros(order + 1)
    autocov[0] = float(np.dot(x, x) / n)
    for lag in range(1, order + 1):
        divisor = n - lag if adjusted else n
        autocov[lag] = float(np.dot(x[:-lag], x[lag:]) / divisor)
    matrix = np.array(
        [[autocov[abs(i - j)] for j in range(order)] for i in range(order)],
        dtype=float,
    )
    rhs = autocov[1 : order + 1]
    coefficients = np.linalg.solve(matrix, rhs)
    return coefficients, float(autocov[0])


def pacf_via_yule_walker(
    series: np.ndarray,
    *,
    nlags: int,
    adjusted: bool = True,
) -> np.ndarray:
    values = np.ones(nlags + 1)
    for lag in range(1, nlags + 1):
        coefficients, _scale = yule_walker(
            series,
            order=lag,
            adjusted=adjusted,
        )
        values[lag] = float(coefficients[-1])
    return values