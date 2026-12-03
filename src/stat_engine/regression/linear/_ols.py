"""Ordinary least squares fitting (no inference)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stat_engine.core.errors import ValidationError


@dataclass(frozen=True)
class OlsFit:
    """Fitted OLS model with sums of squares and basic projections."""

    coefficient_names: tuple[str, ...]
    coefficients: tuple[float, ...]
    fitted_values: tuple[float, ...]
    residuals: tuple[float, ...]
    sse: float
    sst: float
    ssr: float
    r_squared: float
    adjusted_r_squared: float
    n_observations: int
    n_parameters: int
    response_mean: float
    design_matrix: tuple[tuple[float, ...], ...]


def build_design_matrix(
    predictor_columns: list[list[float]],
    *,
    include_intercept: bool,
) -> np.ndarray:
    n = len(predictor_columns[0])
    blocks: list[np.ndarray] = []
    if include_intercept:
        blocks.append(np.ones(n))
    for column in predictor_columns:
        blocks.append(np.asarray(column, dtype=float))
    return np.column_stack(blocks)


def default_coefficient_names(
    predictor_columns: list[list[float]],
    *,
    include_intercept: bool,
) -> list[str]:
    names: list[str] = []
    if include_intercept:
        names.append("intercept")
    for index in range(len(predictor_columns)):
        names.append(f"x{index + 1}")
    return names


def fit_ols(
    response: list[float],
    predictor_columns: list[list[float]],
    *,
    include_intercept: bool = True,
    coefficient_names: list[str] | None = None,
) -> OlsFit:
    """Estimate OLS coefficients and decomposition of variance."""
    y = np.asarray(response, dtype=float)
    design = build_design_matrix(predictor_columns, include_intercept=include_intercept)
    n, parameters = design.shape
    if n <= parameters:
        raise ValidationError(
            "number of observations must exceed the number of parameters",
            field="data",
        )
    rank = int(np.linalg.matrix_rank(design))
    if rank < parameters:
        raise ValidationError(
            "design matrix is rank deficient; OLS is not unique",
            field="data",
        )
    coefficients, _residuals_sum, _rank, _singular = np.linalg.lstsq(
        design,
        y,
        rcond=None,
    )
    fitted = design @ coefficients
    residuals = y - fitted
    sse = float(np.dot(residuals, residuals))
    response_mean = float(np.mean(y))
    sst = float(np.dot(y - response_mean, y - response_mean))
    if sst <= 0.0:
        r_squared = 0.0
        ssr = 0.0
    else:
        ssr = sst - sse
        r_squared = 1.0 - sse / sst
    df_residual = n - parameters
    if df_residual <= 0:
        adjusted = float("nan")
    else:
        adjusted = 1.0 - (1.0 - r_squared) * (n - 1) / df_residual
    if coefficient_names is None:
        coefficient_names = default_coefficient_names(
            predictor_columns,
            include_intercept=include_intercept,
        )
    if len(coefficient_names) != parameters:
        raise ValidationError(
            "coefficient_names length must match the number of parameters",
            field="coefficient_names",
        )
    design_tuple = tuple(tuple(float(value) for value in row) for row in design)
    return OlsFit(
        coefficient_names=tuple(coefficient_names),
        coefficients=tuple(float(value) for value in coefficients),
        fitted_values=tuple(float(value) for value in fitted),
        residuals=tuple(float(value) for value in residuals),
        sse=sse,
        sst=sst,
        ssr=ssr,
        r_squared=r_squared,
        adjusted_r_squared=adjusted,
        n_observations=n,
        n_parameters=parameters,
        response_mean=response_mean,
        design_matrix=design_tuple,
    )