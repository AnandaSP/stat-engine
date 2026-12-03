"""Ridge, lasso, and elastic net fitting (sklearn-aligned coordinate descent)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stat_engine.core.errors import ValidationError
from stat_engine.regression.linear._ols import (
    OlsFit,
    build_design_matrix,
    default_coefficient_names,
)


@dataclass(frozen=True)
class PenalizedFit:
    """Penalized linear fit with the same summaries as :class:`OlsFit`."""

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
    penalty_alpha: float
    l1_ratio: float | None
    n_nonzero_slopes: int
    converged: bool
    iterations: int


def _require_alpha(alpha: float) -> float:
    if alpha < 0.0 or not np.isfinite(alpha):
        raise ValidationError("alpha must be a finite nonnegative value", field="alpha")
    return float(alpha)


def _require_l1_ratio(l1_ratio: float) -> float:
    if not 0.0 <= l1_ratio <= 1.0:
        raise ValidationError("l1_ratio must be between 0 and 1", field="l1_ratio")
    return float(l1_ratio)


def _variance_decomposition(
    response: np.ndarray,
    fitted: np.ndarray,
    residuals: np.ndarray,
    n_parameters: int,
) -> tuple[float, float, float, float, float]:
    n = len(response)
    sse = float(np.dot(residuals, residuals))
    mean = float(np.mean(response))
    sst = float(np.dot(response - mean, response - mean))
    if sst <= 0.0:
        return sse, sst, 0.0, 0.0, 0.0
    ssr = sst - sse
    r_squared = 1.0 - sse / sst
    df_residual = n - n_parameters
    adjusted = (
        float("nan")
        if df_residual <= 0
        else 1.0 - (1.0 - r_squared) * (n - 1) / df_residual
    )
    return sse, sst, ssr, r_squared, adjusted


def _to_penalized_fit(
    *,
    response: np.ndarray,
    design: np.ndarray,
    coefficients: np.ndarray,
    coefficient_names: list[str],
    penalty_alpha: float,
    l1_ratio: float | None,
    converged: bool,
    iterations: int,
) -> PenalizedFit:
    fitted = design @ coefficients
    residuals = response - fitted
    n, parameters = design.shape
    sse, sst, ssr, r_squared, adjusted = _variance_decomposition(
        response,
        fitted,
        residuals,
        parameters,
    )
    slopes = coefficients[1:] if parameters > 1 else np.array([])
    n_nonzero = int(np.sum(np.abs(slopes) > 1e-10))
    design_tuple = tuple(tuple(float(value) for value in row) for row in design)
    return PenalizedFit(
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
        response_mean=float(np.mean(response)),
        design_matrix=design_tuple,
        penalty_alpha=penalty_alpha,
        l1_ratio=l1_ratio,
        n_nonzero_slopes=n_nonzero,
        converged=converged,
        iterations=iterations,
    )


def fit_ridge(
    response: list[float],
    predictor_columns: list[list[float]],
    *,
    alpha: float,
    include_intercept: bool = True,
    coefficient_names: list[str] | None = None,
) -> PenalizedFit:
    """Ridge closed-form solution; intercept is unpenalized."""
    alpha = _require_alpha(alpha)
    y = np.asarray(response, dtype=float)
    design = build_design_matrix(predictor_columns, include_intercept=include_intercept)
    n, parameters = design.shape
    if n < 2:
        raise ValidationError("at least two observations are required", field="data")
    penalty = np.eye(parameters) * alpha
    if include_intercept:
        penalty[0, 0] = 0.0
    gram = design.T @ design + penalty
    coefficients = np.linalg.solve(gram, design.T @ y)
    if coefficient_names is None:
        coefficient_names = default_coefficient_names(
            predictor_columns,
            include_intercept=include_intercept,
        )
    return _to_penalized_fit(
        response=y,
        design=design,
        coefficients=coefficients,
        coefficient_names=coefficient_names,
        penalty_alpha=alpha,
        l1_ratio=0.0,
        converged=True,
        iterations=1,
    )


def _soft_threshold(value: float, threshold: float) -> float:
    if value > threshold:
        return value - threshold
    if value < -threshold:
        return value + threshold
    return 0.0


def _coordinate_descent_slopes(
    features: np.ndarray,
    response: np.ndarray,
    *,
    alpha: float,
    l1_ratio: float,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, bool, int]:
    """CD on centered/scaled features (no intercept column)."""
    n_samples, n_features = features.shape
    means = np.mean(features, axis=0)
    centered = features - means
    response_mean = float(np.mean(response))
    centered_y = response - response_mean
    scaled = centered
    weights = np.zeros(n_features)
    l1_reg = alpha * l1_ratio
    l2_reg = alpha * (1.0 - l1_ratio)
    column_energy = np.sum(scaled * scaled, axis=0) / n_samples
    converged = False
    iteration = 0
    for _ in range(1, max_iter + 1):
        iteration += 1
        previous = weights.copy()
        for index in range(n_features):
            if column_energy[index] < 1e-15:
                weights[index] = 0.0
                continue
            residual = (
                centered_y
                - scaled @ weights
                + scaled[:, index] * weights[index]
            )
            correlation = float(scaled[:, index] @ residual) / n_samples
            weights[index] = _soft_threshold(correlation, l1_reg) / (
                column_energy[index] + l2_reg
            )
        if float(np.max(np.abs(weights - previous))) < tol:
            converged = True
            break
    return weights, converged, iteration


def fit_elastic_net_coordinate_descent(
    response: list[float],
    predictor_columns: list[list[float]],
    *,
    alpha: float,
    l1_ratio: float,
    include_intercept: bool = True,
    coefficient_names: list[str] | None = None,
    max_iter: int = 5000,
    tol: float = 1e-4,
) -> PenalizedFit:
    """Elastic net via cyclic coordinate descent (sklearn-style centering)."""
    alpha = _require_alpha(alpha)
    l1_ratio = _require_l1_ratio(l1_ratio)
    if max_iter < 1:
        raise ValidationError("max_iter must be positive", field="max_iter")
    y = np.asarray(response, dtype=float)
    design = build_design_matrix(predictor_columns, include_intercept=include_intercept)
    n, parameters = design.shape
    if n < 2:
        raise ValidationError("at least two observations are required", field="data")
    features = design[:, 1:] if include_intercept else design
    slopes, converged, iterations = _coordinate_descent_slopes(
        features,
        y,
        alpha=alpha,
        l1_ratio=l1_ratio,
        max_iter=max_iter,
        tol=tol,
    )
    if include_intercept:
        feature_means = np.mean(features, axis=0)
        intercept = float(np.mean(y) - np.dot(slopes, feature_means))
        coefficients = np.concatenate(([intercept], slopes))
    else:
        coefficients = slopes
    if coefficient_names is None:
        coefficient_names = default_coefficient_names(
            predictor_columns,
            include_intercept=include_intercept,
        )
    return _to_penalized_fit(
        response=y,
        design=design,
        coefficients=coefficients,
        coefficient_names=coefficient_names,
        penalty_alpha=alpha,
        l1_ratio=l1_ratio,
        converged=converged,
        iterations=iterations,
    )


def fit_lasso(
    response: list[float],
    predictor_columns: list[list[float]],
    *,
    alpha: float,
    include_intercept: bool = True,
    coefficient_names: list[str] | None = None,
    max_iter: int = 5000,
    tol: float = 1e-4,
) -> PenalizedFit:
    return fit_elastic_net_coordinate_descent(
        response,
        predictor_columns,
        alpha=alpha,
        l1_ratio=1.0,
        include_intercept=include_intercept,
        coefficient_names=coefficient_names,
        max_iter=max_iter,
        tol=tol,
    )


def penalized_as_ols_fit(fit: PenalizedFit) -> OlsFit:
    """Expose penalized output for residual-only diagnostics."""
    return OlsFit(
        coefficient_names=fit.coefficient_names,
        coefficients=fit.coefficients,
        fitted_values=fit.fitted_values,
        residuals=fit.residuals,
        sse=fit.sse,
        sst=fit.sst,
        ssr=fit.ssr,
        r_squared=fit.r_squared,
        adjusted_r_squared=fit.adjusted_r_squared,
        n_observations=fit.n_observations,
        n_parameters=fit.n_parameters,
        response_mean=fit.response_mean,
        design_matrix=fit.design_matrix,
    )