"""Iteratively reweighted least squares for exponential-family GLMs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import cast

import numpy as np

from stat_engine.core.errors import ValidationError
from stat_engine.regression.linear._ols import (
    build_design_matrix,
    default_coefficient_names,
)

_MU_EPSILON = 1e-9
_MAX_ETA = 30.0


class GlmFamily(str, Enum):
    """Response variance specification for IRLS."""

    BINOMIAL = "binomial"
    POISSON = "poisson"
    NEGATIVE_BINOMIAL = "negative_binomial"


@dataclass(frozen=True)
class GlmFit:
    """Fitted GLM with deviance summary and design information."""

    family: GlmFamily
    coefficient_names: tuple[str, ...]
    coefficients: tuple[float, ...]
    linear_predictor: tuple[float, ...]
    fitted_values: tuple[float, ...]
    response: tuple[float, ...]
    residuals: tuple[float, ...]
    deviance: float
    null_deviance: float
    pseudo_r_squared: float
    log_likelihood: float
    n_observations: int
    n_parameters: int
    design_matrix: tuple[tuple[float, ...], ...]
    converged: bool
    iterations: int
    dispersion_alpha: float | None
    final_weights: tuple[float, ...]


def _mean_from_eta(family: GlmFamily, eta: np.ndarray) -> np.ndarray:
    if family is GlmFamily.BINOMIAL:
        clipped = np.clip(eta, -_MAX_ETA, _MAX_ETA)
        return cast(np.ndarray, 1.0 / (1.0 + np.exp(-clipped)))
    return cast(np.ndarray, np.exp(np.clip(eta, -_MAX_ETA, _MAX_ETA)))


def _link_derivative_mu(mu: np.ndarray, *, family: GlmFamily) -> np.ndarray:
    if family is GlmFamily.BINOMIAL:
        return cast(np.ndarray, 1.0 / np.maximum(mu * (1.0 - mu), _MU_EPSILON))
    return cast(np.ndarray, 1.0 / np.maximum(mu, _MU_EPSILON))


def _variance_mu(mu: np.ndarray, *, family: GlmFamily, alpha: float) -> np.ndarray:
    if family is GlmFamily.BINOMIAL:
        return cast(np.ndarray, np.maximum(mu * (1.0 - mu), _MU_EPSILON))
    if family is GlmFamily.POISSON:
        return cast(np.ndarray, np.maximum(mu, _MU_EPSILON))
    return cast(np.ndarray, np.maximum(mu + alpha * mu * mu, _MU_EPSILON))


def _initial_beta(
    design: np.ndarray,
    response: np.ndarray,
    *,
    family: GlmFamily,
    include_intercept: bool,
) -> np.ndarray:
    beta = np.zeros(design.shape[1])
    if not include_intercept:
        return beta
    if family is GlmFamily.BINOMIAL:
        probability = float(np.clip(np.mean(response), _MU_EPSILON, 1.0 - _MU_EPSILON))
        beta[0] = math.log(probability / (1.0 - probability))
        return beta
    mean = float(np.mean(response))
    if mean <= 0.0:
        raise ValidationError(
            "count models need a positive mean response",
            field="response",
        )
    beta[0] = math.log(mean)
    return beta


def _weighted_least_squares(
    design: np.ndarray,
    working: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    root_weights = np.sqrt(weights)
    weighted_design = design * root_weights[:, None]
    weighted_response = working * root_weights
    coefficients, _residuals, _rank, _singular = np.linalg.lstsq(
        weighted_design,
        weighted_response,
        rcond=None,
    )
    return cast(np.ndarray, coefficients)


def _null_mean(response: np.ndarray, *, family: GlmFamily) -> np.ndarray:
    if family is GlmFamily.BINOMIAL:
        probability = float(np.clip(np.mean(response), _MU_EPSILON, 1.0 - _MU_EPSILON))
        return np.full(response.shape, probability)
    mean = max(float(np.mean(response)), _MU_EPSILON)
    return np.full(response.shape, mean)


def _negbin_unit_log_likelihood(y: float, mu: float, alpha: float) -> float:
    if alpha <= 0.0:
        if y <= 0.0:
            return -mu
        return y * math.log(y / mu) - (y - mu)
    size = 1.0 / alpha
    prob = size / (size + mu)
    if y <= 0.0:
        return size * math.log(prob)
    return (
        math.lgamma(y + size)
        - math.lgamma(size)
        - math.lgamma(y + 1.0)
        + size * math.log(prob)
        + y * math.log1p(-prob)
    )


def _deviance(
    response: np.ndarray,
    mu: np.ndarray,
    *,
    family: GlmFamily,
    dispersion_alpha: float,
) -> float:
    bounded_mu = np.maximum(mu, _MU_EPSILON)
    total = 0.0
    if family is GlmFamily.BINOMIAL:
        for y_i, mu_i in zip(response, bounded_mu, strict=True):
            mu_i = min(max(mu_i, _MU_EPSILON), 1.0 - _MU_EPSILON)
            if y_i <= 0.0:
                total += 2.0 * math.log(1.0 / (1.0 - mu_i))
            elif y_i >= 1.0:
                total += 2.0 * math.log(1.0 / mu_i)
            else:
                total += 2.0 * (
                    y_i * math.log(y_i / mu_i)
                    + (1.0 - y_i) * math.log((1.0 - y_i) / (1.0 - mu_i))
                )
        return total
    if family is GlmFamily.POISSON:
        for y_i, mu_i in zip(response, bounded_mu, strict=True):
            if y_i <= 0.0:
                total += 2.0 * mu_i
            else:
                total += 2.0 * (y_i * math.log(y_i / mu_i) - (y_i - mu_i))
        return total
    for y_i, mu_i in zip(response, bounded_mu, strict=True):
        ll_sat = _negbin_unit_log_likelihood(y_i, y_i, dispersion_alpha)
        ll_model = _negbin_unit_log_likelihood(y_i, mu_i, dispersion_alpha)
        total += -2.0 * (ll_model - ll_sat)
    return total


def fit_null_deviance(
    response: list[float],
    *,
    family: GlmFamily,
    dispersion_alpha: float,
) -> float:
    """Deviance of the intercept-only model with the same family."""
    y = np.asarray(response, dtype=float)
    mu = _null_mean(y, family=family)
    return _deviance(y, mu, family=family, dispersion_alpha=dispersion_alpha)


def _log_likelihood(
    response: np.ndarray,
    mu: np.ndarray,
    *,
    family: GlmFamily,
    dispersion_alpha: float,
) -> float:
    bounded_mu = np.maximum(mu, _MU_EPSILON)
    total = 0.0
    if family is GlmFamily.BINOMIAL:
        for y_i, mu_i in zip(response, bounded_mu, strict=True):
            mu_i = min(max(mu_i, _MU_EPSILON), 1.0 - _MU_EPSILON)
            total += y_i * math.log(mu_i) + (1.0 - y_i) * math.log(1.0 - mu_i)
        return total
    if family is GlmFamily.POISSON:
        for y_i, mu_i in zip(response, bounded_mu, strict=True):
            total += y_i * math.log(mu_i) - mu_i - math.lgamma(y_i + 1.0)
        return total
    for y_i, mu_i in zip(response, bounded_mu, strict=True):
        total += _negbin_unit_log_likelihood(y_i, mu_i, dispersion_alpha)
    return total


def fit_glm_irls(
    response: list[float],
    predictor_columns: list[list[float]],
    *,
    family: GlmFamily,
    include_intercept: bool = True,
    coefficient_names: list[str] | None = None,
    dispersion_alpha: float = 1.0,
    max_iter: int = 50,
    tolerance: float = 1e-8,
) -> GlmFit:
    """Estimate GLM coefficients with IRLS."""
    if family is GlmFamily.NEGATIVE_BINOMIAL and dispersion_alpha <= 0.0:
        raise ValidationError(
            "negative-binomial dispersion alpha must be positive",
            field="dispersion_alpha",
        )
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
            "design matrix is rank deficient; GLM is not unique",
            field="data",
        )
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
    beta = _initial_beta(
        design,
        y,
        family=family,
        include_intercept=include_intercept,
    )
    converged = False
    final_weights = np.ones(len(y))
    iterations = 0
    for iteration in range(max_iter):
        eta = design @ beta
        mu = _mean_from_eta(family, eta)
        link_deriv = _link_derivative_mu(mu, family=family)
        variance = _variance_mu(mu, family=family, alpha=dispersion_alpha)
        d_mu_d_eta = 1.0 / link_deriv
        weights = (d_mu_d_eta * d_mu_d_eta) / variance
        working = eta + (y - mu) * link_deriv
        beta_new = _weighted_least_squares(design, working, weights)
        iterations = iteration + 1
        if float(np.max(np.abs(beta_new - beta))) < tolerance:
            beta = beta_new
            converged = True
            final_weights = weights
            break
        beta = beta_new
        final_weights = weights
    eta_vec = design @ beta
    mu = _mean_from_eta(family, eta_vec)
    raw_residuals = y - mu
    deviance = _deviance(y, mu, family=family, dispersion_alpha=dispersion_alpha)
    null_deviance = fit_null_deviance(
        response,
        family=family,
        dispersion_alpha=dispersion_alpha,
    )
    pseudo_r_squared = 0.0 if null_deviance <= 0.0 else 1.0 - deviance / null_deviance
    loglik = _log_likelihood(
        y,
        mu,
        family=family,
        dispersion_alpha=dispersion_alpha,
    )
    design_tuple = tuple(tuple(float(value) for value in row) for row in design)
    return GlmFit(
        family=family,
        coefficient_names=tuple(coefficient_names),
        coefficients=tuple(float(value) for value in beta),
        linear_predictor=tuple(float(value) for value in eta_vec),
        fitted_values=tuple(float(value) for value in mu),
        response=tuple(float(value) for value in y),
        residuals=tuple(float(value) for value in raw_residuals),
        deviance=deviance,
        null_deviance=null_deviance,
        pseudo_r_squared=pseudo_r_squared,
        log_likelihood=loglik,
        n_observations=len(y),
        n_parameters=design.shape[1],
        design_matrix=design_tuple,
        converged=converged,
        iterations=iterations,
        dispersion_alpha=(
            dispersion_alpha if family is GlmFamily.NEGATIVE_BINOMIAL else None
        ),
        final_weights=tuple(float(value) for value in final_weights),
    )


def estimate_negative_binomial_alpha(
    response: list[float],
    predictor_columns: list[list[float]],
    *,
    include_intercept: bool = True,
) -> float:
    """Method-of-moments overdispersion estimate from a Poisson GLM fit."""
    poisson_fit = fit_glm_irls(
        response,
        predictor_columns,
        family=GlmFamily.POISSON,
        include_intercept=include_intercept,
    )
    y = np.asarray(response, dtype=float)
    mu = np.asarray(poisson_fit.fitted_values, dtype=float)
    numerator = float(np.sum(((y - mu) ** 2 - mu) / np.maximum(mu, _MU_EPSILON)))
    denominator = float(np.sum(mu**2))
    if denominator <= 0.0:
        return 1.0
    return max(numerator / denominator, _MU_EPSILON)