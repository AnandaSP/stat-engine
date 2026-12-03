"""Shared OLS quantities for regression diagnostics (no primary refit)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stat_engine.core.errors import ValidationError
from stat_engine.regression.linear._ols import OlsFit


@dataclass(frozen=True)
class OlsDiagnosticContext:
    """Cached matrices and scalars derived from an :class:`~OlsFit`."""

    fit: OlsFit
    design: np.ndarray
    residuals: np.ndarray
    n_observations: int
    n_parameters: int
    df_residual: int
    mean_squared_error: float
    residual_standard_error: float
    hat_diagonal: np.ndarray
    precision: np.ndarray
    coefficient_standard_errors: np.ndarray


def require_ols_fit(data: object) -> OlsFit:
    if not isinstance(data, OlsFit):
        raise ValidationError(
            "data must be an OlsFit from a prior OLS fit",
            field="data",
        )
    return data


def ols_diagnostic_context(fit: OlsFit) -> OlsDiagnosticContext:
    design = np.asarray(fit.design_matrix, dtype=float)
    residuals = np.asarray(fit.residuals, dtype=float)
    n_obs, parameters = design.shape
    df_residual = n_obs - parameters
    if df_residual <= 0:
        raise ValidationError(
            "positive residual degrees of freedom are required",
            field="data",
        )
    sse = float(np.dot(residuals, residuals))
    mean_squared_error = sse / df_residual
    gram = design.T @ design
    precision = np.linalg.inv(gram)
    hat = design @ precision @ design.T
    hat_diagonal = np.diag(hat)
    coefficient_standard_errors = np.sqrt(
        mean_squared_error * np.diag(precision)
    )
    return OlsDiagnosticContext(
        fit=fit,
        design=design,
        residuals=residuals,
        n_observations=n_obs,
        n_parameters=parameters,
        df_residual=df_residual,
        mean_squared_error=mean_squared_error,
        residual_standard_error=float(np.sqrt(mean_squared_error)),
        hat_diagonal=hat_diagonal,
        precision=precision,
        coefficient_standard_errors=coefficient_standard_errors,
    )