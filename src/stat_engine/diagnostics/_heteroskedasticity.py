"""Heteroskedasticity LM tests on squared OLS residuals."""

from __future__ import annotations

from typing import cast

import numpy as np

from stat_engine.diagnostics._ols_context import OlsDiagnosticContext
from stat_engine.distributions.continuous.chi_square import ChiSquare
from stat_engine.regression.linear._ols import fit_ols


def _regression_r_squared(response: np.ndarray, predictors: np.ndarray) -> float:
    coefficients, _residuals, _rank, _singular = np.linalg.lstsq(
        predictors,
        response,
        rcond=None,
    )
    fitted = predictors @ coefficients
    residuals = response - fitted
    ss_res = float(np.dot(residuals, residuals))
    ss_tot = float(np.dot(response - response.mean(), response - response.mean()))
    if ss_tot <= 0.0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def breusch_pagan_statistic(
    context: OlsDiagnosticContext,
) -> tuple[float, float, int]:
    """Koenker (robust) Breusch--Pagan LM statistic and chi-square p-value."""
    design = context.design
    y = context.residuals * context.residuals
    aux = fit_ols(
        y.tolist(),
        [design[:, index].tolist() for index in range(design.shape[1])],
        include_intercept=False,
    )
    nvars = design.shape[1]
    statistic = context.n_observations * aux.r_squared
    df = nvars - 1
    p_value = 1.0 - ChiSquare(float(df)).cdf(statistic)
    return statistic, max(0.0, min(1.0, p_value)), df


def white_design_matrix(
    design: np.ndarray,
    *,
    interaction_terms: bool = True,
) -> np.ndarray:
    if not interaction_terms:
        return cast(np.ndarray, design * design)
    nvars = design.shape[1]
    i0, i1 = np.triu_indices(nvars)
    return cast(np.ndarray, design[:, i0] * design[:, i1])


def white_statistic(
    context: OlsDiagnosticContext,
    *,
    interaction_terms: bool = True,
) -> tuple[float, float, int]:
    design = white_design_matrix(context.design, interaction_terms=interaction_terms)
    y = context.residuals * context.residuals
    r_squared = _regression_r_squared(y, design)
    rank = int(np.linalg.matrix_rank(design))
    df = max(rank - 1, 1)
    statistic = context.n_observations * r_squared
    p_value = 1.0 - ChiSquare(float(df)).cdf(statistic)
    return statistic, max(0.0, min(1.0, p_value)), df