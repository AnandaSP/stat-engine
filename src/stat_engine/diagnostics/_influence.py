"""Influence measures from an :class:`~OlsDiagnosticContext`."""

from __future__ import annotations

from typing import cast

import numpy as np

from stat_engine.diagnostics._ols_context import OlsDiagnosticContext


def leverage_values(context: OlsDiagnosticContext) -> np.ndarray:
    return context.hat_diagonal.copy()


def cooks_distance(context: OlsDiagnosticContext) -> np.ndarray:
    """Cook's distance using externally scaled residuals and MSE."""
    residuals = context.residuals
    hat = context.hat_diagonal
    mse = context.mean_squared_error
    parameters = context.n_parameters
    scale = 1.0 - hat
    safe_scale = np.maximum(scale, np.finfo(float).tiny)
    return cast(
        np.ndarray,
        (residuals * residuals / (parameters * mse))
        * (hat / (safe_scale * safe_scale)),
    )


def dfbetas(context: OlsDiagnosticContext) -> np.ndarray:
    """Standardized coefficient changes (one-step approximation)."""
    design = context.design
    residuals = context.residuals
    hat = context.hat_diagonal
    precision = context.precision
    std_errors = context.coefficient_standard_errors
    safe_hat = np.maximum(1.0 - hat, np.finfo(float).tiny)
    safe_se = np.maximum(std_errors, np.finfo(float).tiny)
    delta_beta = (residuals / safe_hat)[:, None] * (design @ precision)
    return cast(
        np.ndarray,
        delta_beta / (safe_se[None, :] * np.sqrt(safe_hat)[:, None]),
    )


def summarize_influence(
    context: OlsDiagnosticContext,
) -> dict[str, object]:
    cooks = cooks_distance(context)
    dfb = dfbetas(context)
    hat = leverage_values(context)
    cooks_threshold = 4.0 / context.n_observations
    leverage_threshold = 2.0 * context.n_parameters / context.n_observations
    flagged: list[str] = []
    if float(np.max(cooks)) > cooks_threshold:
        flagged.append("elevated_cooks_distance")
    if float(np.max(hat)) > leverage_threshold:
        flagged.append("elevated_leverage")
    if float(np.max(np.abs(dfb))) > 1.0:
        flagged.append("large_dfbetas")
    return {
        "leverage_values": [float(value) for value in hat],
        "max_leverage": float(np.max(hat)),
        "cooks_distance": [float(value) for value in cooks],
        "max_cooks_distance": float(np.max(cooks)),
        "dfbetas": [
            [float(value) for value in row] for row in dfb
        ],
        "coefficient_names": list(context.fit.coefficient_names),
        "cooks_threshold_rule_of_thumb": cooks_threshold,
        "leverage_threshold_rule_of_thumb": leverage_threshold,
        "dfbetas_threshold_rule_of_thumb": 1.0,
        "screening_flags": tuple(flagged),
    }