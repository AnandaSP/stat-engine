"""GLM diagnostics from a fitted IRLS model."""

from __future__ import annotations

import numpy as np

from stat_engine.regression.glm._irls import GlmFamily, GlmFit


def glm_diagnostics(fit: GlmFit) -> dict[str, object]:
    """Pearson summaries, leverage, and convergence flags."""
    response = np.asarray(fit.response, dtype=float)
    mu = np.asarray(fit.fitted_values, dtype=float)
    design = np.asarray(fit.design_matrix, dtype=float)
    weights = np.asarray(fit.final_weights, dtype=float)
    root_weights = np.sqrt(weights)
    weighted_design = design * root_weights[:, None]
    gram = weighted_design.T @ weighted_design
    precision = np.linalg.inv(gram)
    hat_weighted = weighted_design @ precision @ weighted_design.T
    leverages = np.diag(hat_weighted)
    if fit.family is GlmFamily.BINOMIAL:
        pearson = (response - mu) / np.sqrt(np.maximum(mu * (1.0 - mu), 1e-12))
    elif fit.family is GlmFamily.POISSON:
        pearson = (response - mu) / np.sqrt(np.maximum(mu, 1e-12))
    else:
        alpha = fit.dispersion_alpha or 1.0
        variance = np.maximum(mu + alpha * mu * mu, 1e-12)
        pearson = (response - mu) / np.sqrt(variance)
    pearson_chi2 = float(np.sum(pearson * pearson))
    df_resid = fit.n_observations - fit.n_parameters
    return {
        "pearson_residuals": [float(value) for value in pearson],
        "pearson_chi2": pearson_chi2,
        "pearson_chi2_per_df": (
            pearson_chi2 / df_resid if df_resid > 0 else float("nan")
        ),
        "residual_degrees_of_freedom": float(df_resid),
        "leverage_values": [float(value) for value in leverages],
        "max_leverage": float(np.max(leverages)),
        "converged": fit.converged,
        "iterations": fit.iterations,
        "deviance": fit.deviance,
        "null_deviance": fit.null_deviance,
        "pseudo_r_squared": fit.pseudo_r_squared,
        "log_likelihood": fit.log_likelihood,
    }