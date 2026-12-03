"""Residual summaries for an OLS fit."""

from __future__ import annotations

import numpy as np

from stat_engine.diagnostics._ols_context import OlsDiagnosticContext


def residual_evidence(context: OlsDiagnosticContext) -> dict[str, object]:
    residuals = context.residuals
    hat = context.hat_diagonal
    mse = context.mean_squared_error
    safe_hat = np.maximum(1.0 - hat, np.finfo(float).tiny)
    standardized = residuals / float(np.sqrt(mse))
    studentized = residuals / np.sqrt(mse * safe_hat)
    fitted = np.asarray(context.fit.fitted_values, dtype=float)
    if np.std(residuals) > 0.0 and np.std(fitted) > 0.0:
        corr = float(np.corrcoef(residuals, fitted)[0, 1])
    else:
        corr = float("nan")
    return {
        "raw_residuals": [float(value) for value in residuals],
        "standardized_residuals": [float(value) for value in standardized],
        "studentized_residuals": [float(value) for value in studentized],
        "residual_mean": float(np.mean(residuals)),
        "residual_stddev": float(np.std(residuals, ddof=1))
        if len(residuals) > 1
        else 0.0,
        "max_absolute_residual": float(np.max(np.abs(residuals))),
        "fitted_residual_correlation": corr,
        "sum_squared_residuals": float(np.dot(residuals, residuals)),
        "mean_squared_error": mse,
        "residual_degrees_of_freedom": float(context.df_residual),
    }