"""Regression diagnostics from a fitted OLS model."""

from __future__ import annotations

import numpy as np

from stat_engine.regression.linear._ols import OlsFit


def ols_diagnostics(fit: OlsFit) -> dict[str, object]:
    """Residual summaries and leverage on the design."""
    residuals = np.asarray(fit.residuals, dtype=float)
    design = np.asarray(fit.design_matrix, dtype=float)
    gram = design.T @ design
    precision = np.linalg.inv(gram)
    hat = design @ precision @ design.T
    leverages = np.diag(hat)
    return {
        "residual_mean": float(np.mean(residuals)),
        "residual_standard_deviation": float(np.std(residuals, ddof=0)),
        "max_absolute_residual": float(np.max(np.abs(residuals))),
        "leverage_values": [float(value) for value in leverages],
        "max_leverage": float(np.max(leverages)),
        "sum_residuals": float(np.sum(residuals)),
        "ssr_plus_sse_equals_sst": abs((fit.ssr + fit.sse) - fit.sst) < 1e-8,
    }