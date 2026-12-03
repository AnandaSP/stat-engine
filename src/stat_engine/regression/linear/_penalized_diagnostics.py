"""Diagnostics for penalized fits (residual-focused)."""

from __future__ import annotations

import numpy as np

from stat_engine.regression.linear._penalized import PenalizedFit


def penalized_diagnostics(fit: PenalizedFit) -> dict[str, object]:
    residuals = np.asarray(fit.residuals, dtype=float)
    return {
        "residual_mean": float(np.mean(residuals)),
        "residual_standard_deviation": float(np.std(residuals, ddof=0)),
        "max_absolute_residual": float(np.max(np.abs(residuals))),
        "sum_residuals": float(np.sum(residuals)),
        "penalty_alpha": fit.penalty_alpha,
        "l1_ratio": fit.l1_ratio,
        "n_nonzero_slopes": fit.n_nonzero_slopes,
        "converged": fit.converged,
        "iterations": fit.iterations,
    }