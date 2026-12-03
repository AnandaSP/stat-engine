"""Autocorrelation summaries on OLS residuals in row order."""

from __future__ import annotations

import numpy as np

from stat_engine.diagnostics._ols_context import OlsDiagnosticContext
from stat_engine.distributions.continuous.chi_square import ChiSquare


def durbin_watson_statistic(residuals: np.ndarray) -> float:
    if len(residuals) < 2:
        return float("nan")
    diff = np.diff(residuals)
    denominator = float(np.dot(residuals, residuals))
    if denominator <= 0.0:
        return float("nan")
    return float(np.dot(diff, diff) / denominator)


def ljung_box_statistic(
    residuals: np.ndarray,
    *,
    lags: int,
) -> tuple[float, float]:
    n = len(residuals)
    if lags < 1 or n <= lags + 1:
        return float("nan"), float("nan")
    centered = residuals - float(np.mean(residuals))
    variance = float(np.dot(centered, centered))
    if variance <= 0.0:
        return 0.0, 1.0
    accum = 0.0
    for lag in range(1, lags + 1):
        prod = float(np.dot(centered[lag:], centered[:-lag]))
        rho = prod / variance
        accum += rho * rho / (n - lag)
    statistic = n * (n + 2) * accum
    p_value = 1.0 - ChiSquare(float(lags)).cdf(statistic)
    return statistic, max(0.0, min(1.0, p_value))


def autocorrelation_from_context(
    context: OlsDiagnosticContext,
    *,
    ljung_box_lags: int,
) -> dict[str, float]:
    residuals = context.residuals
    dw = durbin_watson_statistic(residuals)
    lb_stat, lb_p = ljung_box_statistic(residuals, lags=ljung_box_lags)
    return {
        "durbin_watson": dw,
        "ljung_box_statistic": lb_stat,
        "ljung_box_p_value": lb_p,
        "ljung_box_lags": float(ljung_box_lags),
    }