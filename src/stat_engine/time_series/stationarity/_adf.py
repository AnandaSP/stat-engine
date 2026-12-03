"""Augmented Dickey--Fuller regression core."""

from __future__ import annotations

import math

import numpy as np

from stat_engine.core.errors import ValidationError
from stat_engine.regression.linear._inference import ols_inference
from stat_engine.regression.linear._ols import fit_ols
from stat_engine.time_series.stationarity._mackinnon import (
    mackinnon_critical_values,
    mackinnon_p_value,
)


def _default_maxlag(nobs: int) -> int:
    return max(min(int(math.ceil(12.0 * (nobs / 100.0) ** 0.25)), nobs // 2 - 2), 0)


def _build_adf_regression(
    series: np.ndarray,
    *,
    maxlag: int,
) -> tuple[list[float], list[list[float]], int]:
    differences = np.diff(series)
    n_diff = len(differences)
    rows = n_diff - maxlag
    if rows <= maxlag + 2:
        raise ValidationError(
            "series is too short for the selected ADF lag order",
            field="data",
        )
    response: list[float] = []
    level_lag: list[float] = []
    diff_lags: list[list[float]] = [[] for _ in range(maxlag)]
    constant: list[float] = []
    for index in range(maxlag, n_diff):
        response.append(float(differences[index]))
        level_lag.append(float(series[index]))
        for lag in range(1, maxlag + 1):
            diff_lags[lag - 1].append(float(differences[index - lag]))
        constant.append(1.0)
    predictors = [level_lag, *diff_lags, constant]
    return response, predictors, rows


def _information_criterion(sse: float, nobs: int, parameters: int) -> float:
    if sse <= 0.0:
        return float("-inf")
    return nobs * math.log(sse / nobs) + 2 * parameters


def augmented_dickey_fuller(
    series: np.ndarray,
    *,
    maxlag: int | None = None,
    autolag: str | None = "aic",
) -> dict[str, object]:
    """Estimate the ADF t-statistic and MacKinnon p-value (constant only)."""
    y = np.asarray(series, dtype=float)
    nobs = len(y)
    if maxlag is None:
        maxlag = _default_maxlag(nobs)
    if maxlag < 0:
        raise ValidationError("maxlag must be non-negative", field="maxlag")
    if autolag is not None and autolag.lower() != "aic":
        raise ValidationError("only AIC autolag is supported", field="autolag")
    best_lag = maxlag
    best_ic = float("inf")
    if autolag is not None:
        for lag in range(0, maxlag + 1):
            response, predictors, rows = _build_adf_regression(y, maxlag=lag)
            fit = fit_ols(response, predictors, include_intercept=False)
            ic = _information_criterion(fit.sse, rows, fit.n_parameters)
            if ic < best_ic:
                best_ic = ic
                best_lag = lag
    response, predictors, rows = _build_adf_regression(y, maxlag=best_lag)
    fit = fit_ols(response, predictors, include_intercept=False)
    inference = ols_inference(fit)
    t_statistics = inference["t_statistics"]
    if not isinstance(t_statistics, list) or not t_statistics:
        raise ValidationError("ADF t-statistic unavailable", field="data")
    statistic = float(t_statistics[0])
    p_value = mackinnon_p_value(statistic)
    return {
        "statistic": statistic,
        "p_value": p_value,
        "used_lags": best_lag,
        "nobs": rows,
        "critical_values": mackinnon_critical_values(nobs=rows),
        "regression": "c",
        "autolag": autolag,
        "information_criterion": best_ic if autolag is not None else None,
    }