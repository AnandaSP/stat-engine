"""Kwiatkowski--Phillips--Schmidt--Shin stationarity statistic."""

from __future__ import annotations

import math

import numpy as np

from stat_engine.core.errors import ValidationError
from stat_engine.regression.linear._ols import fit_ols

_KPSS_CRIT_LEVEL = (0.347, 0.463, 0.574, 0.739)
_KPSS_P_VALUES = (0.10, 0.05, 0.025, 0.01)


def _legacy_lag_length(nobs: int) -> int:
    return min(int(math.ceil(12.0 * (nobs / 100.0) ** 0.25)), nobs - 1)


def _autolag(residuals: np.ndarray, nobs: int) -> int:
    covlags = int(nobs ** (2.0 / 9.0))
    s0 = float(np.sum(residuals * residuals) / nobs)
    s1 = 0.0
    for lag in range(1, covlags + 1):
        prod = float(np.dot(residuals[lag:], residuals[: nobs - lag]))
        prod /= nobs / 2.0
        s0 += prod
        s1 += lag * prod
    s_hat = s1 / s0 if s0 != 0.0 else 0.0
    gamma_hat = 1.1447 * (s_hat * s_hat) ** (1.0 / 3.0)
    return int(gamma_hat * (nobs ** (1.0 / 3.0)))


def _long_run_variance(residuals: np.ndarray, *, lags: int) -> float:
    nobs = len(residuals)
    estimate = float(np.sum(residuals * residuals))
    for lag in range(1, lags + 1):
        prod = float(np.dot(residuals[lag:], residuals[: nobs - lag]))
        estimate += 2.0 * prod * (1.0 - (lag / (lags + 1.0)))
    return estimate / nobs


def kwiatkowski_phillips_schmidt_shin(
    series: np.ndarray,
    *,
    regression: str = "c",
    nlags: int | str | None = "auto",
) -> dict[str, object]:
    y = np.asarray(series, dtype=float)
    nobs = len(y)
    if regression not in ("c", "ct"):
        raise ValidationError("regression must be 'c' or 'ct'", field="regression")
    if regression == "ct":
        time_index = [float(index + 1) for index in range(nobs)]
        fit = fit_ols(y.tolist(), [time_index], include_intercept=True)
        residuals = np.asarray(fit.residuals, dtype=float)
        crit = (0.119, 0.146, 0.176, 0.216)
    else:
        residuals = y - float(np.mean(y))
        crit = _KPSS_CRIT_LEVEL
    if nlags == "legacy":
        lag_count = _legacy_lag_length(nobs)
    elif nlags == "auto" or nlags is None:
        lag_count = min(_autolag(residuals, nobs), nobs - 1)
    elif isinstance(nlags, int):
        if nlags >= nobs:
            raise ValidationError("nlags must be less than n", field="nlags")
        lag_count = nlags
    else:
        raise ValidationError("nlags must be int, 'auto', or 'legacy'", field="nlags")
    eta = float(np.sum(np.cumsum(residuals) ** 2) / (nobs * nobs))
    long_run = _long_run_variance(residuals, lags=lag_count)
    if long_run <= 0.0:
        statistic = float("nan")
        p_value = float("nan")
    else:
        statistic = eta / long_run
        p_value = float(np.interp(statistic, crit, _KPSS_P_VALUES))
    return {
        "statistic": statistic,
        "p_value": p_value,
        "lags": lag_count,
        "critical_values": {
            "10%": crit[0],
            "5%": crit[1],
            "2.5%": crit[2],
            "1%": crit[3],
        },
        "regression": regression,
    }