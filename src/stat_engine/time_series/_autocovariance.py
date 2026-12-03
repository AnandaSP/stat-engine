"""Sample autocovariance and autocorrelation."""

from __future__ import annotations

from typing import cast

import numpy as np


def default_max_lags(n: int) -> int:
    return max(min(int(10 * np.log10(max(n, 2))), n - 1), 1)


def sample_acov(
    series: np.ndarray,
    *,
    nlags: int,
    demean: bool = True,
    adjusted: bool = False,
) -> np.ndarray:
    """Biased sample autocovariances through lag ``nlags`` (includes lag 0)."""
    if nlags < 0 or nlags >= len(series):
        raise ValueError("nlags must satisfy 0 <= nlags < n")
    centered = series - series.mean() if demean else series
    n = len(series)
    acov = np.empty(nlags + 1)
    acov[0] = float(np.dot(centered, centered))
    for lag in range(1, nlags + 1):
        acov[lag] = float(np.dot(centered[lag:], centered[:-lag]))
    divisor = np.full(nlags + 1, n, dtype=float)
    if adjusted:
        divisor[1:] = n - np.arange(1, nlags + 1)
    acov /= divisor
    return acov


def sample_acf(
    series: np.ndarray,
    *,
    nlags: int | None = None,
    adjusted: bool = False,
) -> np.ndarray:
    if nlags is None:
        nlags = default_max_lags(len(series))
    acov = sample_acov(series, nlags=nlags, adjusted=adjusted)
    if acov[0] <= 0.0:
        return np.ones(nlags + 1)
    return cast(np.ndarray, acov / acov[0])