"""Partial autocorrelation from sample ACF."""

from __future__ import annotations

import numpy as np

from stat_engine.time_series._yule_walker import pacf_via_yule_walker


def sample_pacf(
    series: np.ndarray,
    *,
    nlags: int,
    adjusted: bool = True,
) -> np.ndarray:
    """Yule--Walker PACF matching the adjusted (default) or MLE variant."""
    return pacf_via_yule_walker(series, nlags=nlags, adjusted=adjusted)