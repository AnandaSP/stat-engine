"""Sample autocorrelation function."""

from __future__ import annotations

import numpy as np

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.time_series._autocovariance import default_max_lags, sample_acf
from stat_engine.time_series._result import time_series_result
from stat_engine.time_series._series import require_positive_int, require_time_series


class Acf(Algorithm[object, AnalysisResult]):
    """Biased sample ACF through lag ``nlags`` (includes lag 0)."""

    name = "acf"

    def __init__(self, *, nlags: int | None = None) -> None:
        self.nlags = nlags

    def validate(self, data: object) -> None:
        require_time_series(data)

    def execute(self, data: object) -> AnalysisResult:
        series, missing = require_time_series(data)
        values = np.asarray(series, dtype=float)
        nlags = self.nlags
        if nlags is None:
            nlags = default_max_lags(len(values))
        else:
            nlags = require_positive_int(nlags, field="nlags")
        if nlags >= len(values):
            raise ValidationError(
                "nlags must be smaller than the series length",
                field="nlags",
            )
        coefficients = sample_acf(values, nlags=nlags, adjusted=False)
        return time_series_result(
            self.name,
            evidence={
                "nlags": nlags,
                "autocorrelations": [float(value) for value in coefficients],
                "denominator": "n",
                "method": "biased",
            },
            interpretation=(
                "Sample autocorrelations with divisor n at every lag "
                "(statsmodels ``fft=False`` default)."
            ),
            limitations=(
                "No confidence bands are attached; this is exploratory evidence.",
            ),
            sample_size=len(series),
            missing_count=missing,
        )