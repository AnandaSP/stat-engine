"""Median and interquartile-range scaling."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from stat_engine.core.errors import ValidationError
from stat_engine.transformations._array import FloatArray
from stat_engine.transformations._base import NumericalTransformer


class RobustScaler(NumericalTransformer):
    """Center with the median and scale with the interquartile range.

    ``quantile_range`` gives the lower and upper percentile levels used for
    the IQR, expressed on the 0–100 scale like scikit-learn. A zero IQR on a
    training column yields ``scale = 1``. Supported inputs are documented in
    :mod:`stat_engine.transformations._array`.
    """

    def __init__(self, *, quantile_range: tuple[float, float] = (25.0, 75.0)) -> None:
        super().__init__()
        low, high = quantile_range
        if not 0.0 <= low < high <= 100.0:
            raise ValidationError(
                "quantile_range must satisfy 0 <= low < high <= 100",
                field="quantile_range",
            )
        self._quantile_low = float(low)
        self._quantile_high = float(high)
        self._center = np.empty(0, dtype=np.float64)
        self._scale = np.empty(0, dtype=np.float64)
        self._n_features: int | None = None

    def _expected_feature_count(self) -> int | None:
        return self._n_features

    def _fit(self, data: FloatArray) -> None:
        self._n_features = data.shape[1]
        low_q = np.percentile(
            data,
            self._quantile_low,
            axis=0,
            method="linear",
        )
        high_q = np.percentile(
            data,
            self._quantile_high,
            axis=0,
            method="linear",
        )
        self._center = np.median(data, axis=0)
        iqr = high_q - low_q
        self._scale = iqr.copy()
        self._scale[self._scale == 0.0] = 1.0

    def _transform(self, data: FloatArray) -> FloatArray:
        return (data - self._center) / self._scale

    def _inverse_transform(self, data: FloatArray) -> FloatArray:
        return data * self._scale + self._center

    def _fitted_parameters(self) -> Mapping[str, Any]:
        return {
            "quantile_range": (self._quantile_low, self._quantile_high),
            "center": self._center.copy(),
            "scale": self._scale.copy(),
            "n_features": self._n_features,
        }
