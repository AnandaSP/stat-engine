"""Zero-mean, unit-variance scaling."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from stat_engine.transformations._array import FloatArray
from stat_engine.transformations._base import NumericalTransformer


class StandardScaler(NumericalTransformer):
    """Subtract the training mean and divide by the training standard deviation.

    The standard deviation uses the population divisor ``n``, matching
    ``sklearn.preprocessing.StandardScaler`` with ``with_mean=True`` and
    ``with_std=True``. Constant training columns yield ``scale = 1`` so no
    division by zero occurs. Supported inputs are documented in
    :mod:`stat_engine.transformations._array`.
    """

    def __init__(self) -> None:
        super().__init__()
        self._mean = np.empty(0, dtype=np.float64)
        self._scale = np.empty(0, dtype=np.float64)
        self._n_features: int | None = None

    def _expected_feature_count(self) -> int | None:
        return self._n_features

    def _fit(self, data: FloatArray) -> None:
        self._n_features = data.shape[1]
        self._mean = np.mean(data, axis=0)
        variance = np.var(data, axis=0, ddof=0)
        self._scale = np.sqrt(variance)
        self._scale[self._scale == 0.0] = 1.0

    def _transform(self, data: FloatArray) -> FloatArray:
        return (data - self._mean) / self._scale

    def _inverse_transform(self, data: FloatArray) -> FloatArray:
        return data * self._scale + self._mean

    def _fitted_parameters(self) -> Mapping[str, Any]:
        return {
            "mean": self._mean.copy(),
            "scale": self._scale.copy(),
            "n_features": self._n_features,
        }
