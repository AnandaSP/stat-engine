"""Affine scaling to a bounded interval."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from stat_engine.core.errors import ValidationError
from stat_engine.transformations._array import FloatArray
from stat_engine.transformations._base import NumericalTransformer


class MinMaxScaler(NumericalTransformer):
    """Map each training column into ``feature_range``.

    When a training column is constant, transformed values are set to the
    lower bound of ``feature_range``. Supported inputs are documented in
    :mod:`stat_engine.transformations._array`.
    """

    def __init__(self, *, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        super().__init__()
        low, high = feature_range
        if high <= low:
            raise ValidationError(
                "feature_range upper bound must exceed the lower bound",
                field="feature_range",
            )
        self._feature_low = float(low)
        self._feature_high = float(high)
        self._data_min = np.empty(0, dtype=np.float64)
        self._data_max = np.empty(0, dtype=np.float64)
        self._scale = np.empty(0, dtype=np.float64)
        self._n_features: int | None = None

    def _expected_feature_count(self) -> int | None:
        return self._n_features

    def _fit(self, data: FloatArray) -> None:
        self._n_features = data.shape[1]
        self._data_min = np.min(data, axis=0)
        self._data_max = np.max(data, axis=0)
        span = self._data_max - self._data_min
        self._scale = np.empty(data.shape[1], dtype=np.float64)
        for column in range(data.shape[1]):
            if span[column] == 0.0:
                self._scale[column] = 0.0
            else:
                self._scale[column] = (
                    (self._feature_high - self._feature_low) / span[column]
                )

    def _transform(self, data: FloatArray) -> FloatArray:
        result = np.empty_like(data)
        for column in range(data.shape[1]):
            if self._scale[column] == 0.0:
                result[:, column] = self._feature_low
            else:
                result[:, column] = (
                    (data[:, column] - self._data_min[column]) * self._scale[column]
                    + self._feature_low
                )
        return result

    def _inverse_transform(self, data: FloatArray) -> FloatArray:
        result = np.empty_like(data)
        for column in range(data.shape[1]):
            if self._scale[column] == 0.0:
                result[:, column] = self._data_min[column]
            else:
                result[:, column] = (
                    (data[:, column] - self._feature_low) / self._scale[column]
                    + self._data_min[column]
                )
        return result

    def _fitted_parameters(self) -> Mapping[str, Any]:
        return {
            "feature_range": (self._feature_low, self._feature_high),
            "data_min": self._data_min.copy(),
            "data_max": self._data_max.copy(),
            "scale": self._scale.copy(),
            "n_features": self._n_features,
        }
