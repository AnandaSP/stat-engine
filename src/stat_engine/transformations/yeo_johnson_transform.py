"""Yeo-Johnson power transform with per-column lambda estimation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from stat_engine.transformations._array import FloatArray
from stat_engine.transformations._base import NumericalTransformer
from stat_engine.transformations._power import (
    estimate_yeo_johnson_lambdas,
    yeo_johnson_forward,
    yeo_johnson_inverse,
)


class YeoJohnsonTransform(NumericalTransformer):
    """Yeo-Johnson transform with a per-column lambda grid search.

    Supported inputs are documented in
    :mod:`stat_engine.transformations._array`.
    """

    def __init__(self) -> None:
        super().__init__()
        self._lambdas: FloatArray = np.empty((0,), dtype=np.float64)
        self._n_features: int | None = None

    def _expected_feature_count(self) -> int | None:
        return self._n_features

    def _fit(self, data: FloatArray) -> None:
        self._n_features = data.shape[1]
        self._lambdas = estimate_yeo_johnson_lambdas(data)

    def _transform(self, data: FloatArray) -> FloatArray:
        return yeo_johnson_forward(data, self._lambdas)

    def _inverse_transform(self, data: FloatArray) -> FloatArray:
        return yeo_johnson_inverse(data, self._lambdas)

    def _fitted_parameters(self) -> Mapping[str, Any]:
        return {
            "lambdas": self._lambdas.copy(),
            "n_features": self._n_features,
        }
