"""Box-Cox power transform with per-column lambda estimation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from stat_engine.core.errors import ValidationError
from stat_engine.transformations._array import FloatArray
from stat_engine.transformations._base import NumericalTransformer
from stat_engine.transformations._power import (
    boxcox_forward,
    boxcox_inverse,
    estimate_boxcox_lambdas,
)


class BoxCoxTransform(NumericalTransformer):
    """Box-Cox transform with optional constant shift for non-positive data.

    At :meth:`fit`, each column receives a shift so that ``x + shift`` is
    strictly positive, then a lambda is chosen by maximizing the profile
    log-likelihood on a fixed grid. Supported inputs are documented in
    :mod:`stat_engine.transformations._array`.
    """

    def __init__(self, *, shift: float = 0.0) -> None:
        super().__init__()
        if shift < 0.0:
            raise ValidationError("shift must be non-negative", field="shift")
        self._initial_shift = float(shift)
        self._shift = np.empty(0, dtype=np.float64)
        self._lambdas: FloatArray = np.empty((0,), dtype=np.float64)
        self._n_features: int | None = None

    def _expected_feature_count(self) -> int | None:
        return self._n_features

    def _fit(self, data: FloatArray) -> None:
        self._n_features = data.shape[1]
        self._shift = np.empty(data.shape[1], dtype=np.float64)
        adjusted = np.empty_like(data)
        for column in range(data.shape[1]):
            column_values = data[:, column]
            minimum = float(np.min(column_values))
            auto = max(0.0, self._initial_shift)
            if minimum + auto <= 0.0:
                auto = (1.0 - minimum) if minimum <= 0.0 else auto
            self._shift[column] = auto
            adjusted[:, column] = column_values + auto
            if np.any(adjusted[:, column] <= 0.0):
                raise ValidationError(
                    "box-cox requires strictly positive shifted values",
                    field="data",
                )
        self._lambdas = estimate_boxcox_lambdas(adjusted)

    def _transform(self, data: FloatArray) -> FloatArray:
        shifted = data + self._shift
        if np.any(shifted <= 0.0):
            raise ValidationError(
                "box-cox requires x + shift to be strictly positive",
                field="data",
            )
        return boxcox_forward(shifted, self._lambdas)

    def _inverse_transform(self, data: FloatArray) -> FloatArray:
        original = boxcox_inverse(data, self._lambdas)
        return original - self._shift

    def _fitted_parameters(self) -> Mapping[str, Any]:
        return {
            "shift": self._shift.copy(),
            "lambdas": self._lambdas.copy(),
            "n_features": self._n_features,
        }
