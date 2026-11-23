"""Non-negative square root."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from stat_engine.core.errors import ValidationError
from stat_engine.transformations._array import FloatArray
from stat_engine.transformations._base import ElementwiseTransformer


class SqrtTransform(ElementwiseTransformer):
    """Elementwise square root.

    Values must be non-negative. Supported inputs are documented in
    :mod:`stat_engine.transformations._array`.
    """

    def _fitted_parameters(self) -> Mapping[str, Any]:
        return {}

    def _validate_fit_domain(self, data: FloatArray) -> None:
        if np.any(data < 0.0):
            raise ValidationError(
                "sqrt transform requires non-negative values",
                field="data",
            )

    def _forward(self, data: FloatArray) -> FloatArray:
        if np.any(data < 0.0):
            raise ValidationError(
                "sqrt transform requires non-negative values",
                field="data",
            )
        return np.sqrt(data)

    def _backward(self, data: FloatArray) -> FloatArray:
        if np.any(data < 0.0):
            raise ValidationError(
                "sqrt inverse requires non-negative transformed values",
                field="data",
            )
        return np.square(data)
