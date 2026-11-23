"""Logarithm of one plus the input."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from stat_engine.core.errors import ValidationError
from stat_engine.transformations._array import FloatArray
from stat_engine.transformations._base import ElementwiseTransformer


class Log1pTransform(ElementwiseTransformer):
    """Elementwise ``log(1 + x)``.

    Values must be strictly greater than ``-1``. Supported inputs are
    documented in :mod:`stat_engine.transformations._array`.
    """

    def _fitted_parameters(self) -> Mapping[str, Any]:
        return {}

    def _validate_fit_domain(self, data: FloatArray) -> None:
        if np.any(data <= -1.0):
            raise ValidationError(
                "log1p transform requires values greater than -1",
                field="data",
            )

    def _forward(self, data: FloatArray) -> FloatArray:
        if np.any(data <= -1.0):
            raise ValidationError(
                "log1p transform requires values greater than -1",
                field="data",
            )
        return np.log1p(data)

    def _backward(self, data: FloatArray) -> FloatArray:
        return np.expm1(data)
