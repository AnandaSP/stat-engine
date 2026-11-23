"""Natural or base-specific logarithm."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from stat_engine.core.errors import ValidationError
from stat_engine.transformations._array import FloatArray, require_positive
from stat_engine.transformations._base import ElementwiseTransformer


class LogTransform(ElementwiseTransformer):
    """Elementwise logarithm with optional log base.

    Training and prediction values must be strictly positive. Supported inputs
    are documented in :mod:`stat_engine.transformations._array`.
    """

    def __init__(self, *, base: float | None = None) -> None:
        super().__init__()
        if base is None:
            self._log_base = np.e
            self._scale = 1.0
        else:
            positive_base = require_positive(base, field="base", exclusive=True)
            self._log_base = positive_base
            self._scale = 1.0 / np.log(positive_base)

    def _fitted_parameters(self) -> Mapping[str, Any]:
        return {"base": self._log_base, "scale": self._scale}

    def _validate_fit_domain(self, data: FloatArray) -> None:
        if np.any(data <= 0.0):
            raise ValidationError(
                "log transform requires strictly positive values",
                field="data",
            )

    def _forward(self, data: FloatArray) -> FloatArray:
        if np.any(data <= 0.0):
            raise ValidationError(
                "log transform requires strictly positive values",
                field="data",
            )
        return self._scale * np.log(data)

    def _backward(self, data: FloatArray) -> FloatArray:
        return np.power(self._log_base, data / self._scale)
