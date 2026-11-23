"""Common fit/transform interface for numerical transformers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import numpy as np

from stat_engine.core.errors import ValidationError
from stat_engine.transformations._array import (
    FloatArray,
    restore_output_shape,
    validate_numerical_array,
)


class NumericalTransformer(ABC):
    """Stateful transformer with explicit fit and transform steps.

    Subclasses store learned values after :meth:`fit`. :meth:`transform` never
    writes into the caller's input buffer. :meth:`fitted_parameters` exposes a
    read-only snapshot of the learned state.
    """

    def __init__(self) -> None:
        self._is_fitted = False

    @property
    def is_fitted(self) -> bool:
        """Return whether :meth:`fit` has completed successfully."""
        return self._is_fitted

    @property
    def fitted_parameters(self) -> Mapping[str, Any]:
        """Return fitted values. Raises when the transformer is not fitted."""
        self._check_fitted()
        return self._fitted_parameters()

    def fit(self, data: object) -> NumericalTransformer:
        """Learn parameters from ``data`` and return ``self``."""
        array, _one_d = validate_numerical_array(
            data,
            min_samples=self._min_samples_for_fit(),
        )
        self._fit(array)
        self._is_fitted = True
        return self

    def transform(self, data: object) -> np.ndarray:
        """Apply the learned transformation to a new array."""
        array, one_d = validate_numerical_array(data)
        self._check_fitted()
        self._check_feature_count(array.shape[1])
        transformed = self._transform(array)
        return restore_output_shape(transformed, was_one_dimensional=one_d)

    def fit_transform(self, data: object) -> np.ndarray:
        """Fit on ``data`` and return the transformed copy."""
        self.fit(data)
        return self.transform(data)

    def inverse_transform(self, data: object) -> np.ndarray:
        """Invert the transformation when a closed form exists."""
        array, one_d = validate_numerical_array(data)
        self._check_fitted()
        self._check_feature_count(array.shape[1])
        inverted = self._inverse_transform(array)
        return restore_output_shape(inverted, was_one_dimensional=one_d)

    def _min_samples_for_fit(self) -> int:
        return 1

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise ValidationError(
                "fit must be called before transform or inverse_transform",
                field="transform",
            )

    def _check_feature_count(self, features: int) -> None:
        expected = self._expected_feature_count()
        if expected is not None and features != expected:
            raise ValidationError(
                f"expected {expected} features but received {features}",
                field="data",
            )

    def _expected_feature_count(self) -> int | None:
        return None

    @abstractmethod
    def _fit(self, data: FloatArray) -> None:
        """Learn parameters from a validated two-dimensional array."""

    @abstractmethod
    def _transform(self, data: FloatArray) -> FloatArray:
        """Transform a validated array of the same feature count as fit data."""

    @abstractmethod
    def _inverse_transform(self, data: FloatArray) -> FloatArray:
        """Invert :meth:`_transform` when mathematically defined."""

    @abstractmethod
    def _fitted_parameters(self) -> Mapping[str, Any]:
        """Return a snapshot of learned parameters."""


class StatelessTransformer(NumericalTransformer):
    """Transformer whose fit step only validates the training domain."""

    def _fitted_parameters(self) -> Mapping[str, Any]:
        return {}


class ElementwiseTransformer(StatelessTransformer):
    """Apply the same elementwise map learned/validated at fit time."""

    def __init__(self) -> None:
        super().__init__()
        self._n_features: int | None = None

    def _expected_feature_count(self) -> int | None:
        return self._n_features

    def _fit(self, data: FloatArray) -> None:
        self._n_features = data.shape[1]
        self._validate_fit_domain(data)

    @abstractmethod
    def _validate_fit_domain(self, data: FloatArray) -> None:
        """Raise ``ValidationError`` when training values are out of domain."""

    @abstractmethod
    def _forward(self, data: FloatArray) -> FloatArray:
        """Elementwise forward map on a validated array."""

    @abstractmethod
    def _backward(self, data: FloatArray) -> FloatArray:
        """Elementwise inverse map on a validated array."""

    def _transform(self, data: FloatArray) -> FloatArray:
        return np.array(self._forward(data), dtype=np.float64, copy=True)

    def _inverse_transform(self, data: FloatArray) -> FloatArray:
        return np.array(self._backward(data), dtype=np.float64, copy=True)
