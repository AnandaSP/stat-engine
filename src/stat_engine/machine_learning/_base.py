"""Fit/predict contracts for the machine-learning subsystem."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from stat_engine.core.errors import ValidationError
from stat_engine.machine_learning._targets import (
    validate_binary_classification_target,
    validate_regression_target,
)
from stat_engine.transformations._array import (
    FloatArray,
    restore_output_shape,
    validate_numerical_array,
)

FloatVector = NDArray[np.float64]


class MachineLearningEstimator(ABC):
    """Stateful estimator with explicit :meth:`fit`."""

    def __init__(self) -> None:
        self._is_fitted = False
        self._n_features: int | None = None

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    @abstractmethod
    def fitted_parameters(self) -> Mapping[str, Any]:
        """Read-only snapshot of the learned state."""

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise ValidationError(
                "fit must be called before prediction or transformation",
                field="fit",
            )

    def _check_feature_count(self, features: int) -> None:
        if self._n_features is not None and features != self._n_features:
            raise ValidationError(
                f"expected {self._n_features} features but received {features}",
                field="X",
            )

    def _validate_features(
        self,
        X: object,
        *,
        min_samples: int = 1,
    ) -> tuple[FloatArray, bool]:
        array, one_d = validate_numerical_array(X, min_samples=min_samples)
        if self._is_fitted:
            self._check_feature_count(array.shape[1])
        return array, one_d

    def _min_samples_for_fit(self) -> int:
        return 1


class SupervisedEstimator(MachineLearningEstimator, ABC):
    """Estimator with features ``X`` and a supervised target ``y``."""

    def fit(self, X: object, y: object) -> SupervisedEstimator:
        features, _ = validate_numerical_array(
            X,
            min_samples=self._min_samples_for_fit(),
        )
        target = self._validate_target(y, n_samples=features.shape[0])
        self._n_features = features.shape[1]
        self._fit_supervised(features, target)
        self._is_fitted = True
        return self

    @abstractmethod
    def _validate_target(
        self,
        y: object,
        *,
        n_samples: int,
    ) -> FloatVector | np.ndarray:
        """Parse and validate the target vector."""

    @abstractmethod
    def _fit_supervised(
        self,
        features: FloatArray,
        target: FloatVector | np.ndarray,
    ) -> None:
        """Learn from validated arrays."""

    @abstractmethod
    def _predict_values(self, features: FloatArray) -> FloatArray:
        """Return model outputs for validated ``features``."""

    def predict(self, X: object) -> np.ndarray:
        features, one_d = self._validate_features(X)
        self._check_fitted()
        values = self._predict_values(features)
        return restore_output_shape(values, was_one_dimensional=one_d)


class Regressor(SupervisedEstimator, ABC):
    """Predicts a continuous response."""

    def _validate_target(self, y: object, *, n_samples: int) -> FloatVector:
        return validate_regression_target(y, n_samples=n_samples)


class Classifier(SupervisedEstimator, ABC):
    """Predicts discrete class labels."""

    def _validate_target(self, y: object, *, n_samples: int) -> np.ndarray:
        return validate_binary_classification_target(y, n_samples=n_samples)

    @abstractmethod
    def _predict_proba_values(self, features: FloatArray) -> FloatArray:
        """Return class probabilities with shape ``(n_samples, n_classes)``."""

    def predict_proba(self, X: object) -> np.ndarray:
        features, _ = self._validate_features(X)
        self._check_fitted()
        return self._predict_proba_values(features)


class UnsupervisedEstimator(MachineLearningEstimator, ABC):
    """Learns structure from features only."""

    def fit(self, X: object) -> UnsupervisedEstimator:
        features, _ = validate_numerical_array(
            X,
            min_samples=self._min_samples_for_fit(),
        )
        self._n_features = features.shape[1]
        self._fit_unsupervised(features)
        self._is_fitted = True
        return self

    @abstractmethod
    def _fit_unsupervised(self, features: FloatArray) -> None:
        """Learn from validated features."""


class TransformEstimator(UnsupervisedEstimator, ABC):
    """Unsupervised model with :meth:`transform`."""

    @abstractmethod
    def _transform_values(self, features: FloatArray) -> FloatArray:
        """Project validated features."""

    def transform(self, X: object) -> np.ndarray:
        features, one_d = self._validate_features(X)
        self._check_fitted()
        projected = self._transform_values(features)
        return restore_output_shape(projected, was_one_dimensional=one_d)

    def fit_transform(self, X: object) -> np.ndarray:
        self.fit(X)
        return self.transform(X)

    @abstractmethod
    def _inverse_transform_values(self, features: FloatArray) -> FloatArray:
        """Invert :meth:`transform` when defined."""

    def inverse_transform(self, X: object) -> np.ndarray:
        features, one_d = self._validate_features(X)
        self._check_fitted()
        restored = self._inverse_transform_values(features)
        return restore_output_shape(restored, was_one_dimensional=one_d)