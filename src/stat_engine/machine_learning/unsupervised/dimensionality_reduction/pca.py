"""Principal component analysis with fit/transform."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from stat_engine.core.errors import ValidationError
from stat_engine.machine_learning._base import TransformEstimator
from stat_engine.transformations._array import (
    FloatArray,
    restore_output_shape,
    validate_numerical_array,
)


@dataclass(frozen=True)
class PcaFit:
    """Typed result of :meth:`PCA.fit`."""

    components: tuple[tuple[float, ...], ...]
    explained_variance: tuple[float, ...]
    explained_variance_ratio: tuple[float, ...]
    mean: tuple[float, ...]
    n_components: int
    n_features: int
    n_samples: int


class PCA(TransformEstimator):
    """Linear projection onto orthogonal principal axes (full SVD)."""

    def __init__(
        self,
        *,
        n_components: int | None = None,
    ) -> None:
        super().__init__()
        self.n_components = n_components
        self._fit: PcaFit | None = None
        self._components: np.ndarray | None = None
        self._mean: np.ndarray | None = None

    @property
    def fit_result(self) -> PcaFit:
        self._check_fitted()
        assert self._fit is not None
        return self._fit

    @property
    def fitted_parameters(self) -> Mapping[str, Any]:
        self._check_fitted()
        assert self._fit is not None
        return {
            "components": self._fit.components,
            "explained_variance": self._fit.explained_variance,
            "explained_variance_ratio": self._fit.explained_variance_ratio,
            "mean": self._fit.mean,
            "n_components": self._fit.n_components,
        }

    def _min_samples_for_fit(self) -> int:
        return 2

    def _resolve_components(self, n_features: int, n_samples: int) -> int:
        max_rank = min(n_features, n_samples)
        if self.n_components is None:
            return max_rank
        if self.n_components < 1 or self.n_components > max_rank:
            raise ValidationError(
                f"n_components must be between 1 and {max_rank}",
                field="n_components",
            )
        return self.n_components

    def _fit_unsupervised(self, features: FloatArray) -> None:
        n_samples, n_features = features.shape
        k = self._resolve_components(n_features, n_samples)
        mean = np.mean(features, axis=0)
        centered = features - mean
        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
        components = vt[:k]
        divisor = max(n_samples - 1, 1)
        all_variance = (singular**2) / divisor
        variance = all_variance[:k]
        total = float(np.sum(all_variance))
        if total <= 0.0:
            ratios = tuple(0.0 for _ in range(k))
        else:
            ratios = tuple(float(value / total) for value in variance)
        self._mean = mean
        self._components = components
        self._fit = PcaFit(
            components=tuple(tuple(float(v) for v in row) for row in components),
            explained_variance=tuple(float(v) for v in variance),
            explained_variance_ratio=ratios,
            mean=tuple(float(v) for v in mean),
            n_components=k,
            n_features=n_features,
            n_samples=n_samples,
        )

    def _transform_values(self, features: FloatArray) -> FloatArray:
        assert self._mean is not None and self._components is not None
        centered = features - self._mean
        return centered @ self._components.T

    def _inverse_transform_values(self, features: FloatArray) -> FloatArray:
        assert self._mean is not None and self._components is not None
        if features.shape[1] != self._components.shape[0]:
            raise ValidationError(
                "projected data must have the same dimension as n_components",
                field="X",
            )
        return features @ self._components + self._mean

    def inverse_transform(self, X: object) -> np.ndarray:
        """Map low-dimensional scores back to the original feature space."""
        array, one_d = validate_numerical_array(X, min_samples=1)
        self._check_fitted()
        assert self._fit is not None
        if array.shape[1] != self._fit.n_components:
            raise ValidationError(
                f"expected {self._fit.n_components} projected features",
                field="X",
            )
        restored = self._inverse_transform_values(array)
        return restore_output_shape(restored, was_one_dimensional=one_d)