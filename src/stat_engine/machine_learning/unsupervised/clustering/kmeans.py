"""K-means clustering with Lloyd iterations."""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from stat_engine.machine_learning._base import UnsupervisedEstimator
from stat_engine.machine_learning.unsupervised.clustering._kmeans import (
    _assign_labels,
    _pairwise_sq_dists,
    fit_kmeans,
)
from stat_engine.transformations._array import FloatArray


@dataclass(frozen=True)
class KMeansFit:
    """Typed result of :meth:`KMeans.fit`."""

    cluster_centers: tuple[tuple[float, ...], ...]
    labels: tuple[int, ...]
    inertia: float
    n_clusters: int
    n_features: int
    n_samples: int


class KMeans(UnsupervisedEstimator):
    """Partition ``X`` into ``n_clusters`` via Lloyd's algorithm."""

    def __init__(
        self,
        *,
        n_clusters: int = 8,
        max_iter: int = 300,
        tolerance: float = 1e-4,
        n_init: int = 10,
        seed: int | None = None,
        generator: random.Random | None = None,
    ) -> None:
        super().__init__()
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.n_init = n_init
        self.seed = seed
        self._generator = generator
        self._fit: KMeansFit | None = None
        self._centers: np.ndarray | None = None

    @property
    def fit_result(self) -> KMeansFit:
        self._check_fitted()
        assert self._fit is not None
        return self._fit

    @property
    def fitted_parameters(self) -> Mapping[str, Any]:
        self._check_fitted()
        assert self._fit is not None
        return {
            "cluster_centers": self._fit.cluster_centers,
            "inertia": self._fit.inertia,
            "n_clusters": self._fit.n_clusters,
            "labels": self._fit.labels,
        }

    def _min_samples_for_fit(self) -> int:
        return max(self.n_clusters, 1)

    def _fit_unsupervised(self, features: FloatArray) -> None:
        centers, labels, inertia = fit_kmeans(
            features,
            n_clusters=self.n_clusters,
            max_iter=self.max_iter,
            tolerance=self.tolerance,
            n_init=self.n_init,
            seed=self.seed,
            generator=self._generator,
        )
        self._centers = centers
        center_tuple = tuple(tuple(float(value) for value in row) for row in centers)
        self._fit = KMeansFit(
            cluster_centers=center_tuple,
            labels=tuple(int(value) for value in labels),
            inertia=inertia,
            n_clusters=self.n_clusters,
            n_features=features.shape[1],
            n_samples=features.shape[0],
        )

    def predict(self, X: object) -> np.ndarray:
        features, one_d = self._validate_features(X)
        self._check_fitted()
        assert self._centers is not None
        labels = _assign_labels(features, self._centers)
        from stat_engine.transformations._array import restore_output_shape

        return restore_output_shape(labels.astype(np.int64), was_one_dimensional=one_d)

    def transform(self, X: object) -> np.ndarray:
        """Return distances from each sample to every cluster center."""
        features, one_d = self._validate_features(X)
        self._check_fitted()
        assert self._centers is not None
        distances = np.sqrt(_pairwise_sq_dists(features, self._centers))
        from stat_engine.transformations._array import restore_output_shape

        return restore_output_shape(distances, was_one_dimensional=one_d)