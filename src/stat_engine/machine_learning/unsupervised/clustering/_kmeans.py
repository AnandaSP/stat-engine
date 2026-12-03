"""K-means helpers (Lloyd iteration and k-means++ seeding)."""

from __future__ import annotations

import random

import numpy as np

from stat_engine.core._rng import resolve_generator
from stat_engine.core.errors import ValidationError
from stat_engine.transformations._array import FloatArray


def _pairwise_sq_dists(a: FloatArray, b: FloatArray) -> FloatArray:
    """Squared Euclidean distances between rows of ``a`` and ``b``."""
    a_sq = np.sum(a * a, axis=1, keepdims=True)
    b_sq = np.sum(b * b, axis=1, keepdims=True).T
    cross = a @ b.T
    distances = a_sq + b_sq - 2.0 * cross
    return np.maximum(distances, 0.0)


def _assign_labels(features: FloatArray, centers: FloatArray) -> np.ndarray:
    distances = _pairwise_sq_dists(features, centers)
    return np.argmin(distances, axis=1)


def _recompute_centers(
    features: FloatArray,
    labels: np.ndarray,
    n_clusters: int,
    *,
    generator: random.Random,
) -> FloatArray:
    _, n_features = features.shape
    centers = np.zeros((n_clusters, n_features), dtype=np.float64)
    for cluster in range(n_clusters):
        mask = labels == cluster
        if not np.any(mask):
            centers[cluster] = features[generator.randrange(len(features))]
        else:
            centers[cluster] = np.mean(features[mask], axis=0)
    return centers


def kmeans_plus_plus_init(
    features: FloatArray,
    n_clusters: int,
    *,
    generator: random.Random,
) -> FloatArray:
    n_samples, _ = features.shape
    if n_clusters > n_samples:
        raise ValidationError(
            "n_clusters cannot exceed the number of samples",
            field="n_clusters",
        )
    centers = np.empty((n_clusters, features.shape[1]), dtype=np.float64)
    first = generator.randrange(n_samples)
    centers[0] = features[first]
    closest_sq = _pairwise_sq_dists(features, centers[0:1]).ravel()
    for index in range(1, n_clusters):
        total = float(np.sum(closest_sq))
        if total <= 0.0:
            centers[index] = features[generator.randrange(n_samples)]
            closest_sq = np.minimum(
                closest_sq,
                _pairwise_sq_dists(features, centers[index : index + 1]).ravel(),
            )
            continue
        probabilities = closest_sq / total
        cumulative = np.cumsum(probabilities)
        draw = generator.random()
        chosen = int(np.searchsorted(cumulative, draw))
        chosen = min(chosen, n_samples - 1)
        centers[index] = features[chosen]
        closest_sq = np.minimum(
            closest_sq,
            _pairwise_sq_dists(features, centers[index : index + 1]).ravel(),
        )
    return centers


def fit_kmeans(
    features: FloatArray,
    *,
    n_clusters: int,
    max_iter: int,
    tolerance: float,
    n_init: int,
    seed: int | None,
    generator: random.Random | None,
) -> tuple[FloatArray, np.ndarray, float]:
    """Return centers, labels on training data, and inertia."""
    if n_clusters < 1:
        raise ValidationError("n_clusters must be at least 1", field="n_clusters")
    if max_iter < 1:
        raise ValidationError("max_iter must be at least 1", field="max_iter")
    if tolerance < 0.0:
        raise ValidationError("tolerance must be non-negative", field="tolerance")
    if n_init < 1:
        raise ValidationError("n_init must be at least 1", field="n_init")
    best_inertia = float("inf")
    best_centers: FloatArray | None = None
    best_labels: np.ndarray | None = None
    base_generator, _, _ = resolve_generator(generator=generator, seed=seed)
    for init_index in range(n_init):
        if init_index == 0:
            init_generator = base_generator
        elif seed is not None:
            init_generator = random.Random(seed + init_index)
        else:
            init_generator = random.Random()
        centers = kmeans_plus_plus_init(
            features,
            n_clusters,
            generator=init_generator,
        )
        for _ in range(max_iter):
            labels = _assign_labels(features, centers)
            updated = _recompute_centers(
                features,
                labels,
                n_clusters,
                generator=init_generator,
            )
            center_shift = np.linalg.norm(updated - centers)
            centers = updated
            if center_shift <= tolerance:
                break
        labels = _assign_labels(features, centers)
        distances = _pairwise_sq_dists(features, centers)
        inertia = float(np.sum(distances[np.arange(len(labels)), labels]))
        if inertia < best_inertia:
            best_inertia = inertia
            best_centers = centers
            best_labels = labels
    assert best_centers is not None and best_labels is not None
    return best_centers, best_labels, best_inertia