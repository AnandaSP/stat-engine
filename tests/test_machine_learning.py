"""Machine learning estimators: validation and sklearn comparisons."""

from __future__ import annotations

import numpy as np
import pytest

from stat_engine.core import ValidationError
from stat_engine.machine_learning import (
    PCA,
    KMeans,
    LinearRegression,
    LogisticRegression,
)


def _require_sklearn() -> tuple[object, object, object, object]:
    try:
        from sklearn.cluster import KMeans as SklearnKMeans
        from sklearn.decomposition import PCA as SklearnPCA
        from sklearn.linear_model import LinearRegression as SklearnLinearRegression
        from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
    except ImportError as exc:
        pytest.skip(f"sklearn unavailable: {exc}")
    return (
        SklearnLinearRegression,
        SklearnLogisticRegression,
        SklearnKMeans,
        SklearnPCA,
    )


def test_predict_requires_fit() -> None:
    model = LinearRegression()
    with pytest.raises(ValidationError, match="fit must be called"):
        model.predict([[1.0, 2.0]])


def test_fit_does_not_mutate_X() -> None:
    X = np.array(
        [
            [1.0, 2.0],
            [2.0, 1.0],
            [3.0, 4.0],
            [4.0, 2.0],
            [5.0, 3.0],
        ]
    )
    original = X.copy()
    y = np.array([1.5, 2.1, 3.4, 3.9, 5.2])
    LinearRegression().fit(X, y)
    np.testing.assert_array_equal(X, original)


def test_feature_count_mismatch_on_predict() -> None:
    X = np.array(
        [
            [1.0, 2.0],
            [2.0, 1.0],
            [3.0, 4.0],
            [4.0, 2.0],
            [5.0, 3.0],
        ]
    )
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    model = LinearRegression().fit(X, y)
    with pytest.raises(ValidationError, match="expected 2 features"):
        model.predict([[1.0, 2.0, 3.0]])


def test_logistic_rejects_single_class() -> None:
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([1, 1, 1, 1])
    with pytest.raises(ValidationError, match="both classes"):
        LogisticRegression().fit(X, y)


def test_linear_regression_sklearn_match() -> None:
    SklearnLinearRegression, _, _, _ = _require_sklearn()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3))
    coef = np.array([0.5, -1.0, 2.0])
    y = X @ coef + 0.25 + rng.normal(scale=0.1, size=80)
    ours = LinearRegression().fit(X, y)
    reference = SklearnLinearRegression().fit(X, y)
    ours_coef = np.asarray(ours.fitted_parameters["coefficients"], dtype=float)
    ref_coef = np.concatenate([[reference.intercept_], reference.coef_])
    np.testing.assert_allclose(ours_coef, ref_coef, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        ours.predict(X),
        reference.predict(X),
        rtol=1e-9,
        atol=1e-9,
    )


def test_logistic_regression_sklearn_match() -> None:
    _, SklearnLogisticRegression, _, _ = _require_sklearn()
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 2))
    logits = 0.3 + 0.9 * X[:, 0] - 0.4 * X[:, 1]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=120) < probs).astype(int)
    ours = LogisticRegression(max_iter=200).fit(X, y)
    reference = SklearnLogisticRegression(max_iter=200, solver="lbfgs").fit(X, y)
    np.testing.assert_allclose(
        ours.predict_proba(X)[:, 1],
        reference.predict_proba(X)[:, 1],
        rtol=2e-2,
        atol=2e-2,
    )
    agreement = float(np.mean(ours.predict(X) == reference.predict(X)))
    assert agreement >= 0.95


def test_kmeans_sklearn_match_with_single_init() -> None:
    _, _, SklearnKMeans, _ = _require_sklearn()
    rng = np.random.default_rng(2)
    X = np.vstack(
        [
            rng.normal(loc=(0.0, 0.0), scale=0.2, size=(40, 2)),
            rng.normal(loc=(3.0, 3.0), scale=0.2, size=(40, 2)),
        ]
    )
    ours = KMeans(n_clusters=2, n_init=1, seed=11).fit(X)
    reference = SklearnKMeans(n_clusters=2, n_init=1, random_state=11).fit(X)
    assert ours.fit_result.inertia == pytest.approx(
        reference.inertia_,
        rel=5e-2,
        abs=5e-2,
    )


def test_pca_sklearn_match() -> None:
    _, _, _, SklearnPCA = _require_sklearn()
    rng = np.random.default_rng(3)
    X = rng.normal(size=(50, 4))
    ours = PCA(n_components=2).fit(X)
    reference = SklearnPCA(n_components=2).fit(X)
    np.testing.assert_allclose(
        ours.fitted_parameters["explained_variance_ratio"],
        reference.explained_variance_ratio_,
        rtol=1e-10,
        atol=1e-10,
    )
    projected = ours.transform(X)
    ref_projected = reference.transform(X)
    for column in range(projected.shape[1]):
        sign = np.sign(projected[0, column]) * np.sign(ref_projected[0, column])
        if sign == 0:
            sign = 1.0
        np.testing.assert_allclose(
            projected[:, column],
            sign * ref_projected[:, column],
            rtol=1e-9,
            atol=1e-9,
        )


def test_pca_inverse_transform_loses_information_when_undercomplete() -> None:
    rng = np.random.default_rng(9)
    X = rng.normal(size=(20, 5))
    model = PCA(n_components=3).fit(X)
    reduced = model.transform(X)
    restored = model.inverse_transform(reduced)
    assert restored.shape == X.shape
    np.testing.assert_allclose(restored, X, rtol=0.0, atol=1.5)