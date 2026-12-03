"""Penalized regression vs scikit-learn."""

from __future__ import annotations

import numpy as np
import pytest

from stat_engine.regression import ElasticNet, LassoRegression, RidgeRegression


def _require_sklearn() -> object:
    try:
        from sklearn import linear_model  # noqa: PLC0415

        return linear_model
    except ImportError as exc:
        pytest.skip(f"scikit-learn unavailable: {exc}")


def _coefs(result: object) -> list[float]:
    return result.metadata["evidence"]["fitting"]["coefficients"]


def test_ridge_matches_sklearn() -> None:
    linear_model = _require_sklearn()
    y = [2.0, 4.0, 5.0, 8.0, 11.0, 13.0]
    x1 = [0.0, 1.0, 1.0, 2.0, 3.0, 3.0]
    x2 = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    alpha = 1.5
    ours = RidgeRegression(alpha=alpha).run((y, (x1, x2)))
    design = np.column_stack([x1, x2])
    reference = linear_model.Ridge(alpha=alpha, fit_intercept=True).fit(design, y)
    expected = [float(reference.intercept_)] + list(reference.coef_)
    assert _coefs(ours) == pytest.approx(expected, rel=1e-6)


def test_lasso_matches_sklearn() -> None:
    linear_model = _require_sklearn()
    y = [3.0, 5.0, 7.0, 14.0, 18.0, 21.0]
    x1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    x2 = [0.0, 1.0, 1.0, 2.0, 2.0, 3.0]
    alpha = 0.35
    ours = LassoRegression(alpha=alpha, max_iter=8000).run((y, (x1, x2)))
    design = np.column_stack([x1, x2])
    reference = linear_model.Lasso(
        alpha=alpha,
        fit_intercept=True,
        max_iter=8000,
        tol=1e-4,
    ).fit(design, y)
    expected = [float(reference.intercept_)] + list(reference.coef_)
    assert _coefs(ours) == pytest.approx(expected, rel=1e-3, abs=1e-3)


def test_elastic_net_matches_sklearn() -> None:
    linear_model = _require_sklearn()
    y = [3.0, 5.0, 7.0, 14.0, 18.0, 21.0]
    x1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    x2 = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    alpha = 0.2
    l1_ratio = 0.4
    ours = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=8000).run(
        (y, (x1, x2)),
    )
    design = np.column_stack([x1, x2])
    reference = linear_model.ElasticNet(
        alpha=alpha,
        l1_ratio=l1_ratio,
        fit_intercept=True,
        max_iter=8000,
        tol=1e-4,
    ).fit(design, y)
    expected = [float(reference.intercept_)] + list(reference.coef_)
    assert _coefs(ours) == pytest.approx(expected, rel=1e-2, abs=1e-2)


def test_ridge_single_predictor() -> None:
    y = [1.0, 2.0, 3.0, 4.0, 5.0]
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    result = RidgeRegression(alpha=0.01).run((y, (x,)))
    assert len(_coefs(result)) == 2