"""Ordinary least squares regressor with fit/predict."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from stat_engine.machine_learning._base import Regressor
from stat_engine.regression.linear._ols import OlsFit, build_design_matrix, fit_ols
from stat_engine.transformations._array import FloatArray

FloatVector = NDArray[np.float64]


@dataclass(frozen=True)
class LinearRegressionFit:
    """Typed result of :meth:`LinearRegression.fit`."""

    ols: OlsFit
    include_intercept: bool
    n_features: int
    n_samples: int


class LinearRegression(Regressor):
    """Multivariate OLS ``y ~ X`` with optional intercept.

    Coefficients use :func:`~stat_engine.regression.linear._ols.fit_ols` (same
    routine as the inferential regression package). Prediction applies the
    fitted linear functional without mutating caller buffers.
    """

    def __init__(self, *, include_intercept: bool = True) -> None:
        super().__init__()
        self.include_intercept = include_intercept
        self._fit: LinearRegressionFit | None = None
        self._coefficients: np.ndarray | None = None

    @property
    def fit_result(self) -> LinearRegressionFit:
        self._check_fitted()
        assert self._fit is not None
        return self._fit

    @property
    def fitted_parameters(self) -> Mapping[str, Any]:
        self._check_fitted()
        assert self._fit is not None
        return {
            "coefficients": self._fit.ols.coefficients,
            "coefficient_names": self._fit.ols.coefficient_names,
            "include_intercept": self.include_intercept,
            "r_squared": self._fit.ols.r_squared,
            "n_features": self._fit.n_features,
            "n_samples": self._fit.n_samples,
        }

    def _min_samples_for_fit(self) -> int:
        return 2

    def _columns_from_matrix(self, features: FloatArray) -> list[list[float]]:
        return [features[:, index].tolist() for index in range(features.shape[1])]

    def _fit_supervised(self, features: FloatArray, target: FloatVector) -> None:
        predictors = self._columns_from_matrix(features)
        ols = fit_ols(
            target.tolist(),
            predictors,
            include_intercept=self.include_intercept,
        )
        self._fit = LinearRegressionFit(
            ols=ols,
            include_intercept=self.include_intercept,
            n_features=features.shape[1],
            n_samples=features.shape[0],
        )
        self._coefficients = np.asarray(ols.coefficients, dtype=np.float64)

    def _predict_values(self, features: FloatArray) -> FloatArray:
        assert self._coefficients is not None
        design = build_design_matrix(
            self._columns_from_matrix(features),
            include_intercept=self.include_intercept,
        )
        predicted = design @ self._coefficients
        return np.asarray(predicted, dtype=np.float64)