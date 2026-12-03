"""Binary logistic regression classifier with fit/predict."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from stat_engine.machine_learning._base import Classifier
from stat_engine.regression.glm._irls import GlmFamily, GlmFit, fit_glm_irls
from stat_engine.regression.linear._ols import build_design_matrix
from stat_engine.transformations._array import FloatArray

_MAX_ETA = 30.0


@dataclass(frozen=True)
class LogisticRegressionFit:
    """Typed result of :meth:`LogisticRegression.fit`."""

    glm: GlmFit
    include_intercept: bool
    n_features: int
    n_samples: int


class LogisticRegression(Classifier):
    """Binomial logit classifier for labels in ``{0, 1}``.

    Training uses IRLS from the GLM regression stack. :meth:`predict_proba`
    returns two columns ``[P(y=0), P(y=1)]`` matching the scikit-learn layout.
    """

    def __init__(
        self,
        *,
        include_intercept: bool = True,
        max_iter: int = 100,
        probability_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.include_intercept = include_intercept
        self.max_iter = max_iter
        self.probability_threshold = probability_threshold
        self._fit: LogisticRegressionFit | None = None
        self._coefficients: np.ndarray | None = None

    @property
    def fit_result(self) -> LogisticRegressionFit:
        self._check_fitted()
        assert self._fit is not None
        return self._fit

    @property
    def fitted_parameters(self) -> Mapping[str, Any]:
        self._check_fitted()
        assert self._fit is not None
        return {
            "coefficients": self._fit.glm.coefficients,
            "coefficient_names": self._fit.glm.coefficient_names,
            "converged": self._fit.glm.converged,
            "iterations": self._fit.glm.iterations,
            "include_intercept": self.include_intercept,
            "n_features": self._fit.n_features,
            "n_samples": self._fit.n_samples,
        }

    def _min_samples_for_fit(self) -> int:
        return 3

    def _columns_from_matrix(self, features: FloatArray) -> list[list[float]]:
        return [features[:, index].tolist() for index in range(features.shape[1])]

    def _linear_predictor(self, features: FloatArray) -> np.ndarray:
        assert self._coefficients is not None
        design = build_design_matrix(
            self._columns_from_matrix(features),
            include_intercept=self.include_intercept,
        )
        return design @ self._coefficients

    @staticmethod
    def _sigmoid(eta: np.ndarray) -> np.ndarray:
        clipped = np.clip(eta, -_MAX_ETA, _MAX_ETA)
        return 1.0 / (1.0 + np.exp(-clipped))

    def _fit_supervised(self, features: FloatArray, target: np.ndarray) -> None:
        predictors = self._columns_from_matrix(features)
        glm = fit_glm_irls(
            target.astype(float).tolist(),
            predictors,
            family=GlmFamily.BINOMIAL,
            include_intercept=self.include_intercept,
            max_iter=self.max_iter,
        )
        self._fit = LogisticRegressionFit(
            glm=glm,
            include_intercept=self.include_intercept,
            n_features=features.shape[1],
            n_samples=features.shape[0],
        )
        self._coefficients = np.asarray(glm.coefficients, dtype=np.float64)

    def _predict_proba_values(self, features: FloatArray) -> FloatArray:
        positive = self._sigmoid(self._linear_predictor(features))
        negative = 1.0 - positive
        return np.column_stack([negative, positive])

    def _predict_values(self, features: FloatArray) -> FloatArray:
        positive = self._predict_proba_values(features)[:, 1]
        return (positive >= self.probability_threshold).astype(np.int64)