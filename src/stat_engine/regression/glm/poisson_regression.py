"""Poisson (log-linear) regression."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.correlation._level import require_confidence_level
from stat_engine.regression.glm._diagnostics import glm_diagnostics
from stat_engine.regression.glm._inference import glm_inference
from stat_engine.regression.glm._irls import GlmFamily, fit_glm_irls
from stat_engine.regression.glm._result import glm_regression_result
from stat_engine.regression.glm._sample import require_poisson_regression_input


class PoissonRegression(Algorithm[object, AnalysisResult]):
    """Poisson GLM with log link for non-negative count responses."""

    name = "poisson_regression"

    def __init__(
        self,
        *,
        include_intercept: bool = True,
        confidence_level: float = 0.95,
        coefficient_names: tuple[str, ...] | None = None,
        max_iter: int = 50,
    ) -> None:
        self.include_intercept = include_intercept
        self.confidence_level = require_confidence_level(confidence_level)
        self.coefficient_names = coefficient_names
        self.max_iter = max_iter

    def validate(self, data: object) -> None:
        require_poisson_regression_input(data)

    def execute(self, data: object) -> AnalysisResult:
        response, predictors, missing = require_poisson_regression_input(data)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing values.")
        names = list(self.coefficient_names) if self.coefficient_names else None
        if names is not None:
            expected = len(predictors) + (1 if self.include_intercept else 0)
            if len(names) != expected:
                warnings.append(
                    "coefficient_names length mismatch; default names used instead."
                )
                names = None
        fit = fit_glm_irls(
            response,
            predictors,
            family=GlmFamily.POISSON,
            include_intercept=self.include_intercept,
            coefficient_names=names,
            max_iter=self.max_iter,
        )
        if not fit.converged:
            warnings.append("IRLS did not converge within the iteration limit.")
        inference = glm_inference(fit, confidence_level=self.confidence_level)
        diagnostics = glm_diagnostics(fit)
        interpretation = (
            "Poisson GLM with log link. Coefficients are log rate ratios; "
            "exp(beta) multiplies the expected count when a predictor rises "
            "by one unit, holding others fixed."
        )
        return glm_regression_result(
            self.name,
            fit=fit,
            inference=inference,
            diagnostics=diagnostics,
            assumptions=(
                "Independent Poisson counts with log link and equi-dispersion.",
                "Under-dispersion or over-dispersion may bias nominal Wald errors.",
            ),
            warnings=warnings,
            interpretation=interpretation,
        )