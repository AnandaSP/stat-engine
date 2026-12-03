"""Logistic (binomial logit) regression."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.correlation._level import require_confidence_level
from stat_engine.regression.glm._diagnostics import glm_diagnostics
from stat_engine.regression.glm._inference import glm_inference
from stat_engine.regression.glm._irls import GlmFamily, fit_glm_irls
from stat_engine.regression.glm._result import glm_regression_result
from stat_engine.regression.glm._sample import require_logistic_regression_input


class LogisticRegression(Algorithm[object, AnalysisResult]):
    """Binomial GLM with logit link for binary {0, 1} responses."""

    name = "logistic_regression"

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
        require_logistic_regression_input(data)

    def execute(self, data: object) -> AnalysisResult:
        response, predictors, missing = require_logistic_regression_input(data)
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
            family=GlmFamily.BINOMIAL,
            include_intercept=self.include_intercept,
            coefficient_names=names,
            max_iter=self.max_iter,
        )
        if not fit.converged:
            warnings.append("IRLS did not converge within the iteration limit.")
        inference = glm_inference(fit, confidence_level=self.confidence_level)
        diagnostics = glm_diagnostics(fit)
        interpretation = (
            "Binomial GLM with logit link. Coefficients are on the log-odds "
            "scale; exponentiated values are odds ratios holding other "
            "predictors fixed."
        )
        return glm_regression_result(
            self.name,
            fit=fit,
            inference=inference,
            diagnostics=diagnostics,
            assumptions=(
                "Independent Bernoulli responses with logit link.",
                "Variance is mu (1 - mu); asymptotic Wald inference is approximate.",
                "Perfect separation can make coefficients unstable.",
            ),
            warnings=warnings,
            interpretation=interpretation,
        )