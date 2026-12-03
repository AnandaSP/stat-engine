"""Negative binomial (log-linked) regression with NB2 variance."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.correlation._level import require_confidence_level
from stat_engine.regression.glm._diagnostics import glm_diagnostics
from stat_engine.regression.glm._inference import glm_inference
from stat_engine.regression.glm._irls import (
    GlmFamily,
    estimate_negative_binomial_alpha,
    fit_glm_irls,
)
from stat_engine.regression.glm._result import glm_regression_result
from stat_engine.regression.glm._sample import (
    require_negative_binomial_regression_input,
)


class NegativeBinomialRegression(Algorithm[object, AnalysisResult]):
    """Negative-binomial GLM with log link and variance mu + alpha mu^2."""

    name = "negative_binomial_regression"

    def __init__(
        self,
        *,
        include_intercept: bool = True,
        confidence_level: float = 0.95,
        coefficient_names: tuple[str, ...] | None = None,
        dispersion_alpha: float | None = None,
        estimate_alpha: bool = False,
        max_iter: int = 50,
    ) -> None:
        self.include_intercept = include_intercept
        self.confidence_level = require_confidence_level(confidence_level)
        self.coefficient_names = coefficient_names
        self.dispersion_alpha = dispersion_alpha
        self.estimate_alpha = estimate_alpha
        self.max_iter = max_iter

    def validate(self, data: object) -> None:
        require_negative_binomial_regression_input(data)

    def execute(self, data: object) -> AnalysisResult:
        response, predictors, missing = require_negative_binomial_regression_input(data)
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
        alpha = self.dispersion_alpha
        if self.estimate_alpha:
            alpha = estimate_negative_binomial_alpha(
                response,
                predictors,
                include_intercept=self.include_intercept,
            )
            warnings.append(
                f"Estimated negative-binomial dispersion alpha={alpha:.6g} "
                "from a Poisson auxiliary fit."
            )
        elif alpha is None:
            alpha = 1.0
            warnings.append(
                "No dispersion_alpha supplied; using alpha=1.0 for the NB2 variance."
            )
        fit = fit_glm_irls(
            response,
            predictors,
            family=GlmFamily.NEGATIVE_BINOMIAL,
            include_intercept=self.include_intercept,
            coefficient_names=names,
            dispersion_alpha=alpha,
            max_iter=self.max_iter,
        )
        if not fit.converged:
            warnings.append("IRLS did not converge within the iteration limit.")
        inference = glm_inference(fit, confidence_level=self.confidence_level)
        diagnostics = glm_diagnostics(fit)
        interpretation = (
            "Negative-binomial GLM with log link and NB2 variance "
            "mu + alpha mu^2. Suited to over-dispersed counts relative to Poisson."
        )
        return glm_regression_result(
            self.name,
            fit=fit,
            inference=inference,
            diagnostics=diagnostics,
            assumptions=(
                "Independent over-dispersed counts with log link.",
                "Dispersion alpha is fixed during IRLS; inference is asymptotic Wald.",
            ),
            warnings=warnings,
            interpretation=interpretation,
        )