"""Variance inflation factors for OLS predictors."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.diagnostics._ols_context import ols_diagnostic_context, require_ols_fit
from stat_engine.diagnostics._result import diagnostic_result
from stat_engine.diagnostics._vif import variance_inflation_factors
from stat_engine.regression.linear._ols import OlsFit


class Vif(Algorithm[OlsFit, AnalysisResult]):
    """VIF from auxiliary regressions (does not refit the primary model)."""

    name = "vif"

    def validate(self, data: object) -> None:
        require_ols_fit(data)

    def execute(self, data: object) -> AnalysisResult:
        fit = require_ols_fit(data)
        context = ols_diagnostic_context(fit)
        evidence = variance_inflation_factors(context)
        warnings: list[str] = []
        max_vif = evidence["max_vif"]
        if isinstance(max_vif, float) and max_vif > 5.0:
            warnings.append(
                "At least one finite VIF exceeds 5; "
                "predictors may be partially collinear."
            )
        vif_list = evidence["variance_inflation_factors"]
        if isinstance(vif_list, list) and any(
            value == float("inf") for value in vif_list
        ):
            warnings.append(
                "At least one predictor is an exact linear combination of others."
            )
        return diagnostic_result(
            self.name,
            evidence=evidence,
            limitations=(
                "VIF uses auxiliary OLS fits on the design columns. "
                "The intercept is omitted from VIF.",
            ),
            warnings=warnings,
            interpretation=(
                "VIF = 1 / (1 - R²) for each predictor regressed on the others."
            ),
        )