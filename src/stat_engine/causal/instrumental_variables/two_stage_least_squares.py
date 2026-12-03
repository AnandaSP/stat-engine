"""Two-stage least squares (2SLS) for linear IV models."""

from __future__ import annotations

from stat_engine.causal.instrumental_variables._iv import (
    EXCLUSION_RESTRICTION,
    InstrumentalVariableData,
    fit_two_stage_least_squares,
    iv_estimand_description,
    iv_statistical_result,
    parse_iv_data,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import StatisticalTestResult
from stat_engine.hypothesis_testing._hypothesis import require_significance_level


class TwoStageLeastSquares(
    Algorithm[InstrumentalVariableData, StatisticalTestResult],
):
    """Linear two-stage least squares for one endogenous regressor.

    Reports the structural coefficient on the endogenous variable with
    homoskedastic standard errors, first-stage strength, and explicit IV
    assumptions (including exclusion, which is not tested here).
    """

    name = "two_stage_least_squares"

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        confidence_level: float = 0.95,
    ) -> None:
        self.alpha = require_significance_level(alpha)
        self.confidence_level = require_significance_level(confidence_level)

    def validate(self, data: InstrumentalVariableData) -> None:
        parse_iv_data(data)

    def execute(self, data: InstrumentalVariableData) -> StatisticalTestResult:
        sample = parse_iv_data(data)
        fit = fit_two_stage_least_squares(
            sample,
            confidence_level=self.confidence_level,
        )
        warnings: list[str] = [
            EXCLUSION_RESTRICTION,
        ]
        if fit.first_stage.weak_instrument_warning:
            warnings.append(
                "First-stage F statistic is below 10; IV estimates may be "
                "biased toward OLS and inference unreliable."
            )
        diagnostics = {
            "coefficient_names": fit.coefficient_names,
            "coefficients": fit.coefficients,
            "ols_comparison": fit.ols_endogenous_coefficient,
        }
        return iv_statistical_result(
            self.name,
            fit=fit,
            estimand_description=iv_estimand_description(binary_wald=False),
            alpha=self.alpha,
            warnings=warnings,
            extra_diagnostics=diagnostics,
        )