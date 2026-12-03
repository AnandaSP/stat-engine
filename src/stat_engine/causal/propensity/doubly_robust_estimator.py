"""Augmented inverse probability weighting (doubly robust ATE)."""

from __future__ import annotations

from stat_engine.causal._causal import observed_mean_difference
from stat_engine.causal.propensity._propensity import (
    CausalEstimandTarget,
    PropensityCausalData,
    collect_overlap_warnings,
    doubly_robust_ate,
    fit_group_outcome_models,
    fit_propensity_model,
    parse_propensity_causal_data,
    predict_ols_column,
    propensity_estimator_result,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult


class DoublyRobustEstimator(Algorithm[PropensityCausalData, AnalysisResult]):
    """AIPW estimator combining propensity scores and outcome regression."""

    name = "doubly_robust_estimator"

    def __init__(
        self,
        *,
        include_intercept: bool = True,
        max_iter: int = 50,
        clip_lower: float = 1e-3,
        clip_upper: float = 1.0 - 1e-3,
    ) -> None:
        self.include_intercept = include_intercept
        self.max_iter = max_iter
        self.clip_bounds = (clip_lower, clip_upper)

    def validate(self, data: PropensityCausalData) -> None:
        parse_propensity_causal_data(data)

    def execute(self, data: PropensityCausalData) -> AnalysisResult:
        sample = parse_propensity_causal_data(data)
        model = fit_propensity_model(
            sample,
            include_intercept=self.include_intercept,
            max_iter=self.max_iter,
            clip_bounds=self.clip_bounds,
        )
        mu1_fit, mu0_fit = fit_group_outcome_models(sample)
        predictors = [list(column) for column in sample.covariates]
        mu1 = predict_ols_column(mu1_fit, predictors)
        mu0 = predict_ols_column(mu0_fit, predictors)
        estimate = doubly_robust_ate(
            sample,
            scores=model.propensity_scores,
            mu1=mu1,
            mu0=mu0,
        )
        association = observed_mean_difference(sample.treatment, sample.outcome)
        warnings = collect_overlap_warnings(model.overlap)
        diagnostics = {
            "outcome_model_treated_r_squared": mu1_fit.r_squared,
            "outcome_model_control_r_squared": mu0_fit.r_squared,
        }
        return propensity_estimator_result(
            self.name,
            target=CausalEstimandTarget.ATE,
            point_estimate=estimate,
            propensity=model,
            observed_association=association,
            estimator_description=(
                "Augmented IPW (AIPW): consistent if either propensity or "
                "outcome models are correctly specified."
            ),
            diagnostics=diagnostics,
            warnings=warnings,
        )