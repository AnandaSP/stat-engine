"""X-learner: imputed effect models combined with propensity weighting."""

from __future__ import annotations

from stat_engine.causal._causal import observed_mean_difference
from stat_engine.causal.propensity._propensity import (
    PropensityCausalData,
    collect_overlap_warnings,
)
from stat_engine.causal_ml._causal_ml import (
    BaseMlModel,
    CausalMlEstimand,
    CausalMlFitBundle,
    causal_ml_result,
    estimation_stages,
    fit_treatment_assignment,
    fit_x_learner,
    parse_propensity_causal_data,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult


class XLearner(Algorithm[PropensityCausalData, AnalysisResult]):
    """Meta-learner combining imputed treatment effects from both arms."""

    name = "x_learner"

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
        propensity = fit_treatment_assignment(
            sample,
            include_intercept=self.include_intercept,
            max_iter=self.max_iter,
            clip_bounds=self.clip_bounds,
        )
        tau1_fit, tau0_fit, cate = fit_x_learner(sample, propensity)
        ate = sum(cate) / len(cate)
        association = observed_mean_difference(sample.treatment, sample.outcome)
        warnings = collect_overlap_warnings(propensity.overlap)
        stages = estimation_stages(
            method=self.name,
            base_ml=BaseMlModel.OLS,
            treatment_model="binomial_glm_propensity",
            outcome_stage="Arm-specific OLS nuisance models for mu0 and mu1.",
            effect_stage=(
                "Impute pseudo-effects on treated and control, regress with OLS, "
                "combine with propensity weights e(X) and 1-e(X)."
            ),
        )
        extra: dict[str, object] = {}
        if tau1_fit is not None:
            extra["tau_model_treated_r_squared"] = tau1_fit.r_squared
        if tau0_fit is not None:
            extra["tau_model_control_r_squared"] = tau0_fit.r_squared
        bundle = CausalMlFitBundle(
            propensity=propensity,
            individual_effects=cate,
            ate=ate,
            extra=extra,
        )
        return causal_ml_result(
            self.name,
            bundle=bundle,
            estimand=CausalMlEstimand.ATE,
            observed_association=association,
            method_description=(
                "X-learner with OLS effect surfaces and propensity-weighted "
                "blending for heterogeneity."
            ),
            stages=stages,
            warnings=warnings,
            extra_evidence={"also_supports": ("CATE", "ITE")},
        )