"""T-learner: separate outcome models by treatment arm."""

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
    bootstrap_ate_ci,
    cate_from_mu,
    causal_ml_result,
    estimation_stages,
    fit_t_learner_outcomes,
    fit_treatment_assignment,
    parse_propensity_causal_data,
    predict_t_learner,
    run_cate_function_t_learner,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult


class TLearner(Algorithm[PropensityCausalData, AnalysisResult]):
    """Estimate CATE via arm-specific outcome regressions."""

    name = "t_learner"

    def __init__(
        self,
        *,
        include_intercept: bool = True,
        max_iter: int = 50,
        clip_lower: float = 1e-3,
        clip_upper: float = 1.0 - 1e-3,
        bootstrap_replicates: int = 0,
        bootstrap_level: float = 0.95,
        seed: int | None = None,
    ) -> None:
        self.include_intercept = include_intercept
        self.max_iter = max_iter
        self.clip_bounds = (clip_lower, clip_upper)
        self.bootstrap_replicates = bootstrap_replicates
        self.bootstrap_level = bootstrap_level
        self.seed = seed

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
        mu1_fit, mu0_fit = fit_t_learner_outcomes(sample)
        mu0, mu1 = predict_t_learner(mu1_fit, mu0_fit, sample)
        cate = cate_from_mu(mu0, mu1)
        ate = sum(cate) / len(cate)
        association = observed_mean_difference(sample.treatment, sample.outcome)
        warnings = collect_overlap_warnings(propensity.overlap)
        ci = None
        if self.bootstrap_replicates > 0:
            ci = bootstrap_ate_ci(
                sample,
                cate_fn=run_cate_function_t_learner,
                n_bootstrap=self.bootstrap_replicates,
                level=self.bootstrap_level,
                seed=self.seed,
            )
        stages = estimation_stages(
            method=self.name,
            base_ml=BaseMlModel.OLS,
            treatment_model="binomial_glm_propensity",
            outcome_stage="OLS outcome models fit separately on T=1 and T=0.",
            effect_stage="CATE(x) = mu1(x) - mu0(x).",
        )
        bundle = CausalMlFitBundle(
            propensity=propensity,
            individual_effects=cate,
            ate=ate,
            mu0=mu0,
            mu1=mu1,
            extra={
                "outcome_model_treated_r_squared": mu1_fit.r_squared,
                "outcome_model_control_r_squared": mu0_fit.r_squared,
            },
        )
        return causal_ml_result(
            self.name,
            bundle=bundle,
            estimand=CausalMlEstimand.ATE,
            observed_association=association,
            method_description=(
                "T-learner with arm-specific OLS surfaces; overlap diagnostics "
                "come from the propensity model."
            ),
            stages=stages,
            warnings=warnings,
            confidence_interval=ci,
            extra_evidence={"also_supports": ("CATE", "ITE")},
        )