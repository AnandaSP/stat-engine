"""S-learner: single outcome model with treatment as a feature."""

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
    fit_s_learner_outcome,
    fit_treatment_assignment,
    parse_propensity_causal_data,
    predict_s_learner,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult


class SLearner(Algorithm[PropensityCausalData, AnalysisResult]):
    """Estimate CATE via one joint outcome model ``Y ~ X + T``."""

    name = "s_learner"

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
        outcome_fit = fit_s_learner_outcome(sample)
        mu0, mu1 = predict_s_learner(outcome_fit, sample)
        cate = cate_from_mu(mu0, mu1)
        ate = sum(cate) / len(cate)
        association = observed_mean_difference(sample.treatment, sample.outcome)
        warnings = collect_overlap_warnings(propensity.overlap)
        ci = None
        if self.bootstrap_replicates > 0:

            def _s_cate(boot: PropensityCausalData) -> tuple[float, ...]:
                fit = fit_s_learner_outcome(boot)
                m0, m1 = predict_s_learner(fit, boot)
                return cate_from_mu(m0, m1)

            ci = bootstrap_ate_ci(
                sample,
                cate_fn=_s_cate,
                n_bootstrap=self.bootstrap_replicates,
                level=self.bootstrap_level,
                seed=self.seed,
            )
        stages = estimation_stages(
            method=self.name,
            base_ml=BaseMlModel.OLS,
            treatment_model="binomial_glm_propensity",
            outcome_stage="Single OLS outcome model with treatment indicator.",
            effect_stage=(
                "CATE(x) = E[Y|X=x,T=1] - E[Y|X=x,T=0] from the joint model."
            ),
        )
        bundle = CausalMlFitBundle(
            propensity=propensity,
            individual_effects=cate,
            ate=ate,
            mu0=mu0,
            mu1=mu1,
            extra={"outcome_model_r_squared": outcome_fit.r_squared},
        )
        return causal_ml_result(
            self.name,
            bundle=bundle,
            estimand=CausalMlEstimand.ATE,
            observed_association=association,
            method_description=(
                "S-learner with shared OLS surface; ATE is the mean predicted "
                "individual effect."
            ),
            stages=stages,
            warnings=warnings,
            confidence_interval=ci,
            extra_evidence={"also_supports": ("CATE", "ITE")},
        )