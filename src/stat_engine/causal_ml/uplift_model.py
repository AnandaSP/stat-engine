"""Uplift model: two-model contrast with propensity overlap diagnostics."""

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
    parse_propensity_causal_data,
    uplift_scores_from_t_learner,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult


class UpliftModel(Algorithm[PropensityCausalData, AnalysisResult]):
    """Uplift scores as mu1(X) - mu0(X) from arm-specific outcome models."""

    name = "uplift_model"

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
        mu0, mu1, uplift = uplift_scores_from_t_learner(sample)
        ate = sum(uplift) / len(uplift)
        association = observed_mean_difference(sample.treatment, sample.outcome)
        warnings = collect_overlap_warnings(propensity.overlap)
        stages = estimation_stages(
            method=self.name,
            base_ml=BaseMlModel.OLS,
            treatment_model="binomial_glm_propensity",
            outcome_stage="Separate OLS models for treated and control outcomes.",
            effect_stage=(
                "Uplift score = predicted treated outcome minus control outcome."
            ),
        )
        bundle = CausalMlFitBundle(
            propensity=propensity,
            individual_effects=uplift,
            ate=ate,
            mu0=mu0,
            mu1=mu1,
        )
        return causal_ml_result(
            self.name,
            bundle=bundle,
            estimand=CausalMlEstimand.ATE,
            observed_association=association,
            method_description=(
                "Two-model uplift targeting incremental outcome lift under "
                "treatment for continuous outcomes."
            ),
            stages=stages,
            warnings=warnings,
            extra_evidence={
                "also_supports": ("CATE", "ITE"),
                "uplift_scores": uplift,
            },
        )