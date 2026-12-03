"""DR-learner: doubly robust pseudo-outcome regression."""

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
    fit_dr_learner,
    fit_treatment_assignment,
    parse_propensity_causal_data,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult


class DRLearner(Algorithm[PropensityCausalData, AnalysisResult]):
    """Second-stage regression on doubly robust pseudo-outcomes."""

    name = "dr_learner"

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
        tau_fit, cate, ate_dr = fit_dr_learner(sample, propensity)
        ate_surface = sum(cate) / len(cate)
        association = observed_mean_difference(sample.treatment, sample.outcome)
        warnings = collect_overlap_warnings(propensity.overlap)
        stages = estimation_stages(
            method=self.name,
            base_ml=BaseMlModel.OLS,
            treatment_model="binomial_glm_propensity",
            outcome_stage="Arm-specific OLS models for mu0(X) and mu1(X).",
            effect_stage=(
                "Doubly robust influence psi_i; ATE reported as mean(psi) "
                "with optional OLS CATE surface."
            ),
        )
        extra: dict[str, object] = {"ate_doubly_robust_influence": ate_dr}
        if tau_fit is not None:
            extra["tau_surface_r_squared"] = tau_fit.r_squared
        bundle = CausalMlFitBundle(
            propensity=propensity,
            individual_effects=cate,
            ate=ate_dr,
            extra=extra,
        )
        return causal_ml_result(
            self.name,
            bundle=bundle,
            estimand=CausalMlEstimand.ATE,
            observed_association=association,
            method_description=(
                "DR-learner: ATE uses the doubly robust mean influence; "
                f"CATE surface mean is {ate_surface:.6g} when OLS second stage fits."
            ),
            stages=stages,
            warnings=warnings,
            extra_evidence={
                "also_supports": ("CATE", "ITE"),
                "ate_doubly_robust": ate_dr,
                "ate_cate_surface_mean": ate_surface,
            },
        )