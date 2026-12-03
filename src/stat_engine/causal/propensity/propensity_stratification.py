"""Propensity score stratification for the ATE."""

from __future__ import annotations

from stat_engine.causal._causal import observed_mean_difference
from stat_engine.causal.propensity._propensity import (
    CausalEstimandTarget,
    PropensityCausalData,
    collect_overlap_warnings,
    fit_propensity_model,
    parse_propensity_causal_data,
    propensity_estimator_result,
    propensity_strata,
    stratified_ate,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult


class PropensityStratification(Algorithm[PropensityCausalData, AnalysisResult]):
    """Within-stratum mean differences aggregated with sample weights."""

    name = "propensity_stratification"

    def __init__(
        self,
        *,
        n_strata: int = 5,
        include_intercept: bool = True,
        max_iter: int = 50,
        clip_lower: float = 1e-3,
        clip_upper: float = 1.0 - 1e-3,
    ) -> None:
        if n_strata < 2:
            raise ValidationError("n_strata must be at least 2", field="n_strata")
        self.n_strata = n_strata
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
        strata = propensity_strata(model.propensity_scores, n_strata=self.n_strata)
        estimate = stratified_ate(
            sample.treatment,
            sample.outcome,
            strata,
        )
        association = observed_mean_difference(sample.treatment, sample.outcome)
        warnings = collect_overlap_warnings(model.overlap)
        if estimate is None:
            warnings.append(
                "Stratified ATE undefined because some strata lack both groups."
            )
        stratum_counts: dict[str, int] = {}
        for label in strata:
            key = str(label)
            stratum_counts[key] = stratum_counts.get(key, 0) + 1
        diagnostics = {"n_strata": self.n_strata, "stratum_sizes": stratum_counts}
        return propensity_estimator_result(
            self.name,
            target=CausalEstimandTarget.ATE,
            point_estimate=estimate,
            propensity=model,
            observed_association=association,
            estimator_description=(
                "Weighted mean of within-stratum treatment contrasts."
            ),
            diagnostics=diagnostics,
            warnings=warnings,
        )